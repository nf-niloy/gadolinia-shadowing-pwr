#!/usr/bin/env python3
"""
Modular, Batch-Safe Stage 2 OpenMC Runner for Gadolinia Shadowing in a 17x17 PWR.

Reads results/dataset_manifest.json (synced to Drive) and executes selected
OpenMC runs strictly using ENDF/B-VIII.0 cross sections at exact HFP temperatures:
  - 900 K : Fissile fuel (UO2, UO2-Gd2O3, UO2-Er2O3)
  - 600 K : Moderator water (with c_H_in_H2O, optional soluble boron, variable density),
            He gap, Zircaloy-4 cladding & guide/instrument tubes, and non-fissile
            Al2O3-B4C burnable poison rods.

Features:
  - Supports --block {A,B,ALL}, --start, --end, --run-ids, and --mode {smoke,full}
  - Atomic JSON checkpointing to <out_dir>/<run_id>.json with automatic [SKIP]
  - Automatically reuses Stage 1 pilot_runs/clean.json for A0_clean_nominal if present
  - Quiet execution via openmc.run(output=False) with 1-line summary per run
  - Lean direct global 2-group tallies for clean runs (no openmc.mgxs / summary.h5 overhead)
  - Pure NumPy 17x17 mesh extraction with strict geometry-to-mesh alignment assertions
  - Records k_inf (+ std), per-pin absorber absorption split at 0.625 eV (f_epi),
    per-pin fission/power + peak pin power, 2-group constants (clean runs),
    pin coordinates, guide-tube adjacency metadata, and wall-clock speed.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmc


# =============================================================================
# VERA 17x17 PWR Assembly Geometry (ORNL/TM-2013/454, Problem 2)
# =============================================================================
PIN_PITCH_CM = 1.26
ASSY_PITCH_CM = 21.50
HALF_GAP_CM = 0.5 * (ASSY_PITCH_CM - 17 * PIN_PITCH_CM)  # 0.04 cm
Z_HALF_CM = 0.5

R_FUEL_CM = 0.4096
R_GAP_CM = 0.4180
R_CLAD_CM = 0.4750
R_GT_IN_CM = 0.5610
R_GT_OUT_CM = 0.6020
R_IT_IN_CM = 0.5590
R_IT_OUT_CM = 0.6050

THERMAL_CUTOFF_EV = 0.625

GUIDE_TUBE_POSITIONS: List[Tuple[int, int]] = [
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 8), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
]
GT_SET = set(GUIDE_TUBE_POSITIONS)
INSTRUMENT_TUBE_POS = (8, 8)

ABSORBER_NUCLIDES: Dict[str, List[str]] = {
    "Gd2O3": ["Gd152", "Gd154", "Gd155", "Gd156", "Gd157", "Gd158", "Gd160"],
    "Er2O3": ["Er162", "Er164", "Er166", "Er167", "Er168", "Er170"],
    "Al2O3_B4C": ["B10", "B11"],
}


def pin_rc_to_box_xy(row: int, col: int) -> Tuple[float, float]:
    """Map 0-indexed (row, col) [row=0 top, col=0 left] to [0, ASSY_PITCH_CM]^2."""
    x_cm = HALF_GAP_CM + (col + 0.5) * PIN_PITCH_CM
    y_cm = HALF_GAP_CM + (16 - row + 0.5) * PIN_PITCH_CM
    return x_cm, y_cm


def pin_gt_metadata(row: int, col: int) -> dict:
    """Return guide-tube adjacency metadata for a single fuel pin (row, col)."""
    n_ortho = sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if abs(row - gr) + abs(col - gc) == 1)
    n_moore = sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if max(abs(row - gr), abs(col - gc)) == 1)
    min_d = min(math.hypot(row - gr, col - gc) for gr, gc in GUIDE_TUBE_POSITIONS)
    return {
        "adj_ortho_gt": bool(n_ortho > 0),
        "adj_moore_gt": bool(n_moore > 0),
        "n_ortho_gt_neighbors": int(n_ortho),
        "n_moore_gt_neighbors": int(n_moore),
        "min_gt_dist_pitch": round(float(min_d), 4),
    }


def validate_layout(run_id: str, pins: Sequence[Tuple[int, int]]) -> None:
    pset = set(pins)
    if len(pset) != len(pins):
        raise ValueError(f"Run {run_id} has duplicate pin positions.")
    overlap = pset & GT_SET
    if overlap:
        raise ValueError(f"Run {run_id} overlaps guide tubes: {sorted(overlap)}")
    for r, c in pins:
        if not (0 <= r < 17 and 0 <= c < 17):
            raise ValueError(f"Run {run_id} has out-of-bounds pin {(r, c)}")


def resolve_cross_sections_xml(explicit_path: Optional[str] = None) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    env_xs = os.environ.get("OPENMC_CROSS_SECTIONS", "")
    if env_xs and os.path.isfile(env_xs):
        return env_xs
    candidates = sorted(glob.glob("/content/xs_data/**/cross_sections.xml", recursive=True))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        "OPENMC_CROSS_SECTIONS not set and /content/xs_data/**/cross_sections.xml not found. "
        "Unpack ENDF/B-VIII.0 on Colab first."
    )


def build_materials(cond: dict, has_absorber: bool) -> Dict[str, openmc.Material]:
    """Build exact HFP PWR materials for any Block A or Block B condition."""
    enr = float(cond["enrichment_wt_pct"])
    rho_water = float(cond["water_density_g_cm3"])
    boron_ppm = float(cond["boron_ppm"])
    t_fuel = float(cond["t_fuel_K"])
    t_mod = float(cond["t_mod_clad_K"])
    t_abs = float(cond.get("t_absorber_K", t_fuel))
    abs_type = str(cond["absorber_type"])
    abs_wt = float(cond["absorber_wt_pct"])

    # Standard UO2 fuel (10.257 g/cm^3, 900 K)
    uo2 = openmc.Material(name=f"UO2_{enr:.2f}pct_{int(t_fuel)}K")
    uo2.set_density("g/cm3", 10.257)
    uo2.add_element("U", 1.0, enrichment=enr)
    uo2.add_element("O", 2.0)
    uo2.temperature = t_fuel

    # Helium gap (600 K)
    gap = openmc.Material(name=f"He_gap_{int(t_mod)}K")
    gap.set_density("g/cm3", 0.001598)
    gap.add_nuclide("He4", 1.0)
    gap.temperature = t_mod

    # Zircaloy-4 cladding & guide/instrument tubes (600 K, VERA composition)
    clad = openmc.Material(name=f"Zircaloy4_{int(t_mod)}K")
    clad.set_density("g/cm3", 6.56)
    clad.add_element("Zr", 0.9823, "wo")
    clad.add_element("Sn", 0.0145, "wo")
    clad.add_element("Fe", 0.0021, "wo")
    clad.add_element("Cr", 0.0010, "wo")
    clad.add_element("Hf", 0.0001, "wo")
    clad.temperature = t_mod

    # Moderator water (600 K, variable density, optional soluble boron in wt-ppm, c_H_in_H2O)
    if boron_ppm > 0.0:
        tmp_h2o = openmc.Material()
        tmp_h2o.set_density("g/cm3", rho_water)
        tmp_h2o.add_element("H", 2.0)
        tmp_h2o.add_element("O", 1.0)

        tmp_b = openmc.Material()
        tmp_b.set_density("g/cm3", 2.34)
        tmp_b.add_element("B", 1.0)

        w_b = boron_ppm * 1e-6
        water = openmc.Material.mix_materials([tmp_h2o, tmp_b], [1.0 - w_b, w_b], "wo")
        water.set_density("g/cm3", rho_water)
        water.name = f"H2O_{rho_water:.2f}gcc_{int(round(boron_ppm))}ppmB_{int(t_mod)}K"
    else:
        water = openmc.Material(name=f"H2O_{rho_water:.2f}gcc_{int(t_mod)}K")
        water.set_density("g/cm3", rho_water)
        water.add_element("H", 2.0)
        water.add_element("O", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    water.temperature = t_mod

    mats: Dict[str, openmc.Material] = {
        "fuel_uo2": uo2,
        "gap": gap,
        "clad": clad,
        "water": water,
    }

    if has_absorber:
        w_abs = abs_wt / 100.0
        if abs_type == "Gd2O3":
            gd2o3 = openmc.Material(name="Gd2O3_pure")
            gd2o3.set_density("g/cm3", 7.00)  # 94.5% TD
            gd2o3.add_element("Gd", 2.0)
            gd2o3.add_element("O", 3.0)
            gd2o3.temperature = t_abs
            abs_mat = openmc.Material.mix_materials([uo2, gd2o3], [1.0 - w_abs, w_abs], "wo")
            abs_mat.name = f"UO2_{abs_wt:.1f}wtGd2O3_{int(t_abs)}K"
            abs_mat.temperature = t_abs
        elif abs_type == "Er2O3":
            er2o3 = openmc.Material(name="Er2O3_pure")
            er2o3.set_density("g/cm3", 8.165)  # 94.5% of 8.64 g/cm^3 TD
            er2o3.add_element("Er", 2.0)
            er2o3.add_element("O", 3.0)
            er2o3.temperature = t_abs
            abs_mat = openmc.Material.mix_materials([uo2, er2o3], [1.0 - w_abs, w_abs], "wo")
            abs_mat.name = f"UO2_{abs_wt:.1f}wtEr2O3_{int(t_abs)}K"
            abs_mat.temperature = t_abs
        elif abs_type == "Al2O3_B4C":
            al2o3 = openmc.Material(name="Al2O3_matrix")
            al2o3.set_density("g/cm3", 3.71)
            al2o3.add_element("Al", 2.0)
            al2o3.add_element("O", 3.0)
            al2o3.temperature = t_abs

            b4c = openmc.Material(name="B4C_pure")
            b4c.set_density("g/cm3", 2.37)
            b4c.add_element("B", 4.0)
            b4c.add_element("C", 1.0)
            b4c.temperature = t_abs

            abs_mat = openmc.Material.mix_materials([al2o3, b4c], [1.0 - w_abs, w_abs], "wo")
            abs_mat.set_density("g/cm3", 3.70)  # standard PWR Al2O3-B4C pellet density
            abs_mat.name = f"Al2O3_{abs_wt:.1f}wtB4C_{int(t_abs)}K"
            abs_mat.temperature = t_abs
        else:
            raise ValueError(f"Unsupported absorber_type: {abs_type}")
        mats["absorber_pin"] = abs_mat

    return mats


def build_model(
    cond: dict,
    abs_positions: Sequence[Tuple[int, int]],
    particles: int,
    inactive: int,
    active: int,
    seed: int,
    include_mgxs: bool,
) -> Tuple[openmc.Model, dict]:
    """Construct the 2D reflective 17x17 VERA PWR OpenMC model and tallies."""
    openmc.reset_auto_ids()
    py_bin_dir = os.path.dirname(sys.executable)
    if py_bin_dir and py_bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = py_bin_dir + os.pathsep + os.environ.get("PATH", "")

    has_abs = len(abs_positions) > 0
    mats = build_materials(cond, has_absorber=has_abs)
    mat_list = [mats["fuel_uo2"], mats["gap"], mats["clad"], mats["water"]]
    if has_abs:
        mat_list.append(mats["absorber_pin"])
    materials = openmc.Materials(mat_list)

    # Pin cylindrical surfaces
    s_fuel = openmc.ZCylinder(r=R_FUEL_CM)
    s_gap = openmc.ZCylinder(r=R_GAP_CM)
    s_clad = openmc.ZCylinder(r=R_CLAD_CM)
    s_gt_in = openmc.ZCylinder(r=R_GT_IN_CM)
    s_gt_out = openmc.ZCylinder(r=R_GT_OUT_CM)
    s_it_in = openmc.ZCylinder(r=R_IT_IN_CM)
    s_it_out = openmc.ZCylinder(r=R_IT_OUT_CM)

    u_uo2 = openmc.Universe(name="uo2_pin")
    u_uo2.add_cells([
        openmc.Cell(fill=mats["fuel_uo2"], region=-s_fuel),
        openmc.Cell(fill=mats["gap"], region=+s_fuel & -s_gap),
        openmc.Cell(fill=mats["clad"], region=+s_gap & -s_clad),
        openmc.Cell(fill=mats["water"], region=+s_clad),
    ])

    u_abs = openmc.Universe(name="absorber_pin")
    if has_abs:
        u_abs.add_cells([
            openmc.Cell(fill=mats["absorber_pin"], region=-s_fuel),
            openmc.Cell(fill=mats["gap"], region=+s_fuel & -s_gap),
            openmc.Cell(fill=mats["clad"], region=+s_gap & -s_clad),
            openmc.Cell(fill=mats["water"], region=+s_clad),
        ])

    u_gt = openmc.Universe(name="guide_tube")
    u_gt.add_cells([
        openmc.Cell(fill=mats["water"], region=-s_gt_in),
        openmc.Cell(fill=mats["clad"], region=+s_gt_in & -s_gt_out),
        openmc.Cell(fill=mats["water"], region=+s_gt_out),
    ])

    u_it = openmc.Universe(name="instrument_tube")
    u_it.add_cells([
        openmc.Cell(fill=mats["water"], region=-s_it_in),
        openmc.Cell(fill=mats["clad"], region=+s_it_in & -s_it_out),
        openmc.Cell(fill=mats["water"], region=+s_it_out),
    ])

    abs_set = set(abs_positions)
    lat_grid = []
    for r in range(17):
        row_u = []
        for c in range(17):
            if (r, c) == INSTRUMENT_TUBE_POS:
                row_u.append(u_it)
            elif (r, c) in GT_SET:
                row_u.append(u_gt)
            elif (r, c) in abs_set:
                row_u.append(u_abs)
            else:
                row_u.append(u_uo2)
        lat_grid.append(row_u)

    lat_half = 8.5 * PIN_PITCH_CM
    lattice = openmc.RectLattice(name="pwr_17x17")
    lattice.lower_left = (-lat_half, -lat_half)
    lattice.pitch = (PIN_PITCH_CM, PIN_PITCH_CM)
    lattice.universes = lat_grid
    lattice.outer = openmc.Universe(cells=[openmc.Cell(fill=mats["water"])])

    box_half = 0.5 * ASSY_PITCH_CM
    x0 = openmc.XPlane(-box_half, boundary_type="reflective")
    x1 = openmc.XPlane(+box_half, boundary_type="reflective")
    y0 = openmc.YPlane(-box_half, boundary_type="reflective")
    y1 = openmc.YPlane(+box_half, boundary_type="reflective")
    z0 = openmc.ZPlane(-Z_HALF_CM, boundary_type="reflective")
    z1 = openmc.ZPlane(+Z_HALF_CM, boundary_type="reflective")

    root_cell = openmc.Cell(
        name="assembly_root",
        fill=lattice,
        region=+x0 & -x1 & +y0 & -y1 & +z0 & -z1,
    )
    geometry = openmc.Geometry(openmc.Universe(name="root", cells=[root_cell]))

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = int(particles)
    settings.inactive = int(inactive)
    settings.batches = int(inactive + active)
    settings.seed = int(seed)
    settings.temperature = {"method": "interpolation", "default": float(cond["t_mod_clad_K"])}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(
            (-lat_half, -lat_half, -Z_HALF_CM),
            (+lat_half, +lat_half, +Z_HALF_CM),
        ),
        constraints={"fissionable": True},
    )
    settings.output = {"summary": False, "tallies": False}

    tallies = openmc.Tallies()
    handles: dict = {}

    pin_mesh = openmc.RegularMesh(name="pin_mesh_17x17")
    pin_mesh.dimension = [17, 17]
    pin_mesh.lower_left = [-lat_half, -lat_half]
    pin_mesh.upper_right = [+lat_half, +lat_half]
    mesh_filter = openmc.MeshFilter(pin_mesh)
    handles["pin_mesh"] = pin_mesh

    t_fiss = openmc.Tally(name="pin_fission")
    t_fiss.filters = [mesh_filter]
    t_fiss.scores = ["fission", "kappa-fission"]
    tallies.append(t_fiss)

    if has_abs:
        abs_type = str(cond["absorber_type"])
        abs_nucs = ABSORBER_NUCLIDES[abs_type]
        handles["absorber_nuclides"] = abs_nucs

        e_filter = openmc.EnergyFilter([0.0, THERMAL_CUTOFF_EV, 20.0e6])
        mat_abs_filter = openmc.MaterialFilter([mats["absorber_pin"]])

        # Nuclide-specific absorber absorption per pin (thermal & epithermal split at 0.625 eV)
        t_abs = openmc.Tally(name="absorber_pin_absorption")
        t_abs.filters = [mesh_filter, mat_abs_filter, e_filter]
        t_abs.nuclides = abs_nucs
        t_abs.scores = ["absorption"]
        tallies.append(t_abs)

        # Total absorber-pin material absorption per pin (includes host U/O/Al/C)
        t_mat = openmc.Tally(name="absorber_pin_mat_absorption")
        t_mat.filters = [mesh_filter, mat_abs_filter, e_filter]
        t_mat.scores = ["absorption"]
        tallies.append(t_mat)

    if include_mgxs:
        e_in = openmc.EnergyFilter([0.0, THERMAL_CUTOFF_EV, 20.0e6])
        e_out = openmc.EnergyoutFilter([0.0, THERMAL_CUTOFF_EV, 20.0e6])
        p1_filter = openmc.LegendreFilter(order=1)

        t_2g_tl = openmc.Tally(name="mgxs_2g_tl")
        t_2g_tl.estimator = "tracklength"
        t_2g_tl.filters = [e_in]
        t_2g_tl.scores = ["flux", "absorption", "nu-fission", "total"]
        tallies.append(t_2g_tl)

        t_2g_scat = openmc.Tally(name="mgxs_2g_scat")
        t_2g_scat.estimator = "analog"
        t_2g_scat.filters = [e_in, e_out]
        t_2g_scat.scores = ["nu-scatter", "scatter"]
        tallies.append(t_2g_scat)

        t_2g_p1 = openmc.Tally(name="mgxs_2g_p1")
        t_2g_p1.estimator = "analog"
        t_2g_p1.filters = [e_out, p1_filter]
        t_2g_p1.scores = ["nu-scatter"]
        tallies.append(t_2g_p1)

        t_2g_an = openmc.Tally(name="mgxs_2g_an_flux")
        t_2g_an.estimator = "analog"
        t_2g_an.filters = [e_in]
        t_2g_an.scores = ["flux", "absorption", "nu-fission"]
        tallies.append(t_2g_an)

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings, tallies=tallies)
    return model, handles


def extract_pin_mesh_2d(
    tally: openmc.Tally,
    pin_mesh: openmc.RegularMesh,
    score_index: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 17x17 [row, col] (row=0 top, col=0 left) arrays using pure NumPy."""
    mean_flat = tally.get_reshaped_data(value="mean").reshape(289, -1)[:, score_index]
    std_flat = tally.get_reshaped_data(value="std_dev").reshape(289, -1)[:, score_index]
    mean_arr = np.zeros((17, 17), dtype=float)
    std_arr = np.zeros((17, 17), dtype=float)
    for flat_idx, (ix, iy) in enumerate(pin_mesh.indices):
        lat_row = 16 - (iy - 1)
        lat_col = ix - 1
        mean_arr[lat_row, lat_col] = float(mean_flat[flat_idx])
        std_arr[lat_row, lat_col] = float(std_flat[flat_idx])
    return mean_arr, std_arr


def extract_absorber_pin_absorption(
    tally_nuc: openmc.Tally,
    tally_mat: openmc.Tally,
    pin_mesh: openmc.RegularMesh,
    abs_positions: Sequence[Tuple[int, int]],
    n_nuclides: int,
) -> Tuple[List[dict], float]:
    """Extract per-pin nuclide-summed & total-material absorption split at 0.625 eV."""
    mean_raw = tally_nuc.get_reshaped_data(value="mean").reshape(289, 2, n_nuclides)
    std_raw = tally_nuc.get_reshaped_data(value="std_dev").reshape(289, 2, n_nuclides)
    mat_raw = tally_mat.get_reshaped_data(value="mean").reshape(289, 2)

    th_flat = np.sum(mean_raw[:, 0, :], axis=1)
    epi_flat = np.sum(mean_raw[:, 1, :], axis=1)
    th_var_flat = np.sum(std_raw[:, 0, :] ** 2, axis=1)
    epi_var_flat = np.sum(std_raw[:, 1, :] ** 2, axis=1)

    th_mean = np.zeros((17, 17), dtype=float)
    th_var = np.zeros((17, 17), dtype=float)
    epi_mean = np.zeros((17, 17), dtype=float)
    epi_var = np.zeros((17, 17), dtype=float)
    mat_th = np.zeros((17, 17), dtype=float)
    mat_epi = np.zeros((17, 17), dtype=float)

    for flat_idx, (ix, iy) in enumerate(pin_mesh.indices):
        lat_row = 16 - (iy - 1)
        lat_col = ix - 1
        th_mean[lat_row, lat_col] = float(th_flat[flat_idx])
        th_var[lat_row, lat_col] = float(th_var_flat[flat_idx])
        epi_mean[lat_row, lat_col] = float(epi_flat[flat_idx])
        epi_var[lat_row, lat_col] = float(epi_var_flat[flat_idx])
        mat_th[lat_row, lat_col] = float(mat_raw[flat_idx, 0])
        mat_epi[lat_row, lat_col] = float(mat_raw[flat_idx, 1])

    # Strict mesh-to-lattice alignment assertion
    abs_set = set(abs_positions)
    for r in range(17):
        for c in range(17):
            tot_rc = th_mean[r, c] + epi_mean[r, c]
            if (r, c) in abs_set:
                if tot_rc <= 0.0:
                    raise RuntimeError(f"Mesh alignment error: absorber pin {(r, c)} recorded zero absorption!")
            else:
                if tot_rc > 0.0:
                    raise RuntimeError(f"Mesh alignment error: non-absorber pin {(r, c)} recorded absorption {tot_rc}!")

    records = []
    tot_th_all = 0.0
    tot_epi_all = 0.0
    for r, c in abs_positions:
        a_th = float(th_mean[r, c])
        a_epi = float(epi_mean[r, c])
        a_tot = a_th + a_epi
        a_std = float(math.sqrt(th_var[r, c] + epi_var[r, c]))
        x_cm, y_cm = pin_rc_to_box_xy(r, c)
        tot_th_all += a_th
        tot_epi_all += a_epi
        rec = {
            "row": int(r),
            "col": int(c),
            "x_cm": x_cm,
            "y_cm": y_cm,
            "abs_thermal": a_th,
            "abs_epithermal": a_epi,
            "abs_total": a_tot,
            "abs_total_std": a_std,
            "f_epi_pin": float(a_epi / a_tot) if a_tot > 0 else 0.0,
            "mat_abs_thermal": float(mat_th[r, c]),
            "mat_abs_epithermal": float(mat_epi[r, c]),
        }
        rec.update(pin_gt_metadata(r, c))
        records.append(rec)

    f_epi_assy = float(tot_epi_all / (tot_th_all + tot_epi_all))
    return records, f_epi_assy


def extract_two_group_constants(sp: openmc.StatePoint, k_val: float) -> dict:
    """Compute exact lean 2-group constants (0.625 eV cutoff) with (n,2n) reduction."""
    t_tl = sp.get_tally(name="mgxs_2g_tl")
    tl_mean = t_tl.get_reshaped_data(value="mean").reshape(2, 4)
    flux_th, flux_fast = float(tl_mean[0, 0]), float(tl_mean[1, 0])
    abs_th, abs_fast = float(tl_mean[0, 1]), float(tl_mean[1, 1])
    nuf_th, nuf_fast = float(tl_mean[0, 2]), float(tl_mean[1, 2])
    tot_th, tot_fast = float(tl_mean[0, 3]), float(tl_mean[1, 3])

    t_an = sp.get_tally(name="mgxs_2g_an_flux")
    an_mean = t_an.get_reshaped_data(value="mean").reshape(2, 3)
    an_flux_th, an_flux_fast = float(an_mean[0, 0]), float(an_mean[1, 0])

    t_sc = sp.get_tally(name="mgxs_2g_scat")
    sc_mean = t_sc.get_reshaped_data(value="mean").reshape(2, 2, 2)
    nusc_12 = float(sc_mean[1, 0, 0])
    nusc_21 = float(sc_mean[0, 1, 0])
    n2n_fast = float(np.sum(sc_mean[1, :, 0] - sc_mean[1, :, 1]))
    n2n_th = float(np.sum(sc_mean[0, :, 0] - sc_mean[0, :, 1]))

    t_p1 = sp.get_tally(name="mgxs_2g_p1")
    p1_mean = t_p1.get_reshaped_data(value="mean").reshape(2, 2)
    p1_th = float(p1_mean[0, 1])
    p1_fast = float(p1_mean[1, 1])

    sa1_raw = abs_fast / flux_fast
    sa2_raw = abs_th / flux_th
    sa1_red = sa1_raw - (n2n_fast / an_flux_fast)
    sa2_red = sa2_raw - (n2n_th / an_flux_th)
    s12 = nusc_12 / an_flux_fast
    s21 = nusc_21 / an_flux_th
    sr1 = sa1_red + s12
    sr2 = sa2_red + s21
    nsf1 = nuf_fast / flux_fast
    nsf2 = nuf_th / flux_th

    sig_t1 = tot_fast / flux_fast
    sig_t2 = tot_th / flux_th
    sig_s1_1 = p1_fast / an_flux_fast
    sig_s1_2 = p1_th / an_flux_th
    d1 = 1.0 / (3.0 * (sig_t1 - sig_s1_1))
    d2 = 1.0 / (3.0 * (sig_t2 - sig_s1_2))

    delta0 = sr1 * sr2 - s12 * s21
    k0_2g = (nsf1 * sr2 + nsf2 * s12) / delta0
    w_2g = (nsf2 * sr1 + nsf1 * s21) / delta0

    sr1_raw = sa1_raw + s12
    sr2_raw = sa2_raw + s21
    k0_2g_raw = (nsf1 * sr2_raw + nsf2 * s12) / (sr1_raw * sr2_raw - s12 * s21)

    area = ASSY_PITCH_CM * ASSY_PITCH_CM
    return {
        "cutoff_eV": THERMAL_CUTOFF_EV,
        "D_1": float(d1),
        "D_2": float(d2),
        "Sigma_a1": float(sa1_red),
        "Sigma_a2": float(sa2_red),
        "Sigma_a1_raw": float(sa1_raw),
        "Sigma_a2_raw": float(sa2_raw),
        "Sigma_12": float(s12),
        "Sigma_21": float(s21),
        "Sigma_r1": float(sr1),
        "Sigma_r2": float(sr2),
        "nu_Sigma_f1": float(nsf1),
        "nu_Sigma_f2": float(nsf2),
        "flux_1_total": flux_fast,
        "flux_2_total": flux_th,
        "bar_phi_2": flux_th / area,
        "k_inf_2g": float(k0_2g),
        "k_inf_2g_raw_no_n2n": float(k0_2g_raw),
        "k_inf_2g_diff_pcm": float((k0_2g - k_val) * 1e5),
        "w_2g": float(w_2g),
    }


def ensure_reused_stage1_clean(
    clean_entry: dict,
    out_dir: str,
    drive_root: str,
) -> bool:
    """
    If Stage 1 pilot_runs/clean.json exists and matches A0_clean_nominal, wrap it
    with Stage 2 schema metadata and save atomically to <out_dir>/A0_clean_nominal.json.
    Returns True if A0_clean_nominal.json is ready on disk.
    """
    run_id = clean_entry["run_id"]
    out_json = os.path.join(out_dir, f"{run_id}.json")
    if os.path.isfile(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if (
                existing.get("run_id") == run_id
                and int(existing.get("active_histories", -1)) == int(clean_entry["active_histories"])
            ):
                return True
        except Exception:
            pass

    rel = clean_entry.get("reuse_stage1_relpath")
    if not rel:
        return False
    src_path = os.path.join(drive_root, rel)
    if not os.path.isfile(src_path):
        return False

    with open(src_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    if int(s1.get("active_histories", -1)) != int(clean_entry["active_histories"]):
        return False

    # Compute peak pin power from clean_pin_powers
    powers = s1["clean_pin_powers"]
    peak_pin = max(powers, key=lambda p: p["power_norm"])

    wrapped = {
        "schema_version": "stage2_v1",
        "run_id": run_id,
        "block": clean_entry["block"],
        "subblock": clean_entry["subblock"],
        "split": clean_entry["split"],
        "cv_fold": clean_entry["cv_fold"],
        "condition": clean_entry["condition"],
        "clean_ref": clean_entry["clean_ref"],
        "layout_family": clean_entry["layout_family"],
        "n_pins": 0,
        "pins": [],
        "layout_summary": clean_entry["layout_summary"],
        "duplicate_of": None,
        "reused_from": rel,
        "seed": int(s1["seed"]),
        "particles": int(s1["particles"]),
        "inactive": int(s1["inactive"]),
        "active": int(s1["active"]),
        "active_histories": int(s1["active_histories"]),
        "wall_time_s": float(s1["wall_time_s"]),
        "active_time_s": float(s1["active_time_s"]),
        "active_hist_per_sec": float(s1["active_hist_per_sec"]),
        "k_inf": float(s1["k_inf"]),
        "k_inf_std": float(s1["k_inf_std"]),
        "n_fissile_pins": len(powers),
        "peak_pin_power": float(peak_pin["power_norm"]),
        "peak_pin_rc": [int(peak_pin["row"]), int(peak_pin["col"])],
        "cross_sections": s1.get("cross_sections", ""),
        "geometry": s1.get("geometry", {}),
        "two_group_constants": s1["two_group_constants"],
        "clean_pin_powers": powers,
    }
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(wrapped, f, indent=2)
    os.replace(tmp, out_json)
    print(
        f"[REUSE] {run_id:<36} | k_inf={wrapped['k_inf']:.5f} +/- {wrapped['k_inf_std']*1e5:4.1f} pcm | "
        f"copied from {rel} -> {os.path.basename(out_json)}"
    )
    return True


def run_manifest_entry(
    entry: dict,
    out_dir: str,
    work_root: str,
    threads: Optional[int],
    xs_xml: str,
    mode: str,
    force: bool = False,
) -> dict:
    """Execute one Stage 2 manifest entry (or skip if verified checkpoint exists)."""
    run_id = entry["run_id"]
    cond = entry["condition"]
    abs_positions = [(int(p[0]), int(p[1])) for p in entry["pins"]]
    validate_layout(run_id, abs_positions)

    if mode == "smoke":
        particles, inactive, active = 500, 10, 20
    else:
        particles = int(entry["particles"])
        inactive = int(entry["inactive"])
        active = int(entry["active"])
    active_histories = int(particles * active)
    seed = int(entry["seed"])

    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"{run_id}.json")

    # Resume-safe [SKIP] check
    if not force and os.path.isfile(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if (
                existing.get("run_id") == run_id
                and int(existing.get("active_histories", -1)) == active_histories
                and int(existing.get("seed", -1)) == seed
                and int(existing.get("n_pins", -1)) == len(abs_positions)
            ):
                k_val = existing["k_inf"]
                k_sd = existing["k_inf_std"] * 1e5
                spd = existing["active_hist_per_sec"]
                print(
                    f"[SKIP] {run_id:<36} | k_inf={k_val:.5f} +/- {k_sd:4.1f} pcm | "
                    f"{spd:7.0f} hist/s | cached"
                )
                return existing
        except Exception:
            pass

    include_mgxs = len(abs_positions) == 0
    work_dir = os.path.join(work_root, run_id)
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    os.environ["OPENMC_CROSS_SECTIONS"] = xs_xml
    model, handles = build_model(
        cond=cond,
        abs_positions=abs_positions,
        particles=particles,
        inactive=inactive,
        active=active,
        seed=seed,
        include_mgxs=include_mgxs,
    )

    t0 = time.perf_counter()
    openmc_exe = shutil.which("openmc") or os.path.join(os.path.dirname(sys.executable), "openmc")
    sp_path = model.run(cwd=work_dir, threads=threads, openmc_exec=openmc_exe, output=False)
    wall_s = time.perf_counter() - t0

    with openmc.StatePoint(sp_path) as sp:
        k_val = float(sp.keff.nominal_value)
        k_std = float(sp.keff.std_dev)
        rt = dict(sp.runtime)
        active_s = float(rt.get("active batches", wall_s))
        active_hist_per_sec = float(active_histories / active_s) if active_s > 0 else 0.0

        pin_mesh = handles["pin_mesh"]
        t_fiss = sp.get_tally(name="pin_fission")
        fiss_mean, fiss_std = extract_pin_mesh_2d(t_fiss, pin_mesh, score_index=0)
        kfiss_mean, _ = extract_pin_mesh_2d(t_fiss, pin_mesh, score_index=1)

        # Fissile mask: exclude guide tubes AND non-fissile absorber rods (e.g., Al2O3-B4C)
        abs_set = set(abs_positions)
        abs_is_fissile = bool(cond.get("absorber_is_fissile", True))
        fissile_mask = np.ones((17, 17), dtype=bool)
        for gr, gc in GT_SET:
            fissile_mask[gr, gc] = False
        if not abs_is_fissile:
            for ar, ac in abs_set:
                fissile_mask[ar, ac] = False

        # Strict fission alignment assertion
        for r in range(17):
            for c in range(17):
                if fissile_mask[r, c]:
                    if fiss_mean[r, c] <= 0.0:
                        raise RuntimeError(f"Mesh alignment error: fissile pin {(r, c)} recorded zero fission!")
                else:
                    if fiss_mean[r, c] != 0.0:
                        raise RuntimeError(
                            f"Mesh alignment error: non-fissile slot {(r, c)} recorded fission {fiss_mean[r, c]}!"
                        )

        mean_kfiss = float(np.mean(kfiss_mean[fissile_mask]))
        mean_fiss = float(np.mean(fiss_mean[fissile_mask]))

        pin_powers = []
        peak_p = -1.0
        peak_rc = [-1, -1]
        for r in range(17):
            for c in range(17):
                if fissile_mask[r, c]:
                    x_cm, y_cm = pin_rc_to_box_xy(r, c)
                    pnorm = float(kfiss_mean[r, c] / mean_kfiss)
                    if pnorm > peak_p:
                        peak_p = pnorm
                        peak_rc = [r, c]
                    pin_powers.append({
                        "row": r,
                        "col": c,
                        "x_cm": x_cm,
                        "y_cm": y_cm,
                        "fission": float(fiss_mean[r, c]),
                        "fission_std": float(fiss_std[r, c]),
                        "power_norm": pnorm,
                        "fission_norm": float(fiss_mean[r, c] / mean_fiss),
                    })

        result = {
            "schema_version": "stage2_v1",
            "run_id": run_id,
            "block": entry["block"],
            "subblock": entry["subblock"],
            "split": entry["split"],
            "cv_fold": entry["cv_fold"],
            "condition": cond,
            "clean_ref": entry["clean_ref"],
            "layout_family": entry["layout_family"],
            "n_pins": len(abs_positions),
            "pins": [[r, c] for r, c in abs_positions],
            "layout_summary": entry["layout_summary"],
            "duplicate_of": entry.get("duplicate_of"),
            "seed": seed,
            "particles": particles,
            "inactive": inactive,
            "active": active,
            "active_histories": active_histories,
            "wall_time_s": float(wall_s),
            "active_time_s": active_s,
            "active_hist_per_sec": active_hist_per_sec,
            "k_inf": k_val,
            "k_inf_std": k_std,
            "n_fissile_pins": int(np.sum(fissile_mask)),
            "peak_pin_power": float(peak_p),
            "peak_pin_rc": peak_rc,
            "cross_sections": xs_xml,
            "geometry": {
                "pin_pitch_cm": PIN_PITCH_CM,
                "assembly_pitch_cm": ASSY_PITCH_CM,
                "r_fuel_cm": R_FUEL_CM,
                "r_gap_cm": R_GAP_CM,
                "r_clad_cm": R_CLAD_CM,
                "r_gt_in_cm": R_GT_IN_CM,
                "r_gt_out_cm": R_GT_OUT_CM,
                "r_it_in_cm": R_IT_IN_CM,
                "r_it_out_cm": R_IT_OUT_CM,
                "z_height_cm": 2.0 * Z_HALF_CM,
            },
        }

        if include_mgxs:
            c2g = extract_two_group_constants(sp, k_val)
            result["two_group_constants"] = c2g
            result["clean_pin_powers"] = pin_powers
            extra_msg = f"k2g={c2g['k_inf_2g_diff_pcm']:+5.1f}pcm w={c2g['w_2g']:.3f}"
        else:
            t_nuc = sp.get_tally(name="absorber_pin_absorption")
            t_mat = sp.get_tally(name="absorber_pin_mat_absorption")
            abs_records, f_epi = extract_absorber_pin_absorption(
                t_nuc, t_mat, pin_mesh, abs_positions, len(handles["absorber_nuclides"])
            )
            sum_a = sum(p["abs_total"] for p in abs_records)
            result["absorber_nuclides"] = handles["absorber_nuclides"]
            result["absorber_pins"] = abs_records
            result["sum_absorber_absorption"] = float(sum_a)
            result["epithermal_fraction_f"] = float(f_epi)
            result["pin_powers"] = pin_powers
            extra_msg = f"sum_a={sum_a:.5f} f_epi={f_epi:.4f} ppf={peak_p:.3f}"

    # Atomic checkpoint write
    tmp_json = out_json + ".tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp_json, out_json)

    # Clean up scratch directory immediately
    shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"[DONE] {run_id:<36} | k_inf={k_val:.5f} +/- {k_std*1e5:4.1f} pcm | "
        f"{extra_msg} | {active_hist_per_sec:7.0f} h/s | {wall_s:5.1f}s"
    )
    return result


def dry_run_all_conditions(manifest: dict, work_root: str, xs_xml: str) -> None:
    """
    Zero-transport XML export validation across one representative entry of EVERY
    unique condition/absorber in the manifest (verifies all materials & nuclides).
    """
    os.environ["OPENMC_CROSS_SECTIONS"] = xs_xml
    seen = set()
    checked = 0
    for r in manifest["runs"]:
        key = (r["condition"]["condition_id"], r["n_pins"] == 0)
        if key in seen:
            continue
        seen.add(key)
        abs_pos = [(int(p[0]), int(p[1])) for p in r["pins"]]
        model, _ = build_model(
            cond=r["condition"],
            abs_positions=abs_pos,
            particles=100,
            inactive=2,
            active=2,
            seed=r["seed"],
            include_mgxs=(len(abs_pos) == 0),
        )
        d = os.path.join(work_root, f"_dryrun_{r['run_id']}")
        os.makedirs(d, exist_ok=True)
        model.export_to_xml(directory=d)
        shutil.rmtree(d, ignore_errors=True)
        checked += 1
    print(f"[DRY-RUN OK] Verified OpenMC XML/material export for all {checked} distinct condition/clean combinations.")


def select_entries(manifest: dict, args: argparse.Namespace) -> List[dict]:
    runs = manifest["runs"]
    if args.run_ids:
        wanted = [x.strip() for x in args.run_ids.split(",") if x.strip()]
        by_id = {r["run_id"]: r for r in runs}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise ValueError(f"Unknown run_id(s): {missing}")
        return [by_id[w] for w in wanted]

    if args.mode == "smoke":
        # Default 2-case smoke test: 1 nominal poisoned run + 1 Block B perturbed-condition run
        by_id = {r["run_id"]: r for r in runs}
        return [
            by_id["A3_n12_rand_01_stage1_gd12"],
            by_id["B05_boron1200_n12_anchor_stage1"],
        ]

    # Full mode slice over new OpenMC runs (reused Stage 1 clean is handled separately)
    new_runs = [r for r in runs if r["reuse_stage1_relpath"] is None]
    if args.block == "ALL":
        pool = sorted(new_runs, key=lambda r: int(r["global_new_index"]))
        idx_key = "global_new_index"
    else:
        pool = sorted(
            [r for r in new_runs if r["block"] == args.block],
            key=lambda r: int(r["block_index"]),
        )
        idx_key = "block_index"

    start = 0 if args.start is None else int(args.start)
    end = len(pool) if args.end is None else int(args.end)
    return [r for r in pool if start <= int(r[idx_key]) < end]


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-safe Stage 2 OpenMC runner.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/dataset_manifest.json",
        help="Path to Stage 2 dataset_manifest.json.",
    )
    parser.add_argument(
        "--block",
        choices=["A", "B", "ALL"],
        default="ALL",
        help="Dataset block to run (A, B, or ALL).",
    )
    parser.add_argument("--start", type=int, default=None, help="Inclusive start index within block.")
    parser.add_argument("--end", type=int, default=None, help="Exclusive end index within block.")
    parser.add_argument("--run-ids", type=str, default=None, help="Comma-separated explicit run_ids.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="full",
        help="'smoke' runs 2 cases at 10k active histories; 'full' runs manifest histories.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (default: Drive dataset/ or dataset/smoke_test/).",
    )
    parser.add_argument(
        "--drive-root",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing",
        help="Drive project root (for reusing Stage 1 pilot_runs/clean.json).",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="/tmp/openmc_stage2_work",
        help="Fast local SSD scratch directory for OpenMC temporary XML/H5 files.",
    )
    parser.add_argument("--xs-xml", type=str, default=None, help="Path to ENDF/B-VIII.0 cross_sections.xml.")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="OpenMP threads.")
    parser.add_argument("--force", action="store_true", help="Re-run even if valid checkpoint exists.")
    parser.add_argument(
        "--dry-run-materials",
        action="store_true",
        help="Validate XML/material export for every distinct condition (0 transport histories) and exit.",
    )
    args = parser.parse_args()

    xs_xml = resolve_cross_sections_xml(args.xs_xml)
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if args.dry_run_materials:
        dry_run_all_conditions(manifest, args.work_dir, xs_xml)
        return 0

    if args.out_dir is None:
        base = os.path.join(args.drive_root, "dataset")
        out_dir = os.path.join(base, "smoke_test") if args.mode == "smoke" else base
    else:
        out_dir = args.out_dir

    # In full mode, ensure A0_clean_nominal is copied/reused from Stage 1 when running Block A / ALL
    if args.mode == "full" and args.block in ("A", "ALL") and not args.run_ids:
        clean_entries = [r for r in manifest["runs"] if r.get("reuse_stage1_relpath")]
        for ce in clean_entries:
            ok = ensure_reused_stage1_clean(ce, out_dir, args.drive_root)
            if not ok:
                print(f"[WARN] Stage 1 {ce['reuse_stage1_relpath']} not found; running {ce['run_id']} fresh.")
                run_manifest_entry(ce, out_dir, args.work_dir, args.threads, xs_xml, mode="full", force=args.force)

    selected = select_entries(manifest, args)
    print(
        f"=== STAGE 2 RUNNER ({args.mode.upper()}) | block={args.block} | selected={len(selected)} runs | "
        f"threads={args.threads} | XS={os.path.basename(os.path.dirname(xs_xml))} | out={out_dir} ==="
    )

    t_all = time.perf_counter()
    for i, entry in enumerate(selected, start=1):
        sys.stdout.write(f"({i:3d}/{len(selected):3d}) ")
        sys.stdout.flush()
        run_manifest_entry(
            entry=entry,
            out_dir=out_dir,
            work_root=args.work_dir,
            threads=args.threads,
            xs_xml=xs_xml,
            mode=args.mode,
            force=args.force,
        )

    elapsed = time.perf_counter() - t_all
    print(f"=== STAGE 2 BATCH COMPLETE: {len(selected)} runs processed in {elapsed/60.0:.2f} min ({elapsed:.1f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
