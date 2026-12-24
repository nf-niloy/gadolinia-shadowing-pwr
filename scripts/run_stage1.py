#!/usr/bin/env python3
"""
Resume-safe Stage 1 OpenMC Runner for Gadolinia Shadowing in a 17x17 VERA PWR.

Strictly uses ENDF/B-VIII.0 cross sections at exact Hot-Full-Power temperatures:
  - 900 K: UO2 fuel (4.5 wt% U-235) and UO2-Gd2O3 fuel (8 wt% Gd2O3, 4.5 wt% U-235)
  - 600 K: Moderator water (0.71 g/cm^3, c_H_in_H2O), He gap, Zircaloy-4 clad & guide tubes

Runs 5 Stage 1 cases (full mode) or 2 tiny cases (smoke mode):
  1. clean                : 0 Gd pins, 4M active histories -> 2-group constants, k_0, clean pin powers p_i
  2. gd12                 : 12-pin diverse layout, 2M active histories
  3. gd24_sym             : Symmetric 24-pin layout (blueprint p.5), 2M active histories
  4. gd24_clustered_seed1 : Clustered 24-pin layout (blueprint p.5), 2M active histories, seed 1001
  5. gd24_clustered_seed2 : Clustered 24-pin layout (blueprint p.5), 2M active histories, seed 2002

All OpenMC runs execute quietly via openmc.run(output=False) in a local scratch
directory (/tmp/openmc_stage1_work) and write compact JSON checkpoints atomically
to the target Drive output directory, skipping already-completed runs.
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
ASSY_PITCH_CM = 21.50          # 17 * 1.26 = 21.42 cm + 0.04 cm water half-gap per side
HALF_GAP_CM = 0.5 * (ASSY_PITCH_CM - 17 * PIN_PITCH_CM)  # 0.04 cm
Z_HALF_CM = 0.5                # Reflective z planes at +/-0.5 cm -> 1.0 cm axial height

R_FUEL_CM = 0.4096
R_GAP_CM = 0.4180
R_CLAD_CM = 0.4750
R_GT_IN_CM = 0.5610
R_GT_OUT_CM = 0.6020
R_IT_IN_CM = 0.5590
R_IT_OUT_CM = 0.6050

# Exact HFP temperatures (K) & moderator density (g/cm^3)
T_FUEL_K = 900.0
T_MOD_CLAD_K = 600.0
RHO_WATER_G_CM3 = 0.71
ENRICHMENT_WT_PCT = 4.5
GD2O3_WT_PCT = 8.0
THERMAL_CUTOFF_EV = 0.625

GD_NUCLIDES = ["Gd152", "Gd154", "Gd155", "Gd156", "Gd157", "Gd158", "Gd160"]

# Standard VERA 17x17 guide & instrument tube positions (0-indexed row, col; row 0 = top)
GUIDE_TUBE_POSITIONS: List[Tuple[int, int]] = [
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 8), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
]
INSTRUMENT_TUBE_POS = (8, 8)

# 12-pin layout designed with broad shadowing dynamic range to identify BOTH s_0 and lambda:
#   - Tight 4-pin cluster: (3,4), (3,5), (4,4), (4,5)
#   - Adjacent pair between guide tubes: (11,6), (11,7)
#   - Diagonal pair near guide tubes: (7,12), (8,13)
#   - Four well-isolated pins: (1,13), (9,1), (14,2), (15,13)
GD12_POSITIONS: List[Tuple[int, int]] = [
    (1, 13),
    (3, 4), (3, 5),
    (4, 4), (4, 5),
    (7, 12),
    (8, 13),
    (9, 1),
    (11, 6), (11, 7),
    (14, 2),
    (15, 13),
]

# Exact symmetric 24-pin layout from blueprint page 5 (8-fold octant symmetry)
GD24_SYM_POSITIONS: List[Tuple[int, int]] = [
    (1, 1), (1, 15),
    (2, 4), (2, 12),
    (4, 2), (4, 4), (4, 7), (4, 9), (4, 12), (4, 14),
    (7, 4), (7, 12),
    (9, 4), (9, 12),
    (12, 2), (12, 4), (12, 7), (12, 9), (12, 12), (12, 14),
    (14, 4), (14, 12),
    (15, 1), (15, 15),
]

# Exact clustered 24-pin layout from blueprint page 5 (deliberately extreme clustering)
GD24_CLUSTERED_POSITIONS: List[Tuple[int, int]] = [
    (0, 8),
    (1, 3), (1, 5), (1, 6), (1, 7),
    (2, 3), (2, 4),
    (3, 2), (3, 4), (3, 5), (3, 7),
    (4, 5), (4, 7),
    (5, 4), (5, 6),
    (6, 3), (6, 6),
    (12, 7), (12, 8), (12, 9), (12, 16),
    (13, 8), (13, 9),
    (16, 16),
]


def pin_rc_to_box_xy(row: int, col: int) -> Tuple[float, float]:
    """
    Map 0-indexed (row, col) with row=0 at top, col=0 at left to assembly-box
    coordinates (x_cm, y_cm) in [0, ASSY_PITCH_CM]^2.
    """
    x_cm = HALF_GAP_CM + (col + 0.5) * PIN_PITCH_CM
    y_cm = HALF_GAP_CM + (16 - row + 0.5) * PIN_PITCH_CM
    return x_cm, y_cm


def validate_layout(name: str, gd_positions: Sequence[Tuple[int, int]]) -> None:
    gt_set = set(GUIDE_TUBE_POSITIONS)
    gd_set = set(gd_positions)
    if len(gd_set) != len(gd_positions):
        raise ValueError(f"Layout {name} has duplicate pin positions.")
    overlap = gd_set & gt_set
    if overlap:
        raise ValueError(f"Layout {name} overlaps guide tubes: {sorted(overlap)}")
    for r, c in gd_positions:
        if not (0 <= r < 17 and 0 <= c < 17):
            raise ValueError(f"Layout {name} has out-of-bounds pin {(r, c)}")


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


def build_materials() -> Dict[str, openmc.Material]:
    """Build exact HFP (900 K fuel / 600 K moderator & structure) PWR materials."""
    # Standard UO2 fuel (4.5 wt% U-235, 10.257 g/cm^3, 900 K)
    uo2 = openmc.Material(name="UO2_4.5pct_900K")
    uo2.set_density("g/cm3", 10.257)
    uo2.add_element("U", 1.0, enrichment=ENRICHMENT_WT_PCT)
    uo2.add_element("O", 2.0)
    uo2.temperature = T_FUEL_K

    # Natural Gd2O3 (94.5% TD -> 7.00 g/cm^3) for exact mass-fraction mixing
    gd2o3 = openmc.Material(name="Gd2O3_pure")
    gd2o3.set_density("g/cm3", 7.00)
    gd2o3.add_element("Gd", 2.0)
    gd2o3.add_element("O", 3.0)
    gd2o3.temperature = T_FUEL_K

    # Gadolinia fuel: 92 wt% UO2 (4.5% U-235) + 8 wt% natural Gd2O3, 900 K
    w_gd = GD2O3_WT_PCT / 100.0
    fuel_gd = openmc.Material.mix_materials([uo2, gd2o3], [1.0 - w_gd, w_gd], "wo")
    fuel_gd.name = "UO2_8wtGd2O3_900K"
    fuel_gd.temperature = T_FUEL_K

    # Helium gap (600 K)
    gap = openmc.Material(name="He_gap_600K")
    gap.set_density("g/cm3", 0.001598)
    gap.add_nuclide("He4", 1.0)
    gap.temperature = T_MOD_CLAD_K

    # Zircaloy-4 cladding & guide/instrument tubes (600 K, VERA composition)
    clad = openmc.Material(name="Zircaloy4_600K")
    clad.set_density("g/cm3", 6.56)
    clad.add_element("Zr", 0.9823, "wo")
    clad.add_element("Sn", 0.0145, "wo")
    clad.add_element("Fe", 0.0021, "wo")
    clad.add_element("Cr", 0.0010, "wo")
    clad.add_element("Hf", 0.0001, "wo")
    clad.temperature = T_MOD_CLAD_K

    # Moderator water (600 K, 0.71 g/cm^3, c_H_in_H2O thermal scattering)
    water = openmc.Material(name="H2O_600K_0.71gcc")
    water.set_density("g/cm3", RHO_WATER_G_CM3)
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    water.temperature = T_MOD_CLAD_K

    return {
        "fuel_uo2": uo2,
        "fuel_gd": fuel_gd,
        "gap": gap,
        "clad": clad,
        "water": water,
    }


def build_model(
    gd_positions: Sequence[Tuple[int, int]],
    particles: int,
    inactive: int,
    active: int,
    seed: int,
    include_mgxs: bool,
) -> Tuple[openmc.Model, dict]:
    """Construct the 2D reflective 17x17 VERA PWR OpenMC model and tallies."""
    # Reset OpenMC auto IDs cleanly per run and ensure bundled openmc binary is on PATH
    openmc.reset_auto_ids()
    py_bin_dir = os.path.dirname(sys.executable)
    if py_bin_dir and py_bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = py_bin_dir + os.pathsep + os.environ.get("PATH", "")

    mats = build_materials()
    has_gd = len(gd_positions) > 0

    mat_list = [mats["fuel_uo2"], mats["gap"], mats["clad"], mats["water"]]
    if has_gd:
        mat_list.append(mats["fuel_gd"])
    materials = openmc.Materials(mat_list)

    # Pin cell cylindrical surfaces
    s_fuel = openmc.ZCylinder(r=R_FUEL_CM)
    s_gap = openmc.ZCylinder(r=R_GAP_CM)
    s_clad = openmc.ZCylinder(r=R_CLAD_CM)
    s_gt_in = openmc.ZCylinder(r=R_GT_IN_CM)
    s_gt_out = openmc.ZCylinder(r=R_GT_OUT_CM)
    s_it_in = openmc.ZCylinder(r=R_IT_IN_CM)
    s_it_out = openmc.ZCylinder(r=R_IT_OUT_CM)

    # Standard UO2 fuel pin universe
    u_uo2 = openmc.Universe(name="uo2_pin")
    u_uo2.add_cells([
        openmc.Cell(fill=mats["fuel_uo2"], region=-s_fuel),
        openmc.Cell(fill=mats["gap"], region=+s_fuel & -s_gap),
        openmc.Cell(fill=mats["clad"], region=+s_gap & -s_clad),
        openmc.Cell(fill=mats["water"], region=+s_clad),
    ])

    # Gadolinia fuel pin universe
    u_gd = openmc.Universe(name="gd_pin")
    if has_gd:
        u_gd.add_cells([
            openmc.Cell(fill=mats["fuel_gd"], region=-s_fuel),
            openmc.Cell(fill=mats["gap"], region=+s_fuel & -s_gap),
            openmc.Cell(fill=mats["clad"], region=+s_gap & -s_clad),
            openmc.Cell(fill=mats["water"], region=+s_clad),
        ])

    # Guide tube universe
    u_gt = openmc.Universe(name="guide_tube")
    u_gt.add_cells([
        openmc.Cell(fill=mats["water"], region=-s_gt_in),
        openmc.Cell(fill=mats["clad"], region=+s_gt_in & -s_gt_out),
        openmc.Cell(fill=mats["water"], region=+s_gt_out),
    ])

    # Center instrument tube universe
    u_it = openmc.Universe(name="instrument_tube")
    u_it.add_cells([
        openmc.Cell(fill=mats["water"], region=-s_it_in),
        openmc.Cell(fill=mats["clad"], region=+s_it_in & -s_it_out),
        openmc.Cell(fill=mats["water"], region=+s_it_out),
    ])

    # 17x17 RectLattice (universes[row][col]: row 0 = top (+y), col 0 = left (-x))
    gt_set = set(GUIDE_TUBE_POSITIONS)
    gd_set = set(gd_positions)
    lat_grid = []
    for r in range(17):
        row_u = []
        for c in range(17):
            if (r, c) == INSTRUMENT_TUBE_POS:
                row_u.append(u_it)
            elif (r, c) in gt_set:
                row_u.append(u_gt)
            elif (r, c) in gd_set:
                row_u.append(u_gd)
            else:
                row_u.append(u_uo2)
        lat_grid.append(row_u)

    lat_half = 8.5 * PIN_PITCH_CM
    lattice = openmc.RectLattice(name="pwr_17x17")
    lattice.lower_left = (-lat_half, -lat_half)
    lattice.pitch = (PIN_PITCH_CM, PIN_PITCH_CM)
    lattice.universes = lat_grid
    lattice.outer = openmc.Universe(cells=[openmc.Cell(fill=mats["water"])])

    # Reflective assembly box (21.50 x 21.50 x 1.0 cm)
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
    root_universe = openmc.Universe(name="root", cells=[root_cell])
    geometry = openmc.Geometry(root_universe)

    # Settings
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = int(particles)
    settings.inactive = int(inactive)
    settings.batches = int(inactive + active)
    settings.seed = int(seed)
    settings.temperature = {"method": "interpolation", "default": T_MOD_CLAD_K}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(
            (-lat_half, -lat_half, -Z_HALF_CM),
            (+lat_half, +lat_half, +Z_HALF_CM),
        ),
        constraints={"fissionable": True},
    )
    # No summary.h5 or tallies.out needed (lean direct global 2-group tallies)
    settings.output = {"summary": False, "tallies": False}

    # Tallies
    tallies = openmc.Tallies()
    handles: dict = {}

    # 17x17 pin mesh matching the exact lattice grid
    pin_mesh = openmc.RegularMesh(name="pin_mesh_17x17")
    pin_mesh.dimension = [17, 17]
    pin_mesh.lower_left = [-lat_half, -lat_half]
    pin_mesh.upper_right = [+lat_half, +lat_half]
    mesh_filter = openmc.MeshFilter(pin_mesh)
    handles["pin_mesh"] = pin_mesh

    # Per-pin fission & power tally (all runs)
    t_fiss = openmc.Tally(name="pin_fission")
    t_fiss.filters = [mesh_filter]
    t_fiss.scores = ["fission", "kappa-fission"]
    tallies.append(t_fiss)
    handles["pin_fission"] = t_fiss

    # Poisoned runs: per-pin Gd absorption split at 0.625 eV (for a_i and epithermal fraction f)
    if has_gd:
        e_filter = openmc.EnergyFilter([0.0, THERMAL_CUTOFF_EV, 20.0e6])
        mat_gd_filter = openmc.MaterialFilter([mats["fuel_gd"]])

        t_gd = openmc.Tally(name="gd_pin_absorption")
        t_gd.filters = [mesh_filter, mat_gd_filter, e_filter]
        t_gd.nuclides = GD_NUCLIDES
        t_gd.scores = ["absorption"]
        tallies.append(t_gd)
        handles["gd_pin_absorption"] = t_gd

        # Also tally total fuel_gd material absorption per pin for diagnostics
        t_gd_mat = openmc.Tally(name="gd_pin_total_mat_absorption")
        t_gd_mat.filters = [mesh_filter, mat_gd_filter, e_filter]
        t_gd_mat.scores = ["absorption"]
        tallies.append(t_gd_mat)
        handles["gd_pin_total_mat_absorption"] = t_gd_mat

    # Clean run: lean global 2-group tallies at 0.625 eV cutoff (zero UniverseFilter / summary.h5 overhead)
    if include_mgxs:
        e_in = openmc.EnergyFilter([0.0, THERMAL_CUTOFF_EV, 20.0e6])
        e_out = openmc.EnergyoutFilter([0.0, THERMAL_CUTOFF_EV, 20.0e6])
        p1_filter = openmc.LegendreFilter(order=1)

        # 1) Tracklength 2-group flux, absorption, nu-fission, total
        t_2g_tl = openmc.Tally(name="mgxs_2g_tl")
        t_2g_tl.estimator = "tracklength"
        t_2g_tl.filters = [e_in]
        t_2g_tl.scores = ["flux", "absorption", "nu-fission", "total"]
        tallies.append(t_2g_tl)

        # 2) Analog 2-group scattering matrix (nu-scatter + scatter for exact (n,2n) reduction)
        t_2g_scat = openmc.Tally(name="mgxs_2g_scat")
        t_2g_scat.estimator = "analog"
        t_2g_scat.filters = [e_in, e_out]
        t_2g_scat.scores = ["nu-scatter", "scatter"]
        tallies.append(t_2g_scat)

        # 3) Analog P1 inflow-scattering tally (matches openmc.mgxs.DiffusionCoefficient(nu=True))
        t_2g_p1 = openmc.Tally(name="mgxs_2g_p1")
        t_2g_p1.estimator = "analog"
        t_2g_p1.filters = [e_out, p1_filter]
        t_2g_p1.scores = ["nu-scatter"]
        tallies.append(t_2g_p1)

        # 4) Analog 2-group flux for ratio variance reduction on analog scatter/P1 cross sections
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
    """
    Extract a 17x17 array indexed [row, col] (row=0 top, col=0 left) of (mean, std)
    from a RegularMesh(17, 17) tally using pure NumPy and pin_mesh.indices.
    """
    mean_flat = tally.get_reshaped_data(value="mean").reshape(289, -1)[:, score_index]
    std_flat = tally.get_reshaped_data(value="std_dev").reshape(289, -1)[:, score_index]
    mean_arr = np.zeros((17, 17), dtype=float)
    std_arr = np.zeros((17, 17), dtype=float)
    for flat_idx, (ix, iy) in enumerate(pin_mesh.indices):
        lat_row = 16 - (iy - 1)   # iy=1 bottom -> row=16; iy=17 top -> row=0
        lat_col = ix - 1          # ix=1 left -> col=0; ix=17 right -> col=16
        mean_arr[lat_row, lat_col] = float(mean_flat[flat_idx])
        std_arr[lat_row, lat_col] = float(std_flat[flat_idx])
    return mean_arr, std_arr


def extract_gd_pin_absorption(
    tally: openmc.Tally,
    pin_mesh: openmc.RegularMesh,
    gd_positions: Sequence[Tuple[int, int]],
) -> Tuple[List[dict], float]:
    """
    Extract per-pin Gd absorption split at 0.625 eV (summed across all 7 Gd isotopes),
    verifying exact mesh-to-lattice alignment via non-Gd zero assertion.
    Tally filter order: [MeshFilter(289), MaterialFilter(1), EnergyFilter(2)],
    nuclides=7 Gd isotopes, scores=1 ('absorption').
    Returns (gd_pins_list, assembly_epithermal_fraction_f).
    """
    # Shape: (289, 1, 2, 7, 1) -> reshape to (289, 2, 7)
    mean_raw = tally.get_reshaped_data(value="mean").reshape(289, 2, len(GD_NUCLIDES))
    std_raw = tally.get_reshaped_data(value="std_dev").reshape(289, 2, len(GD_NUCLIDES))

    # Sum across Gd nuclides; EnergyFilter bin 0 = thermal [0, 0.625 eV], bin 1 = epithermal [0.625, 20 MeV]
    th_flat = np.sum(mean_raw[:, 0, :], axis=1)
    epi_flat = np.sum(mean_raw[:, 1, :], axis=1)
    th_var_flat = np.sum(std_raw[:, 0, :] ** 2, axis=1)
    epi_var_flat = np.sum(std_raw[:, 1, :] ** 2, axis=1)

    th_mean = np.zeros((17, 17), dtype=float)
    th_var = np.zeros((17, 17), dtype=float)
    epi_mean = np.zeros((17, 17), dtype=float)
    epi_var = np.zeros((17, 17), dtype=float)

    for flat_idx, (ix, iy) in enumerate(pin_mesh.indices):
        lat_row = 16 - (iy - 1)
        lat_col = ix - 1
        th_mean[lat_row, lat_col] = float(th_flat[flat_idx])
        th_var[lat_row, lat_col] = float(th_var_flat[flat_idx])
        epi_mean[lat_row, lat_col] = float(epi_flat[flat_idx])
        epi_var[lat_row, lat_col] = float(epi_var_flat[flat_idx])

    # Strict geometry-to-mesh alignment self-check!
    gd_set = set(gd_positions)
    for r in range(17):
        for c in range(17):
            tot_rc = th_mean[r, c] + epi_mean[r, c]
            if (r, c) in gd_set:
                if tot_rc <= 0.0:
                    raise RuntimeError(f"Mesh alignment error: Gd pin {(r, c)} recorded zero absorption!")
            else:
                if tot_rc > 0.0:
                    raise RuntimeError(f"Mesh alignment error: non-Gd pin {(r, c)} recorded Gd absorption {tot_rc}!")

    gd_records = []
    tot_th_all = 0.0
    tot_epi_all = 0.0
    for r, c in gd_positions:
        a_th = float(th_mean[r, c])
        a_epi = float(epi_mean[r, c])
        a_tot = a_th + a_epi
        a_std = float(math.sqrt(th_var[r, c] + epi_var[r, c]))
        x_cm, y_cm = pin_rc_to_box_xy(r, c)
        tot_th_all += a_th
        tot_epi_all += a_epi
        gd_records.append({
            "row": int(r),
            "col": int(c),
            "x_cm": x_cm,
            "y_cm": y_cm,
            "gd_abs_thermal": a_th,
            "gd_abs_epithermal": a_epi,
            "gd_abs_total": a_tot,
            "gd_abs_total_std": a_std,
            "f_epi_pin": float(a_epi / a_tot) if a_tot > 0 else 0.0,
        })

    f_epi_assy = float(tot_epi_all / (tot_th_all + tot_epi_all))
    return gd_records, f_epi_assy


def run_single_case(
    run_name: str,
    gd_positions: Sequence[Tuple[int, int]],
    particles: int,
    inactive: int,
    active: int,
    seed: int,
    out_dir: str,
    work_root: str,
    threads: Optional[int],
    xs_xml: str,
    force: bool = False,
) -> dict:
    """Execute one OpenMC Stage 1 run (or load cached JSON if already completed)."""
    validate_layout(run_name, gd_positions)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"{run_name}.json")
    active_histories = int(particles * active)

    # Resume-safe skip check
    if not force and os.path.isfile(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if int(existing.get("active_histories", -1)) == active_histories and int(existing.get("seed", -1)) == int(seed):
                k_val = existing["k_inf"]
                k_sd = existing["k_inf_std"] * 1e5
                spd = existing["active_hist_per_sec"]
                print(f"[SKIP] {run_name:<22} | k_inf={k_val:.5f} +/- {k_sd:4.1f} pcm | {spd:7.0f} hist/s | cached -> {os.path.basename(out_json)}")
                return existing
        except Exception:
            pass

    include_mgxs = len(gd_positions) == 0
    work_dir = os.path.join(work_root, run_name)
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    os.environ["OPENMC_CROSS_SECTIONS"] = xs_xml
    model, handles = build_model(
        gd_positions=gd_positions,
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

        # Per-pin fission & power
        pin_mesh = handles["pin_mesh"]
        t_fiss = sp.get_tally(name="pin_fission")
        fiss_mean, fiss_std = extract_pin_mesh_2d(t_fiss, pin_mesh, score_index=0)
        kfiss_mean, kfiss_std = extract_pin_mesh_2d(t_fiss, pin_mesh, score_index=1)

        # Verify guide tubes have strictly 0 fission and all 264 fuel pins > 0
        gt_set = set(GUIDE_TUBE_POSITIONS)
        for r in range(17):
            for c in range(17):
                if (r, c) in gt_set:
                    if fiss_mean[r, c] != 0.0:
                        raise RuntimeError(f"Mesh alignment error: guide tube {(r, c)} has fission {fiss_mean[r, c]}!")
                else:
                    if fiss_mean[r, c] <= 0.0:
                        raise RuntimeError(f"Mesh alignment error: fuel pin {(r, c)} has zero fission!")

        # Normalize pin powers over the 264 fuel pins (mean = 1.0)
        fuel_mask = np.ones((17, 17), dtype=bool)
        for gr, gc in gt_set:
            fuel_mask[gr, gc] = False
        mean_kfiss = float(np.mean(kfiss_mean[fuel_mask]))
        mean_fiss = float(np.mean(fiss_mean[fuel_mask]))

        pin_powers = []
        for r in range(17):
            for c in range(17):
                if fuel_mask[r, c]:
                    x_cm, y_cm = pin_rc_to_box_xy(r, c)
                    pin_powers.append({
                        "row": r,
                        "col": c,
                        "x_cm": x_cm,
                        "y_cm": y_cm,
                        "fission": float(fiss_mean[r, c]),
                        "fission_std": float(fiss_std[r, c]),
                        "power_norm": float(kfiss_mean[r, c] / mean_kfiss),
                        "fission_norm": float(fiss_mean[r, c] / mean_fiss),
                    })

        result = {
            "run_name": run_name,
            "n_gd_pins": len(gd_positions),
            "seed": int(seed),
            "particles": int(particles),
            "inactive": int(inactive),
            "active": int(active),
            "active_histories": active_histories,
            "wall_time_s": float(wall_s),
            "active_time_s": active_s,
            "active_hist_per_sec": active_hist_per_sec,
            "k_inf": k_val,
            "k_inf_std": k_std,
            "cross_sections": xs_xml,
            "temperatures_K": {"fuel": T_FUEL_K, "moderator_and_clad": T_MOD_CLAD_K},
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
            # EnergyFilter / EnergyoutFilter bin order: 0 = thermal [0, 0.625 eV], 1 = fast [0.625, 20 MeV]
            t_tl = sp.get_tally(name="mgxs_2g_tl")
            tl_mean = t_tl.get_reshaped_data(value="mean").reshape(2, 4)  # [e_bin, score]
            flux_th, flux_fast = float(tl_mean[0, 0]), float(tl_mean[1, 0])
            abs_th, abs_fast = float(tl_mean[0, 1]), float(tl_mean[1, 1])
            nuf_th, nuf_fast = float(tl_mean[0, 2]), float(tl_mean[1, 2])
            tot_th, tot_fast = float(tl_mean[0, 3]), float(tl_mean[1, 3])

            t_an = sp.get_tally(name="mgxs_2g_an_flux")
            an_mean = t_an.get_reshaped_data(value="mean").reshape(2, 3)  # [e_bin, (flux, abs, nufiss)]
            an_flux_th, an_flux_fast = float(an_mean[0, 0]), float(an_mean[1, 0])

            t_sc = sp.get_tally(name="mgxs_2g_scat")
            sc_mean = t_sc.get_reshaped_data(value="mean").reshape(2, 2, 2)  # [e_in, e_out, (nu-scat, scat)]
            # Downscatter: fast(1) -> thermal(0); Upscatter: thermal(0) -> fast(1)
            nusc_12 = float(sc_mean[1, 0, 0])
            nusc_21 = float(sc_mean[0, 1, 0])
            # Net (n,2n) neutron multiplication in each group: sum_out(nu-scatter - scatter)
            n2n_fast = float(np.sum(sc_mean[1, :, 0] - sc_mean[1, :, 1]))
            n2n_th = float(np.sum(sc_mean[0, :, 0] - sc_mean[0, :, 1]))

            # P1 inflow scattering (EnergyoutFilter [th=0, fast=1], LegendreFilter [P0=0, P1=1])
            t_p1 = sp.get_tally(name="mgxs_2g_p1")
            p1_mean = t_p1.get_reshaped_data(value="mean").reshape(2, 2)  # [e_out, legendre_order]
            p1_th = float(p1_mean[0, 1])
            p1_fast = float(p1_mean[1, 1])

            # Group constants (using consistent tracklength flux for TL scores and analog flux for analog scores)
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

            # Also compute exact raw (no n,2n reduction) k_0 for comparison
            sr1_raw = sa1_raw + s12
            sr2_raw = sa2_raw + s21
            k0_2g_raw = (nsf1 * sr2_raw + nsf2 * s12) / (sr1_raw * sr2_raw - s12 * s21)

            area = ASSY_PITCH_CM * ASSY_PITCH_CM
            result["two_group_constants"] = {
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
            result["clean_pin_powers"] = pin_powers
            extra_msg = f"k2g_diff={(k0_2g - k_val)*1e5:+.1f} pcm | w={w_2g:.3f}"
        else:
            t_gd = sp.get_tally(name="gd_pin_absorption")
            gd_records, f_epi = extract_gd_pin_absorption(t_gd, pin_mesh, gd_positions)
            sum_a = sum(p["gd_abs_total"] for p in gd_records)
            result["gd_pins"] = gd_records
            result["sum_gd_absorption"] = float(sum_a)
            result["epithermal_fraction_f"] = float(f_epi)
            result["pin_powers"] = pin_powers
            extra_msg = f"sum_a={sum_a:.5f} | f_epi={f_epi:.4f}"

    # Atomic checkpoint write to Drive
    tmp_json = out_json + ".tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp_json, out_json)

    # Clean up scratch statepoint/xml for this run to preserve SSD space
    shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"[DONE] {run_name:<22} | k_inf={k_val:.5f} +/- {k_std*1e5:4.1f} pcm | "
        f"{extra_msg} | {active_hist_per_sec:7.0f} hist/s | {wall_s:5.1f}s -> {os.path.basename(out_json)}"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 OpenMC runner for Gadolinia Shadowing PWR.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="full",
        help="'smoke' runs clean + gd12 at 10k active histories; 'full' runs all 5 Stage 1 runs (4M + 4x2M).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for JSON checkpoints (default: Drive pilot_runs or pilot_runs/smoke_test).",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="/tmp/openmc_stage1_work",
        help="Fast local SSD scratch directory for OpenMC XML/H5 files.",
    )
    parser.add_argument(
        "--xs-xml",
        type=str,
        default=None,
        help="Path to ENDF/B-VIII.0 cross_sections.xml (auto-detected if omitted).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count(),
        help="Number of OpenMP threads (default: all logical CPU cores).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if a matching JSON checkpoint already exists.",
    )
    args = parser.parse_args()

    xs_xml = resolve_cross_sections_xml(args.xs_xml)
    if args.out_dir is None:
        base = "/content/drive/MyDrive/gd_shadowing/pilot_runs"
        out_dir = os.path.join(base, "smoke_test") if args.mode == "smoke" else base
    else:
        out_dir = args.out_dir

    if args.mode == "smoke":
        # Tiny 10k active-history smoke test (clean + 12-pin)
        plan = [
            ("clean", [], 500, 10, 20, 42),
            ("gd12", GD12_POSITIONS, 500, 10, 20, 101),
        ]
    else:
        # Full 5-run Stage 1 pilot (4M clean + 4 x 2M poisoned = 12M active histories)
        plan = [
            ("clean", [], 20000, 50, 200, 42),
            ("gd12", GD12_POSITIONS, 20000, 50, 100, 101),
            ("gd24_sym", GD24_SYM_POSITIONS, 20000, 50, 100, 201),
            ("gd24_clustered_seed1", GD24_CLUSTERED_POSITIONS, 20000, 50, 100, 1001),
            ("gd24_clustered_seed2", GD24_CLUSTERED_POSITIONS, 20000, 50, 100, 2002),
        ]

    print(
        f"=== STAGE 1 RUNNER ({args.mode.upper()}) | threads={args.threads} | "
        f"XS={os.path.basename(os.path.dirname(xs_xml))} | out={out_dir} ==="
    )
    t_all = time.perf_counter()
    for name, gd_pos, npart, ninact, nact, seed in plan:
        run_single_case(
            run_name=name,
            gd_positions=gd_pos,
            particles=npart,
            inactive=ninact,
            active=nact,
            seed=seed,
            out_dir=out_dir,
            work_root=args.work_dir,
            threads=args.threads,
            xs_xml=xs_xml,
            force=args.force,
        )
    print(f"=== STAGE 1 ({args.mode.upper()}) COMPLETE in {time.perf_counter() - t_all:.1f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
