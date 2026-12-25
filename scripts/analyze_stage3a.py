#!/usr/bin/env python3
"""
Stage 3A: Physics Scaling Analysis, MC Noise Floor & Residual Audit.

Consumes compiled_dataset.json (produced by scripts/compile_dataset.py) and
executes the full Stage 3A analysis (NO ML/GNN training):
  1. True Monte Carlo noise floor from all 8 duplicate-seed pairs (A5_noise_dups).
  2. Exact two-group shadowing kernel H_ij & (s_0, lambda) fits across all 12
     physical regimes (Nominal HFP + B01-B11), plus blueprint scaling test
     lambda ~ c * (1 - f_epi)^2.
  3. Block A pure-physics extrapolation onto Test A (N in {16, 20, 24}:
     symmetric, random, clustered) when fitted strictly on train_cv (N <= 12).
  4. Guide-tube heterogeneity & spectral hardening residual audit across
     Block A and Block B.
  5. Publication-grade figures (SVG + 300 DPI PNG) saved to Google Drive and
     lightweight summary JSON saved to results/stage3a_physics_summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import j1
from scipy.stats import pearsonr, spearmanr


# =============================================================================
# Geometry & Regime Ordering
# =============================================================================
PIN_PITCH_CM = 1.26
ASSY_PITCH_CM = 21.50
HALF_GAP_CM = 0.5 * (ASSY_PITCH_CM - 17 * PIN_PITCH_CM)
R_FUEL_CM = 0.4096

GUIDE_TUBE_POSITIONS = [
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 8), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
]
GT_SET = set(GUIDE_TUBE_POSITIONS)
FUEL_PINS = [(r, c) for r in range(17) for c in range(17) if (r, c) not in GT_SET]
PIN_TO_IDX = {rc: idx for idx, rc in enumerate(FUEL_PINS)}

REGIME_ORDER = [
    ("nominal_hfp", "Nominal HFP (8% Gd)", "Nominal"),
    ("gd2pct", "B01: 2 wt% Gd2O3", "Gd wt%"),
    ("gd4pct", "B02: 4 wt% Gd2O3", "Gd wt%"),
    ("gd12pct", "B03: 12 wt% Gd2O3", "Gd wt%"),
    ("boron600", "B04: 600 ppm B", "Soluble B"),
    ("boron1200", "B05: 1200 ppm B", "Soluble B"),
    ("rho045", "B06: H2O 0.45 g/cm3", "H2O density"),
    ("rho065", "B07: H2O 0.65 g/cm3", "H2O density"),
    ("rho076", "B08: H2O 0.76 g/cm3", "H2O density"),
    ("enr3pct", "B09: 3.0 wt% U-235", "Enrichment"),
    ("erbia6pct", "B10: 6 wt% Er2O3", "Alt. absorber"),
    ("b4c2pct", "B11: 2 wt% B4C (Al2O3)", "Alt. absorber"),
]


def pin_rc_to_box_xy(row: int, col: int) -> Tuple[float, float]:
    return (
        HALF_GAP_CM + (col + 0.5) * PIN_PITCH_CM,
        HALF_GAP_CM + (16 - row + 0.5) * PIN_PITCH_CM,
    )


# =============================================================================
# Exact Two-Group Shadowing Kernel (identical to analyze_stage1.py)
# =============================================================================
def compute_two_group_derived(c2g: dict) -> dict:
    sr1 = float(c2g["Sigma_r1"])
    sr2 = float(c2g["Sigma_r2"])
    s12 = float(c2g["Sigma_12"])
    s21 = float(c2g["Sigma_21"])
    nsf1 = float(c2g["nu_Sigma_f1"])
    nsf2 = float(c2g["nu_Sigma_f2"])

    delta0 = sr1 * sr2 - s12 * s21
    k0_2g = (nsf1 * sr2 + nsf2 * s12) / delta0
    w = (nsf2 * sr1 + nsf1 * s21) / delta0
    g00 = sr1 / delta0
    phi2_total_2g = s12 / delta0
    h00 = sr1 / s12
    return {
        "delta0": delta0,
        "k0_2g": k0_2g,
        "w": w,
        "G_00": g00,
        "Phi2_total_2g": phi2_total_2g,
        "H_00": h00,
    }


def g_of_q(q: np.ndarray | float, c2g: dict, k_ref: float) -> np.ndarray | float:
    d1 = float(c2g["D_1"])
    d2 = float(c2g["D_2"])
    sr1 = float(c2g["Sigma_r1"])
    sr2 = float(c2g["Sigma_r2"])
    s12 = float(c2g["Sigma_12"])
    s21 = float(c2g["Sigma_21"])
    nsf1 = float(c2g["nu_Sigma_f1"])
    nsf2 = float(c2g["nu_Sigma_f2"])

    q2 = np.asarray(q, dtype=float) ** 2
    num = d1 * q2 + sr1 - nsf1 / k_ref
    den = num * (d2 * q2 + sr2) - s12 * (nsf2 / k_ref + s21)
    return num / den


def disk_form_factor(q: np.ndarray | float, r_pin: float) -> np.ndarray | float:
    x = np.asarray(q, dtype=float) * r_pin
    out = np.ones_like(x, dtype=float)
    nz = x > 1e-12
    out[nz] = 2.0 * j1(x[nz]) / x[nz]
    return float(out) if np.ndim(q) == 0 else out


def compute_free_space_self_term(c2g: dict, bar_phi_2: float, r_pin: float) -> float:
    d1 = float(c2g["D_1"])
    d2 = float(c2g["D_2"])
    sr1 = float(c2g["Sigma_r1"])
    sr2 = float(c2g["Sigma_r2"])
    s12 = float(c2g["Sigma_12"])
    s21 = float(c2g["Sigma_21"])

    def integrand(q: float) -> float:
        q2 = q * q
        g_nf = (d1 * q2 + sr1) / ((d1 * q2 + sr1) * (d2 * q2 + sr2) - s12 * s21)
        f = disk_form_factor(q, r_pin)
        return g_nf * (f * f) * q

    val, _ = quad(integrand, 0.0, np.inf, limit=200, epsabs=1e-10, epsrel=1e-9)
    return val / (2.0 * math.pi * bar_phi_2)


def build_full_264_kernel(
    c2g: dict,
    assy_pitch_cm: float = ASSY_PITCH_CM,
    r_pin_cm: float = R_FUEL_CM,
    max_mode: int = 60,
    subtract_self: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    Precompute the exact 264x264 shadowing kernel H_ij over all 264 fuel pin slots
    for a given clean-lattice two-group constant set. Any N-pin run's kernel is
    identically H_full[np.ix_(pin_indices, pin_indices)].
    """
    derived = compute_two_group_derived(c2g)
    k0_2g = derived["k0_2g"]
    L = float(assy_pitch_cm)
    A = L * L
    bar_phi_2 = derived["Phi2_total_2g"] / A

    coords = np.array([pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)
    xs = coords[:, 0]
    ys = coords[:, 1]
    N = len(FUEL_PINS)

    m_vals = np.arange(0, max_mode + 1)
    eps = np.where(m_vals == 0, 1.0, 2.0)
    cx = np.sqrt(eps[:, None] / L) * np.cos(np.outer(m_vals * math.pi / L, xs))
    cy = np.sqrt(eps[:, None] / L) * np.cos(np.outer(m_vals * math.pi / L, ys))

    mm, nn = np.meshgrid(m_vals, m_vals, indexing="ij")
    q_grid = np.sqrt((mm * math.pi / L) ** 2 + (nn * math.pi / L) ** 2)

    W = np.zeros_like(q_grid, dtype=float)
    nz = (mm > 0) | (nn > 0)
    q_nz = q_grid[nz]
    W[nz] = g_of_q(q_nz, c2g, k0_2g) * (disk_form_factor(q_nz, r_pin_cm) ** 2) / bar_phi_2
    W[0, 0] = derived["G_00"] / bar_phi_2

    psi = (cx[:, None, :] * cy[None, :, :]).reshape(-1, N)
    w_flat = W.reshape(-1)
    H_full = (psi * w_flat[:, None]).T @ psi

    c_self = compute_free_space_self_term(c2g, bar_phi_2, r_pin_cm) if subtract_self else 0.0
    if subtract_self:
        H_full = H_full - c_self * np.eye(N)

    meta = {
        "k0_2g": float(k0_2g),
        "w_2g": float(derived["w"]),
        "G_00": float(derived["G_00"]),
        "H_00": float(derived["H_00"]),
        "bar_phi_2": float(bar_phi_2),
        "c_self": float(c_self),
        "max_mode": int(max_mode),
        "L1_cm": float(math.sqrt(float(c2g["D_1"]) / float(c2g["Sigma_r1"]))),
        "L2_cm": float(math.sqrt(float(c2g["D_2"]) / float(c2g["Sigma_r2"]))),
    }
    return H_full, meta


def predict_absorption(p: np.ndarray, H: np.ndarray, s0: float, lam: float) -> np.ndarray:
    s = s0 * p
    A_mat = np.eye(len(p)) + lam * (s[:, None] * H)
    return np.linalg.solve(A_mat, s)


# =============================================================================
# Pre-extracted Run Objects & Joint Multi-Run Fitting
# =============================================================================
def prepare_run_arrays(
    run: dict,
    kernels_by_clean: Dict[str, np.ndarray],
) -> dict:
    pins = run["absorber_pins"]
    rc = [(int(p["row"]), int(p["col"])) for p in pins]
    idxs = np.array([PIN_TO_IDX[k] for k in rc], dtype=int)
    H_sub = kernels_by_clean[run["clean_ref"]][np.ix_(idxs, idxs)]
    p_clean = np.array([float(p["clean_power_norm"]) for p in pins], dtype=float)
    a_tot = np.array([float(p["abs_total"]) for p in pins], dtype=float)
    a_std = np.array([float(p["abs_total_std"]) for p in pins], dtype=float)
    a_th = np.array([float(p["abs_thermal"]) for p in pins], dtype=float)
    a_epi = np.array([float(p["abs_epithermal"]) for p in pins], dtype=float)
    f_pin = np.array([float(p["f_epi_pin"]) for p in pins], dtype=float)

    # Local absorber-to-absorber neighbor counts (Manhattan=1 touching, Chebyshev=1 Moore, dist<=2.5)
    rc_arr = np.array(rc, dtype=float)
    dr = np.abs(rc_arr[:, 0:1] - rc_arr[None, :, 0])
    dc = np.abs(rc_arr[:, 1:2] - rc_arr[None, :, 1])
    manh = dr + dc
    cheb = np.maximum(dr, dc)
    eucl = np.hypot(dr, dc)
    n_touch_abs = np.sum((manh == 1), axis=1).astype(int)
    n_moore_abs = np.sum((cheb == 1), axis=1).astype(int)
    n_r2_abs = np.sum((eucl > 0.0) & (eucl <= 2.5), axis=1).astype(int)

    return {
        "run_id": run["run_id"],
        "block": run["block"],
        "subblock": run["subblock"],
        "split": run["split"],
        "condition_id": run["condition"]["condition_id"],
        "clean_ref": run["clean_ref"],
        "layout_family": run["layout_family"],
        "n_pins": int(run["n_pins"]),
        "duplicate_of": run.get("duplicate_of"),
        "k_inf": float(run["k_inf"]),
        "k_inf_std": float(run["k_inf_std"]),
        "f_epi": float(run["epithermal_fraction_f"]),
        "rc": rc,
        "H": H_sub,
        "p_clean": p_clean,
        "a_tot": a_tot,
        "a_std": a_std,
        "a_th": a_th,
        "a_epi": a_epi,
        "f_pin": f_pin,
        "adj_ortho_gt": np.array([bool(p["adj_ortho_gt"]) for p in pins], dtype=bool),
        "adj_moore_gt": np.array([bool(p["adj_moore_gt"]) for p in pins], dtype=bool),
        "n_ortho_gt": np.array([int(p["n_ortho_gt_neighbors"]) for p in pins], dtype=int),
        "n_moore_gt": np.array([int(p["n_moore_gt_neighbors"]) for p in pins], dtype=int),
        "min_gt_dist": np.array([float(p["min_gt_dist_pitch"]) for p in pins], dtype=float),
        "n_touch_abs": n_touch_abs,
        "n_moore_abs": n_moore_abs,
        "n_r2_abs": n_r2_abs,
    }


def fit_regime_parameters(
    run_objs: Sequence[dict],
    fix_lambda: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Jointly fit (s0, lambda) — or s0 alone if fix_lambda is set — by minimizing
    relative RMS error across all pins in run_objs.
    """
    ratios = np.concatenate([r["a_tot"] / r["p_clean"] for r in run_objs])
    s0_init = float(np.median(ratios)) * 1.15

    if fix_lambda is not None:
        lam_fixed = float(fix_lambda)

        def res_s0(x: np.ndarray) -> np.ndarray:
            s0 = float(x[0])
            parts = []
            for r in run_objs:
                ap = predict_absorption(r["p_clean"], r["H"], s0, lam_fixed)
                parts.append((ap - r["a_tot"]) / r["a_tot"])
            return np.concatenate(parts)

        opt = least_squares(res_s0, x0=[s0_init], bounds=([1e-6], [1.0]))
        rms_pct = float(np.sqrt(np.mean(opt.fun ** 2)) * 100.0)
        return float(opt.x[0]), lam_fixed, rms_pct

    best = None
    for lam0 in (0.3, 0.7, 1.0):
        def res_both(x: np.ndarray) -> np.ndarray:
            s0, lam = float(x[0]), float(x[1])
            parts = []
            for r in run_objs:
                ap = predict_absorption(r["p_clean"], r["H"], s0, lam)
                parts.append((ap - r["a_tot"]) / r["a_tot"])
            return np.concatenate(parts)

        opt = least_squares(
            res_both,
            x0=[s0_init, lam0],
            bounds=([1e-6, 0.0], [1.0, 3.0]),
        )
        cost = float(opt.cost)
        if best is None or cost < best[0]:
            best = (cost, float(opt.x[0]), float(opt.x[1]), float(np.sqrt(np.mean(opt.fun ** 2)) * 100.0))

    assert best is not None
    return best[1], best[2], best[3]


def evaluate_model_on_runs(
    run_objs: Sequence[dict],
    s0: float,
    lam: float,
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    """Evaluate per-pin relative RMS%/bias% and unfitted-w k_inf errors on run_objs."""
    pin_rel_errs: List[np.ndarray] = []
    k_errs_pcm: List[float] = []
    k_errs_exact_a_pcm: List[float] = []
    pin_records: List[dict] = []

    for r in run_objs:
        ap = predict_absorption(r["p_clean"], r["H"], s0, lam)
        rel_pct = (ap - r["a_tot"]) / r["a_tot"] * 100.0
        pin_rel_errs.append(rel_pct)

        k0 = k0_mc_by_clean[r["clean_ref"]]
        w = w_by_clean[r["clean_ref"]]
        k_pred = k0 - w * float(np.sum(ap))
        k_exact_a = k0 - w * float(np.sum(r["a_tot"]))
        k_errs_pcm.append((k_pred - r["k_inf"]) * 1e5)
        k_errs_exact_a_pcm.append((k_exact_a - r["k_inf"]) * 1e5)

        # Predicted shadowing depression factor lambda * (H @ a_pred)
        dep = lam * (r["H"] @ ap)

        for i in range(r["n_pins"]):
            gt_class = (
                "ortho" if r["adj_ortho_gt"][i]
                else ("diag_only" if r["adj_moore_gt"][i] else "non_gt")
            )
            pin_records.append({
                "run_id": r["run_id"],
                "block": r["block"],
                "split": r["split"],
                "condition_id": r["condition_id"],
                "layout_family": r["layout_family"],
                "n_pins": r["n_pins"],
                "row": r["rc"][i][0],
                "col": r["rc"][i][1],
                "a_mc": float(r["a_tot"][i]),
                "a_pred": float(ap[i]),
                "rel_err_pct": float(rel_pct[i]),
                "f_epi_pin": float(r["f_pin"][i]),
                "gt_class": gt_class,
                "n_ortho_gt": int(r["n_ortho_gt"][i]),
                "n_moore_gt": int(r["n_moore_gt"][i]),
                "min_gt_dist": float(r["min_gt_dist"][i]),
                "n_touch_abs": int(r["n_touch_abs"][i]),
                "n_moore_abs": int(r["n_moore_abs"][i]),
                "n_r2_abs": int(r["n_r2_abs"][i]),
                "shadow_dep": float(dep[i]),
            })

    all_rel = np.concatenate(pin_rel_errs) if pin_rel_errs else np.array([], dtype=float)
    k_arr = np.array(k_errs_pcm, dtype=float)
    k_ex = np.array(k_errs_exact_a_pcm, dtype=float)

    return {
        "n_runs": len(run_objs),
        "n_pins_total": int(len(all_rel)),
        "pin_rms_pct": float(np.sqrt(np.mean(all_rel ** 2))) if len(all_rel) else float("nan"),
        "pin_mae_pct": float(np.mean(np.abs(all_rel))) if len(all_rel) else float("nan"),
        "pin_bias_pct": float(np.mean(all_rel)) if len(all_rel) else float("nan"),
        "pin_p95_abs_pct": float(np.percentile(np.abs(all_rel), 95)) if len(all_rel) else float("nan"),
        "k_rms_pcm": float(np.sqrt(np.mean(k_arr ** 2))) if len(k_arr) else float("nan"),
        "k_mae_pcm": float(np.mean(np.abs(k_arr))) if len(k_arr) else float("nan"),
        "k_bias_pcm": float(np.mean(k_arr)) if len(k_arr) else float("nan"),
        "k_max_abs_pcm": float(np.max(np.abs(k_arr))) if len(k_arr) else float("nan"),
        "k_w_only_rms_pcm": float(np.sqrt(np.mean(k_ex ** 2))) if len(k_ex) else float("nan"),
        "k_w_only_bias_pcm": float(np.mean(k_ex)) if len(k_ex) else float("nan"),
        "pin_records": pin_records,
    }


# =============================================================================
# Task 2: True MC Noise Floor (A5_noise_dups)
# =============================================================================
def analyze_noise_floor(run_objs_by_id: Dict[str, dict]) -> dict:
    dups = sorted(
        [r for r in run_objs_by_id.values() if r["split"] == "noise_dup"],
        key=lambda r: (r["n_pins"], r["run_id"]),
    )
    pair_rows = []
    pooled_rel_diffs_sq: List[float] = []
    pooled_rep_vars: List[float] = []
    pooled_dk_sq_pcm: List[float] = []
    pooled_k_rep_var_pcm: List[float] = []

    for dup in dups:
        orig = run_objs_by_id[dup["duplicate_of"]]
        assert orig["rc"] == dup["rc"], f"Pin order mismatch for {dup['run_id']}"

        a1, s1 = orig["a_tot"], orig["a_std"]
        a2, s2 = dup["a_tot"], dup["a_std"]
        a_bar = 0.5 * (a1 + a2)
        rel_diff = (a1 - a2) / a_bar

        real_rms_pct = float(np.sqrt(np.mean(rel_diff ** 2) / 2.0) * 100.0)
        rep_rms_pct = float(np.sqrt(0.5 * (np.mean((s1 / a1) ** 2) + np.mean((s2 / a2) ** 2))) * 100.0)
        infl = real_rms_pct / rep_rms_pct if rep_rms_pct > 0 else float("nan")

        dk_pcm = (orig["k_inf"] - dup["k_inf"]) * 1e5
        k_rep_single_pcm = math.sqrt(0.5 * (orig["k_inf_std"] ** 2 + dup["k_inf_std"] ** 2)) * 1e5
        k_diff_se_pcm = math.sqrt(orig["k_inf_std"] ** 2 + dup["k_inf_std"] ** 2) * 1e5
        k_z = abs(dk_pcm) / k_diff_se_pcm if k_diff_se_pcm > 0 else float("nan")

        pooled_rel_diffs_sq.extend((rel_diff ** 2).tolist())
        pooled_rep_vars.extend((0.5 * ((s1 / a1) ** 2 + (s2 / a2) ** 2)).tolist())
        pooled_dk_sq_pcm.append(dk_pcm ** 2)
        pooled_k_rep_var_pcm.append(k_rep_single_pcm ** 2)

        pair_rows.append({
            "n_pins": int(dup["n_pins"]),
            "dup_run_id": dup["run_id"],
            "orig_run_id": orig["run_id"],
            "real_pin_rms_pct": round(real_rms_pct, 4),
            "reported_pin_rms_pct": round(rep_rms_pct, 4),
            "inflation_ratio": round(infl, 4),
            "dk_inf_pcm": round(dk_pcm, 2),
            "abs_dk_inf_pcm": round(abs(dk_pcm), 2),
            "single_run_k_implied_pcm": round(abs(dk_pcm) / math.sqrt(2.0), 2),
            "reported_k_std_pcm": round(k_rep_single_pcm, 2),
            "k_z_score": round(k_z, 3),
        })

    pooled_real_pct = float(math.sqrt(np.mean(pooled_rel_diffs_sq) / 2.0) * 100.0)
    pooled_rep_pct = float(math.sqrt(np.mean(pooled_rep_vars)) * 100.0)
    pooled_infl = pooled_real_pct / pooled_rep_pct if pooled_rep_pct > 0 else float("nan")

    pooled_k_real_single_pcm = float(math.sqrt(np.mean(pooled_dk_sq_pcm) / 2.0))
    pooled_k_rep_single_pcm = float(math.sqrt(np.mean(pooled_k_rep_var_pcm)))
    pooled_k_infl = pooled_k_real_single_pcm / pooled_k_rep_single_pcm if pooled_k_rep_single_pcm > 0 else float("nan")

    return {
        "n_pairs": len(pair_rows),
        "total_paired_pins": len(pooled_rel_diffs_sq),
        "pooled_real_pin_rms_pct": round(pooled_real_pct, 4),
        "pooled_reported_pin_rms_pct": round(pooled_rep_pct, 4),
        "pooled_pin_inflation_ratio": round(pooled_infl, 4),
        "pooled_real_k_single_rms_pcm": round(pooled_k_real_single_pcm, 2),
        "pooled_reported_k_single_rms_pcm": round(pooled_k_rep_single_pcm, 2),
        "pooled_k_inflation_ratio": round(pooled_k_infl, 4),
        "median_abs_dk_inf_pcm": round(float(np.median([p["abs_dk_inf_pcm"] for p in pair_rows])), 2),
        "max_abs_dk_inf_pcm": round(float(np.max([p["abs_dk_inf_pcm"] for p in pair_rows])), 2),
        "pairs": pair_rows,
    }


# =============================================================================
# Task 3: Lambda Scaling Regression
# =============================================================================
def fit_lambda_scaling(rows: Sequence[dict]) -> dict:
    x = np.array([(1.0 - r["f_epi"]) ** 2 for r in rows], dtype=float)
    y = np.array([r["lambda_fit"] for r in rows], dtype=float)

    # 1. Through-origin: y = c * x
    c_fit = float(np.dot(x, y) / np.dot(x, x))
    y_hat0 = c_fit * x
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res0 = float(np.sum((y - y_hat0) ** 2))
    r2_origin = 1.0 - ss_res0 / ss_tot if ss_tot > 0 else float("nan")
    rmse_origin = float(np.sqrt(np.mean((y - y_hat0) ** 2)))
    mae_origin = float(np.mean(np.abs(y - y_hat0)))

    # 2. Blueprint fixed prefactor c = 0.93
    y_bp = 0.93 * x
    ss_res_bp = float(np.sum((y - y_bp) ** 2))
    r2_bp = 1.0 - ss_res_bp / ss_tot if ss_tot > 0 else float("nan")
    rmse_bp = float(np.sqrt(np.mean((y - y_bp) ** 2)))

    # 3. Free intercept: y = a + b * x
    A = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    a_free, b_free = float(coef[0]), float(coef[1])
    y_hat_f = a_free + b_free * x
    ss_res_f = float(np.sum((y - y_hat_f) ** 2))
    r2_free = 1.0 - ss_res_f / ss_tot if ss_tot > 0 else float("nan")
    rmse_free = float(np.sqrt(np.mean((y - y_hat_f) ** 2)))

    residuals = []
    for r, xi, yi, y0i, ybi in zip(rows, x, y, y_hat0, y_bp):
        residuals.append({
            "condition_id": r["condition_id"],
            "label": r["label"],
            "f_epi": round(r["f_epi"], 5),
            "one_minus_f_sq": round(float(xi), 5),
            "lambda_fit": round(float(yi), 5),
            "lambda_pred_origin": round(float(y0i), 5),
            "resid_origin": round(float(yi - y0i), 5),
            "lambda_pred_blueprint_093": round(float(ybi), 5),
            "resid_blueprint_093": round(float(yi - ybi), 5),
        })

    return {
        "n_regimes": len(rows),
        "origin_fit": {
            "prefactor_c": round(c_fit, 5),
            "r2": round(r2_origin, 5),
            "rmse": round(rmse_origin, 5),
            "mae": round(mae_origin, 5),
        },
        "blueprint_093": {
            "prefactor_c": 0.93,
            "r2": round(r2_bp, 5),
            "rmse": round(rmse_bp, 5),
        },
        "affine_fit": {
            "intercept": round(a_free, 5),
            "slope": round(b_free, 5),
            "r2": round(r2_free, 5),
            "rmse": round(rmse_free, 5),
        },
        "residuals": residuals,
    }


# =============================================================================
# Task 4: Residual Audit Helpers
# =============================================================================
def summarize_err_array(vals: np.ndarray) -> dict:
    if len(vals) == 0:
        return {"n": 0, "bias_pct": None, "median_pct": None, "rms_pct": None, "mae_pct": None, "std_pct": None}
    return {
        "n": int(len(vals)),
        "bias_pct": round(float(np.mean(vals)), 4),
        "median_pct": round(float(np.median(vals)), 4),
        "rms_pct": round(float(np.sqrt(np.mean(vals ** 2))), 4),
        "mae_pct": round(float(np.mean(np.abs(vals))), 4),
        "std_pct": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
    }


def audit_residuals_block(records: Sequence[dict], block_name: str) -> dict:
    errs = np.array([r["rel_err_pct"] for r in records], dtype=float)
    f_epi = np.array([r["f_epi_pin"] for r in records], dtype=float)
    touch = np.array([r["n_touch_abs"] for r in records], dtype=int)
    moore = np.array([r["n_moore_abs"] for r in records], dtype=int)
    r2_abs = np.array([r["n_r2_abs"] for r in records], dtype=int)
    sdep = np.array([r["shadow_dep"] for r in records], dtype=float)

    # 1. Guide-tube adjacency classes (mutually exclusive)
    by_gt = {}
    for cls in ("ortho", "diag_only", "non_gt"):
        sub = np.array([r["rel_err_pct"] for r in records if r["gt_class"] == cls], dtype=float)
        by_gt[cls] = summarize_err_array(sub)

    by_n_ortho = {}
    for k in sorted(set(r["n_ortho_gt"] for r in records)):
        sub = np.array([r["rel_err_pct"] for r in records if r["n_ortho_gt"] == k], dtype=float)
        by_n_ortho[str(k)] = summarize_err_array(sub)

    # 2. Local cluster density (touching absorber neighbors & Moore neighbors)
    by_touch = {}
    for k_lbl, mask in [
        ("0", touch == 0),
        ("1", touch == 1),
        ("2", touch == 2),
        ("3+", touch >= 3),
    ]:
        by_touch[k_lbl] = summarize_err_array(errs[mask])

    by_moore = {}
    for k_lbl, mask in [
        ("0", moore == 0),
        ("1", moore == 1),
        ("2", moore == 2),
        ("3", moore == 3),
        ("4+", moore >= 4),
    ]:
        by_moore[k_lbl] = summarize_err_array(errs[mask])

    # 3. Within-regime centered f_epi_pin (removes regime baseline offset in Block B)
    reg_means = defaultdict(list)
    for r in records:
        reg_means[r["condition_id"]].append(r["f_epi_pin"])
    reg_mean_map = {k: float(np.mean(v)) for k, v in reg_means.items()}
    df_epi = np.array([r["f_epi_pin"] - reg_mean_map[r["condition_id"]] for r in records], dtype=float)

    # Quartiles of f_epi (or delta f_epi for multi-regime blocks)
    use_df = len(reg_mean_map) > 1
    metric_f = df_epi if use_df else f_epi
    q_edges = np.quantile(metric_f, [0.0, 0.25, 0.50, 0.75, 1.0])
    f_quartiles = []
    for qi in range(4):
        lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
        if qi < 3:
            mask = (metric_f >= lo) & (metric_f < hi)
        else:
            mask = (metric_f >= lo) & (metric_f <= hi)
        st = summarize_err_array(errs[mask])
        st["bin_lo"] = round(lo, 5)
        st["bin_hi"] = round(hi, 5)
        st["mean_f_metric"] = round(float(np.mean(metric_f[mask])), 5) if np.any(mask) else None
        f_quartiles.append(st)

    def corr_pair(x: np.ndarray, y: np.ndarray) -> dict:
        if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
            return {"pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        return {
            "pearson_r": round(float(pr), 4),
            "pearson_p": float(f"{pp:.3e}"),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": float(f"{sp:.3e}"),
        }

    return {
        "block_name": block_name,
        "overall": summarize_err_array(errs),
        "by_gt_class": by_gt,
        "by_n_ortho_gt": by_n_ortho,
        "by_n_touch_abs": by_touch,
        "by_n_moore_abs": by_moore,
        "f_epi_quartiles_uses_within_regime_delta": use_df,
        "by_f_epi_quartile": f_quartiles,
        "correlations_with_signed_err": {
            "f_epi_pin": corr_pair(f_epi, errs),
            "delta_f_epi_pin": corr_pair(df_epi, errs),
            "n_touch_abs": corr_pair(touch.astype(float), errs),
            "n_moore_abs": corr_pair(moore.astype(float), errs),
            "n_r2_abs": corr_pair(r2_abs.astype(float), errs),
            "shadow_dep": corr_pair(sdep, errs),
        },
        "correlations_with_abs_err": {
            "f_epi_pin": corr_pair(f_epi, np.abs(errs)),
            "delta_f_epi_pin": corr_pair(df_epi, np.abs(errs)),
            "n_touch_abs": corr_pair(touch.astype(float), np.abs(errs)),
            "n_moore_abs": corr_pair(moore.astype(float), np.abs(errs)),
            "shadow_dep": corr_pair(sdep, np.abs(errs)),
        },
    }


# =============================================================================
# Task 5: Publication Figures (SVG + 300 DPI PNG)
# =============================================================================
def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "mathtext.fontset": "stixsans",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save_fig(fig: plt.Figure, out_dir: str, stem: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    svg_path = os.path.join(out_dir, f"{stem}.svg")
    png_path = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"svg": svg_path, "png": png_path}


def plot_fig1_lambda_scaling(
    regime_rows: Sequence[dict],
    scaling_all12: dict,
    scaling_gd10: dict,
    out_dir: str,
) -> Dict[str, str]:
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.30}
    )

    cat_style = {
        "Nominal":       ("#1E3A5F", "D", 72),
        "Gd wt%":        ("#1F7A78", "o", 60),
        "Soluble B":     ("#3A8DA8", "s", 58),
        "H2O density":   ("#C98A2E", "^", 66),
        "Enrichment":    ("#6D4C7D", "P", 74),
        "Alt. absorber": ("#C85A32", "*", 130),
    }

    x_all = np.array([(1.0 - r["f_epi"]) ** 2 for r in regime_rows], dtype=float)
    x_min = 0.48
    x_max = 0.94
    x_line = np.linspace(x_min, x_max, 200)

    c_all = scaling_all12["origin_fit"]["prefactor_c"]
    c_gd = scaling_gd10["origin_fit"]["prefactor_c"]
    a_gd = scaling_gd10["affine_fit"]["intercept"]
    b_gd = scaling_gd10["affine_fit"]["slope"]

    ax1.plot(
        x_line, c_all * x_line, color="#1E3A5F", lw=1.7, ls="-",
        label=f"All 12 (origin): $\\lambda = {c_all:.3f}(1-f)^2$ ($R^2={scaling_all12['origin_fit']['r2']:.3f}$)"
    )
    ax1.plot(
        x_line, a_gd + b_gd * x_line, color="#1F7A78", lw=1.5, ls="--",
        label=f"10 Gd (affine): ${a_gd:.2f}+{b_gd:.2f}(1-f)^2$ ($R^2={scaling_gd10['affine_fit']['r2']:.3f}$)"
    )
    ax1.plot(
        x_line, 0.93 * x_line, color="#7A8694", lw=1.2, ls=":",
        label="Blueprint 294 K: $\\lambda = 0.930(1-f)^2$"
    )

    plotted_cats = set()
    short_names = {
        "nominal_hfp": "Nom (8% Gd)",
        "gd2pct": "2% Gd",
        "gd4pct": "4% Gd",
        "gd12pct": "12% Gd",
        "boron600": "600 ppm B",
        "boron1200": "1200 ppm B",
        "rho045": "0.45 g/cm³",
        "rho065": "0.65 g/cm³",
        "rho076": "0.76 g/cm³",
        "enr3pct": "3% U",
        "erbia6pct": "Er₂O₃ (6%)",
        "b4c2pct": "B₄C (2%)",
    }
    for r in regime_rows:
        cat = r["category"]
        col, mk, sz = cat_style[cat]
        xi = (1.0 - r["f_epi"]) ** 2
        yi = r["lambda_fit"]
        lbl = cat if cat not in plotted_cats else None
        plotted_cats.add(cat)
        ax1.scatter(xi, yi, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7, zorder=5, label=lbl)

    # Carefully tuned leader-line label positions in data coordinates (zero overlap)
    label_xy = {
        "erbia6pct":   (0.492, 0.688),
        "b4c2pct":     (0.625, 0.435),
        "rho045":      (0.618, 0.578),
        "gd12pct":     (0.680, 0.612),
        "boron1200":   (0.612, 0.742),
        "boron600":    (0.760, 0.665),
        "rho065":      (0.752, 0.625),
        "nominal_hfp": (0.768, 0.700),
        "rho076":      (0.818, 0.720),
        "enr3pct":     (0.735, 0.822),
        "gd4pct":      (0.848, 0.758),
        "gd2pct":      (0.875, 0.872),
    }
    for r in regime_rows:
        xi = (1.0 - r["f_epi"]) ** 2
        yi = r["lambda_fit"]
        tx, ty = label_xy[r["condition_id"]]
        ha = "left" if (tx >= xi or r["condition_id"] == "erbia6pct") else "right"
        ax1.annotate(
            short_names[r["condition_id"]],
            xy=(xi, yi),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=7.6,
            color="#222C36",
            arrowprops={"arrowstyle": "-", "color": "#9BA6B2", "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )

    ax1.set_xlabel(r"$(1 - f_{\mathrm{epi}})^2$  (thermal-only coupling factor)")
    ax1.set_ylabel(r"Fitted shadowing strength $\lambda$")
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(0.40, 0.96)
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(
        loc="upper left", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2",
        ncol=1, fontsize=7.1, handlelength=2.1, borderpad=0.45, labelspacing=0.30
    )
    ax1.text(-0.12, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

    # Panel b: Residuals lambda_fit - c_all * (1 - f_epi)^2 across all 12 regimes
    res_map = {rr["condition_id"]: rr["resid_origin"] for rr in scaling_all12["residuals"]}
    y_pos = np.arange(len(regime_rows))
    res_vals = [res_map[r["condition_id"]] for r in regime_rows]
    bar_cols = [cat_style[r["category"]][0] for r in regime_rows]
    y_labels = [short_names[r["condition_id"]] for r in regime_rows]

    ax2.axvline(0.0, color="#4D5D6C", lw=0.9, ls="--", zorder=2)
    ax2.barh(y_pos, res_vals, color=bar_cols, alpha=0.88, height=0.66, edgecolor="white", linewidth=0.5, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel(rf"Residual $\lambda_{{\mathrm{{fit}}}} - {c_all:.3f}(1 - f_{{\mathrm{{epi}}}})^2$")
    ax2.grid(True, axis="x", alpha=0.22, lw=0.6)

    lim = max(0.08, float(np.max(np.abs(res_vals))) * 1.36)
    ax2.set_xlim(-lim, lim)
    for idx, val in enumerate(res_vals):
        v_disp = 0.0 if abs(val) < 5e-4 else val
        lbl_str = "0.000" if v_disp == 0.0 else f"{v_disp:+.3f}"
        ha = "left" if val >= 0 else "right"
        pad = 0.005 if val >= 0 else -0.005
        ax2.text(val + pad, idx, lbl_str, va="center", ha=ha, fontsize=7.5, color="#2B3640")
    ax2.text(-0.22, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

    return save_fig(fig, out_dir, "fig1_lambda_scaling")


def plot_fig2_blockA_vs_N(
    blockA_by_N: Sequence[dict],
    testA_by_group: Dict[str, dict],
    noise_summary: dict,
    out_dir: str,
) -> Dict[str, str]:
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.28}
    )

    Ns = np.array([row["n_pins"] for row in blockA_by_N], dtype=float)
    rms_fit = np.array([row["rms_fit_pct"] for row in blockA_by_N], dtype=float)
    rms_l1 = np.array([row["rms_lam1_pct"] for row in blockA_by_N], dtype=float)
    rms_ind = np.array([row["rms_indep_pct"] for row in blockA_by_N], dtype=float)

    noise_pooled = noise_summary["pooled_real_pin_rms_pct"]
    noise_pairs = noise_summary["pairs"]
    n_noise = np.array([p["n_pins"] for p in noise_pairs], dtype=float)
    v_noise = np.array([p["real_pin_rms_pct"] for p in noise_pairs], dtype=float)

    ax1.axhspan(0.0, noise_pooled, color="#5A6572", alpha=0.13, zorder=1,
                label=f"Pooled MC noise floor ({noise_pooled:.2f}%)")
    ax1.axhline(noise_pooled, color="#5A6572", lw=1.0, ls="--", zorder=2)
    ax1.plot(n_noise, v_noise, color="#5A6572", lw=0.9, ls=":", marker="x", ms=4.5, alpha=0.85,
             label="A5 duplicate-seed noise by $N$")

    ax1.axvline(12.5, color="#8A96A3", lw=1.0, ls="-.", zorder=2)
    ax1.text(6.5, 0.98, "Train/CV ($N \\leq 12$)", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=8.3, color="#4D5D6C")
    ax1.text(19.0, 0.98, "Zero-refit Test A ($N \\geq 16$)", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=8.3, color="#1E3A5F", fontweight="bold")

    ax1.plot(Ns, rms_ind, color="#C85A32", lw=1.6, ls=":", marker="^", ms=5.5, mfc="white", mew=1.2,
             label=r"Independent pins ($\lambda = 0$)")
    ax1.plot(Ns, rms_l1, color="#C98A2E", lw=1.7, ls="--", marker="s", ms=5.3, mfc="white", mew=1.2,
             label=r"Unfitted thermal coupling ($\lambda = 1$)")
    ax1.plot(Ns, rms_fit, color="#1E3A5F", lw=2.1, ls="-", marker="o", ms=6.0, mec="white", mew=0.8,
             label=r"Two-parameter physics $(s_0, \lambda)$")

    ax1.set_xlabel("Number of $\\mathrm{Gd}_2\\mathrm{O}_3$ pins $N$")
    ax1.set_ylabel("Per-pin absorption RMS error (%)")
    ax1.set_xticks([1, 2, 4, 6, 8, 12, 16, 20, 24])
    ax1.set_ylim(0.0, 58.0)
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), frameon=True,
               facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.5)
    ax1.text(-0.12, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

    # Zoomed inset on the right open space showing fitted physics curve vs MC noise floor
    ax_in = ax1.inset_axes([0.56, 0.26, 0.42, 0.33])
    ax_in.axhspan(0.0, noise_pooled, color="#5A6572", alpha=0.14)
    ax_in.axhline(noise_pooled, color="#5A6572", lw=0.9, ls="--")
    ax_in.axvline(12.5, color="#8A96A3", lw=0.8, ls="-.")
    ax_in.plot(n_noise, v_noise, color="#5A6572", lw=0.9, ls=":", marker="x", ms=3.8, alpha=0.9)
    ax_in.plot(Ns, rms_fit, color="#1E3A5F", lw=1.7, marker="o", ms=4.2, mec="white", mew=0.6)
    ax_in.set_xlim(0, 25.5)
    ax_in.set_ylim(0.0, 3.2)
    ax_in.set_xticks([1, 8, 16, 24])
    ax_in.set_yticks([0, 1, 2, 3])
    ax_in.tick_params(labelsize=7.0)
    ax_in.set_title("Zoom: physics vs MC noise", fontsize=7.4, pad=2.5, color="#1E3A5F")
    ax_in.grid(True, alpha=0.20, lw=0.5)
    ax_in.set_facecolor("#FAFBFD")

    # Panel b: Test A breakdown by layout family (symmetric, random, clustered)
    groups = ["symmetric", "random", "clustered"]
    g_labels = ["Symmetric\n(12 runs)", "Random\n(12 runs)", "Clustered\n(12 runs)"]
    x = np.arange(len(groups))
    w = 0.25

    v_fit = [testA_by_group[g]["rms_fit_pct"] for g in groups]
    v_l1 = [testA_by_group[g]["rms_lam1_pct"] for g in groups]
    v_ind = [testA_by_group[g]["rms_indep_pct"] for g in groups]

    b1 = ax2.bar(x - w, v_fit, width=w, color="#1E3A5F", edgecolor="white", label=r"Fitted $(s_0,\lambda)$")
    b2 = ax2.bar(x, v_l1, width=w, color="#C98A2E", edgecolor="white", label=r"$\lambda = 1$")
    b3 = ax2.bar(x + w, v_ind, width=w, color="#C85A32", edgecolor="white", label=r"Independent ($\lambda=0$)")

    ax2.axhline(noise_pooled, color="#5A6572", lw=1.0, ls="--", zorder=4, label=f"MC noise ({noise_pooled:.2f}%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.5, color="#2B3640")

    ax2.set_xticks(x)
    ax2.set_xticklabels(g_labels)
    ax2.set_ylabel("Test A per-pin RMS error (%)")
    ax2.set_ylim(0.0, max(v_ind) * 1.16)
    ax2.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.6)
    ax2.text(-0.15, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

    return save_fig(fig, out_dir, "fig2_blockA_physics_vs_N")


def plot_fig3_gt_and_spectral_residuals(
    blockA_records: Sequence[dict],
    blockB_records: Sequence[dict],
    out_dir: str,
) -> Dict[str, str]:
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28}
    )

    cls_order = ["ortho", "diag_only", "non_gt"]
    cls_labels = ["Orthogonal GT\n($d = 1$ pitch)", "Diagonal-only GT\n($d = \\sqrt{2}$ pitch)", "Non-adjacent\n($d \\geq 2$ pitches)"]
    cls_cols = ["#C85A32", "#C98A2E", "#1F7A78"]

    positions_A = np.array([0.0, 1.0, 2.0]) - 0.17
    positions_B = np.array([0.0, 1.0, 2.0]) + 0.17

    data_A = [np.array([r["rel_err_pct"] for r in blockA_records if r["gt_class"] == c]) for c in cls_order]
    data_B = [np.array([r["rel_err_pct"] for r in blockB_records if r["gt_class"] == c]) for c in cls_order]

    ax1.axhline(0.0, color="#4D5D6C", lw=0.9, ls="--", zorder=1)

    bpA = ax1.boxplot(
        data_A, positions=positions_A, widths=0.27, patch_artist=True, showfliers=False,
        medianprops={"color": "white", "lw": 1.3},
        whiskerprops={"color": "#1E3A5F", "lw": 0.9},
        capprops={"color": "#1E3A5F", "lw": 0.9},
    )
    for patch in bpA["boxes"]:
        patch.set_facecolor("#1E3A5F")
        patch.set_alpha(0.80)
        patch.set_edgecolor("#1E3A5F")

    bpB = ax1.boxplot(
        data_B, positions=positions_B, widths=0.27, patch_artist=True, showfliers=False,
        medianprops={"color": "white", "lw": 1.3},
        whiskerprops={"color": "#1F7A78", "lw": 0.9},
        capprops={"color": "#1F7A78", "lw": 0.9},
    )
    for patch in bpB["boxes"]:
        patch.set_facecolor("#1F7A78")
        patch.set_alpha(0.74)
        patch.set_edgecolor("#1F7A78")

    # Place clean callouts right above/below whiskers and legend cleanly above axes
    y_bot, y_top = -7.6, 8.6
    for idx, (arrA, arrB) in enumerate(zip(data_A, data_B)):
        mA, rA = float(np.mean(arrA)), float(np.sqrt(np.mean(arrA ** 2)))
        mB, rB = float(np.mean(arrB)), float(np.sqrt(np.mean(arrB ** 2)))
        ax1.scatter(positions_A[idx], mA, color="#C85A32", marker="D", s=28, zorder=5, edgecolor="white", lw=0.6)
        ax1.scatter(positions_B[idx], mB, color="#C85A32", marker="D", s=28, zorder=5, edgecolor="white", lw=0.6)
        ax1.text(positions_A[idx], y_top - 0.35, f"A: {mA:+.2f}%\n({rA:.2f}%)",
                 ha="center", va="top", fontsize=7.2, color="#1E3A5F")
        ax1.text(positions_B[idx], y_bot + 0.35, f"B: {mB:+.2f}%\n({rB:.2f}%)",
                 ha="center", va="bottom", fontsize=7.2, color="#1F7A78")

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Patch(facecolor="#1E3A5F", alpha=0.80, label=f"Block A (Nominal, $n={len(blockA_records):,}$)"),
        Patch(facecolor="#1F7A78", alpha=0.74, label=f"Block B (11 regimes, $n={len(blockB_records):,}$)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#C85A32", markeredgecolor="white",
               ms=5.5, label="Mean bias (RMS in parens)"),
    ]
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(cls_labels)
    ax1.set_ylabel(r"Signed physics residual $(a_{\mathrm{pred}} - a_{\mathrm{MC}}) / a_{\mathrm{MC}}$ (%)")
    ax1.set_ylim(y_bot, y_top)
    ax1.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax1.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, 1.02),
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", ncol=2, fontsize=7.3,
        columnspacing=1.0, handletextpad=0.5
    )
    ax1.text(-0.14, 1.13, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

    # Panel b: Block A residuals vs pin-level epithermal fraction f_epi,pin + binned +/-1 SD envelope
    fA = np.array([r["f_epi_pin"] * 100.0 for r in blockA_records], dtype=float)
    eA = np.array([r["rel_err_pct"] for r in blockA_records], dtype=float)
    gA = [r["gt_class"] for r in blockA_records]

    ax2.axhline(0.0, color="#4D5D6C", lw=0.9, ls="--", zorder=1)
    for cls, col, lbl in zip(cls_order, cls_cols, ["Ortho GT", "Diag-only GT", "Non-adjacent"]):
        m = np.array([g == cls for g in gA], dtype=bool)
        ax2.scatter(fA[m], eA[m], c=col, s=11, alpha=0.35, edgecolors="none", label=lbl, zorder=2)

    edges = np.quantile(fA, np.linspace(0.0, 1.0, 9))
    bx, by, bsd = [], [], []
    for i in range(len(edges) - 1):
        mask = (fA >= edges[i]) & (fA <= edges[i + 1] if i == len(edges) - 2 else fA < edges[i + 1])
        if np.sum(mask) >= 5:
            bx.append(float(np.mean(fA[mask])))
            by.append(float(np.mean(eA[mask])))
            bsd.append(float(np.std(eA[mask], ddof=1)))
    bx_a, by_a, bsd_a = np.array(bx), np.array(by), np.array(bsd)
    ax2.fill_between(bx_a, by_a - bsd_a, by_a + bsd_a, color="#1E3A5F", alpha=0.14, zorder=3, label="Binned $\\pm 1$ SD")
    ax2.plot(bx_a, by_a, color="#1E3A5F", lw=1.9, marker="o", ms=4.8, mec="white", mew=0.6, zorder=5, label="Binned mean")

    r_signed, _ = pearsonr(fA, eA)
    r_abs, _ = pearsonr(fA, np.abs(eA))
    ax2.text(
        0.04, 0.96,
        f"Block A ($n={len(fA):,}$)\n$r(e, f_{{\\mathrm{{epi}}}}) = {r_signed:+.3f}$\n$r(|e|, f_{{\\mathrm{{epi}}}}) = {r_abs:+.3f}$",
        transform=ax2.transAxes, va="top", ha="left", fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FAFBFD", "edgecolor": "#D5DCE2", "lw": 0.7},
    )
    ax2.set_xlabel(r"Pin-level epithermal absorption share $f_{\mathrm{epi,pin}}$ (%)")
    ax2.set_ylabel(r"Signed physics residual (%)")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.2, ncol=2)
    ax2.text(-0.15, 1.13, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

    return save_fig(fig, out_dir, "fig3_gt_and_spectral_residuals")


# =============================================================================
# Main Stage 3A Pipeline
# =============================================================================
def run_stage3a(
    compiled_path: str,
    summary_out: str,
    fig_dir: str,
    max_mode: int = 60,
) -> dict:
    with open(compiled_path, "r", encoding="utf-8") as f:
        compiled = json.load(f)

    clean_runs = compiled["clean_runs"]
    runs_raw = compiled["runs"]

    # 1. Precompute exact 264x264 shadowing kernels for all 7 clean runs
    kernels_by_clean: Dict[str, np.ndarray] = {}
    kernel_meta_by_clean: Dict[str, dict] = {}
    k0_mc_by_clean: Dict[str, float] = {}
    w_by_clean: Dict[str, float] = {}

    for cid, cr in sorted(clean_runs.items()):
        c2g = cr["two_group_constants"]
        geom = cr.get("geometry", {})
        H_full, meta = build_full_264_kernel(
            c2g,
            assy_pitch_cm=float(geom.get("assembly_pitch_cm", ASSY_PITCH_CM)),
            r_pin_cm=float(geom.get("r_fuel_cm", R_FUEL_CM)),
            max_mode=max_mode,
            subtract_self=True,
        )
        kernels_by_clean[cid] = H_full
        kernel_meta_by_clean[cid] = meta
        k0_mc_by_clean[cid] = float(cr["k_inf"])
        w_by_clean[cid] = float(meta["w_2g"])

    run_objs = [prepare_run_arrays(r, kernels_by_clean) for r in runs_raw]
    run_objs_by_id = {r["run_id"]: r for r in run_objs}

    # 2. True MC Noise Floor (A5_noise_dups)
    noise_summary = analyze_noise_floor(run_objs_by_id)

    # 3. Full Physics Model & lambda Scaling Across All 12 Regimes
    # Nominal HFP fit strictly on train_cv (N <= 12, 200 runs); also compute full Block A check
    nom_train = [r for r in run_objs if r["split"] == "train_cv"]
    nom_testA = [r for r in run_objs if r["split"] == "test_extrap_A"]
    nom_all_nodup = nom_train + nom_testA

    s0_nom_tr, lam_nom_tr, _ = fit_regime_parameters(nom_train, fix_lambda=None)
    s0_nom_tr_l1, _, _ = fit_regime_parameters(nom_train, fix_lambda=1.0)
    s0_nom_tr_ind, _, _ = fit_regime_parameters(nom_train, fix_lambda=0.0)

    s0_nom_all, lam_nom_all, rms_nom_all = fit_regime_parameters(nom_all_nodup, fix_lambda=None)

    regime_rows = []
    blockB_pin_records: List[dict] = []
    blockB_gd_records: List[dict] = []
    blockB_alt_records: List[dict] = []

    for cid, label, cat in REGIME_ORDER:
        if cid == "nominal_hfp":
            fit_runs = nom_train
            eval_runs = nom_train
            s0_f, lam_f = s0_nom_tr, lam_nom_tr
            s0_l1, s0_ind = s0_nom_tr_l1, s0_nom_tr_ind
        else:
            fit_runs = [r for r in run_objs if r["condition_id"] == cid]
            eval_runs = fit_runs
            s0_f, lam_f, _ = fit_regime_parameters(fit_runs, fix_lambda=None)
            s0_l1, _, _ = fit_regime_parameters(fit_runs, fix_lambda=1.0)
            s0_ind, _, _ = fit_regime_parameters(fit_runs, fix_lambda=0.0)

        ev_fit = evaluate_model_on_runs(eval_runs, s0_f, lam_f, k0_mc_by_clean, w_by_clean)
        ev_l1 = evaluate_model_on_runs(eval_runs, s0_l1, 1.0, k0_mc_by_clean, w_by_clean)
        ev_ind = evaluate_model_on_runs(eval_runs, s0_ind, 0.0, k0_mc_by_clean, w_by_clean)

        if cid != "nominal_hfp":
            blockB_pin_records.extend(ev_fit["pin_records"])
            if cid in ("erbia6pct", "b4c2pct"):
                blockB_alt_records.extend(ev_fit["pin_records"])
            else:
                blockB_gd_records.extend(ev_fit["pin_records"])

        sum_epi = sum(float(np.sum(r["a_epi"])) for r in eval_runs)
        sum_tot = sum(float(np.sum(r["a_tot"])) for r in eval_runs)
        f_epi_wt = sum_epi / sum_tot
        f_epi_run_mean = float(np.mean([r["f_epi"] for r in eval_runs]))

        cref = eval_runs[0]["clean_ref"]
        impr_vs_l1 = ev_l1["pin_rms_pct"] / ev_fit["pin_rms_pct"] if ev_fit["pin_rms_pct"] > 0 else float("nan")
        regime_rows.append({
            "condition_id": cid,
            "label": label,
            "category": cat,
            "clean_ref": cref,
            "n_runs": ev_fit["n_runs"],
            "n_pins_total": ev_fit["n_pins_total"],
            "k0_mc": round(k0_mc_by_clean[cref], 5),
            "k0_2g": round(kernel_meta_by_clean[cref]["k0_2g"], 5),
            "k0_2g_diff_pcm": round((kernel_meta_by_clean[cref]["k0_2g"] - k0_mc_by_clean[cref]) * 1e5, 2),
            "w_2g": round(w_by_clean[cref], 5),
            "H_00": round(kernel_meta_by_clean[cref]["H_00"], 5),
            "f_epi": round(f_epi_wt, 5),
            "f_epi_run_mean": round(f_epi_run_mean, 5),
            "one_minus_f_sq": round((1.0 - f_epi_wt) ** 2, 5),
            "s0_fit": round(s0_f, 6),
            "lambda_fit": round(lam_f, 5),
            "lambda_blueprint_093": round(0.93 * ((1.0 - f_epi_wt) ** 2), 5),
            "rms_fit_pct": round(ev_fit["pin_rms_pct"], 4),
            "rms_lam1_pct": round(ev_l1["pin_rms_pct"], 4),
            "rms_indep_pct": round(ev_ind["pin_rms_pct"], 4),
            "improvement_vs_lam1": round(impr_vs_l1, 3),
            "k_rms_pcm": round(ev_fit["k_rms_pcm"], 1),
            "k_bias_pcm": round(ev_fit["k_bias_pcm"], 1),
            "k_max_abs_pcm": round(ev_fit["k_max_abs_pcm"], 1),
            "k_w_only_rms_pcm": round(ev_fit["k_w_only_rms_pcm"], 1),
            "k_w_only_bias_pcm": round(ev_fit["k_w_only_bias_pcm"], 1),
        })

    # Scaling fits: all 12 regimes, 10 Gd regimes, 11 fissile regimes (excl B4C)
    scaling_all12 = fit_lambda_scaling(regime_rows)
    scaling_gd10 = fit_lambda_scaling([r for r in regime_rows if r["condition_id"] not in ("erbia6pct", "b4c2pct")])
    scaling_fiss11 = fit_lambda_scaling([r for r in regime_rows if r["condition_id"] != "b4c2pct"])

    # 4. Block A Pure-Physics Extrapolation (fitted strictly on train_cv N <= 12)
    ev_train_fit = evaluate_model_on_runs(nom_train, s0_nom_tr, lam_nom_tr, k0_mc_by_clean, w_by_clean)
    ev_train_l1 = evaluate_model_on_runs(nom_train, s0_nom_tr_l1, 1.0, k0_mc_by_clean, w_by_clean)
    ev_train_ind = evaluate_model_on_runs(nom_train, s0_nom_tr_ind, 0.0, k0_mc_by_clean, w_by_clean)

    ev_testA_fit = evaluate_model_on_runs(nom_testA, s0_nom_tr, lam_nom_tr, k0_mc_by_clean, w_by_clean)
    ev_testA_l1 = evaluate_model_on_runs(nom_testA, s0_nom_tr_l1, 1.0, k0_mc_by_clean, w_by_clean)
    ev_testA_ind = evaluate_model_on_runs(nom_testA, s0_nom_tr_ind, 0.0, k0_mc_by_clean, w_by_clean)

    def summarize_subset(runs_sub: Sequence[dict]) -> dict:
        ef = evaluate_model_on_runs(runs_sub, s0_nom_tr, lam_nom_tr, k0_mc_by_clean, w_by_clean)
        e1 = evaluate_model_on_runs(runs_sub, s0_nom_tr_l1, 1.0, k0_mc_by_clean, w_by_clean)
        ei = evaluate_model_on_runs(runs_sub, s0_nom_tr_ind, 0.0, k0_mc_by_clean, w_by_clean)
        return {
            "n_runs": ef["n_runs"],
            "n_pins_total": ef["n_pins_total"],
            "rms_fit_pct": round(ef["pin_rms_pct"], 4),
            "bias_fit_pct": round(ef["pin_bias_pct"], 4),
            "rms_lam1_pct": round(e1["pin_rms_pct"], 4),
            "rms_indep_pct": round(ei["pin_rms_pct"], 4),
            "improvement_vs_lam1": round(e1["pin_rms_pct"] / ef["pin_rms_pct"], 3),
            "k_rms_pcm": round(ef["k_rms_pcm"], 1),
            "k_bias_pcm": round(ef["k_bias_pcm"], 1),
            "k_w_only_rms_pcm": round(ef["k_w_only_rms_pcm"], 1),
        }

    blockA_by_N = []
    for n_val in [1, 2, 4, 6, 8, 12, 16, 20, 24]:
        sub = [r for r in nom_all_nodup if r["n_pins"] == n_val]
        row = summarize_subset(sub)
        row["n_pins"] = n_val
        row["split"] = "train_cv" if n_val <= 12 else "test_extrap_A"
        blockA_by_N.append(row)

    def family_group(fam: str) -> str:
        if fam.startswith("symmetric"):
            return "symmetric"
        if fam.startswith("clustered"):
            return "clustered"
        if fam.startswith("random"):
            return "random"
        return fam

    testA_by_group = {}
    for grp in ("symmetric", "random", "clustered"):
        sub = [r for r in nom_testA if family_group(r["layout_family"]) == grp]
        testA_by_group[grp] = summarize_subset(sub)

    testA_by_N_and_group = {}
    for n_val in (16, 20, 24):
        for grp in ("symmetric", "random", "clustered"):
            sub = [r for r in nom_testA if r["n_pins"] == n_val and family_group(r["layout_family"]) == grp]
            testA_by_N_and_group[f"N{n_val}_{grp}"] = summarize_subset(sub)

    # 5. Guide-Tube Heterogeneity & Spectral Hardening Residual Audit
    blockA_all_records = ev_train_fit["pin_records"] + ev_testA_fit["pin_records"]
    residual_audit = {
        "blockA_train_cv": audit_residuals_block(ev_train_fit["pin_records"], "blockA_train_cv"),
        "blockA_test_extrap_A": audit_residuals_block(ev_testA_fit["pin_records"], "blockA_test_extrap_A"),
        "blockA_combined": audit_residuals_block(blockA_all_records, "blockA_combined"),
        "blockB_all11": audit_residuals_block(blockB_pin_records, "blockB_all11"),
        "blockB_gd9": audit_residuals_block(blockB_gd_records, "blockB_gd9"),
        "blockB_alt2": audit_residuals_block(blockB_alt_records, "blockB_alt2"),
    }

    # 6. Generate 3 Publication Figures (SVG + 300 DPI PNG)
    fig_paths = {
        "fig1_lambda_scaling": plot_fig1_lambda_scaling(regime_rows, scaling_all12, scaling_gd10, fig_dir),
        "fig2_blockA_physics_vs_N": plot_fig2_blockA_vs_N(blockA_by_N, testA_by_group, noise_summary, fig_dir),
        "fig3_gt_and_spectral_residuals": plot_fig3_gt_and_spectral_residuals(blockA_all_records, blockB_pin_records, fig_dir),
    }

    # 7. Clean runs two-group table
    clean_table = []
    for cid, cr in sorted(clean_runs.items()):
        c2g = cr["two_group_constants"]
        m = kernel_meta_by_clean[cid]
        clean_table.append({
            "run_id": cid,
            "condition_id": cr["condition"]["condition_id"],
            "k_inf_mc": round(float(cr["k_inf"]), 5),
            "k_inf_std_pcm": round(float(cr["k_inf_std"]) * 1e5, 1),
            "k_inf_2g": round(m["k0_2g"], 5),
            "k_diff_pcm": round((m["k0_2g"] - float(cr["k_inf"])) * 1e5, 1),
            "w_2g": round(m["w_2g"], 4),
            "H_00": round(m["H_00"], 4),
            "D_1": round(float(c2g["D_1"]), 4),
            "D_2": round(float(c2g["D_2"]), 4),
            "L1_cm": round(m["L1_cm"], 3),
            "L2_cm": round(m["L2_cm"], 3),
        })

    summary = {
        "schema_version": "stage3a_summary_v1",
        "audit_summary": compiled["audit_summary"],
        "clean_runs_2g": clean_table,
        "mc_noise_floor": noise_summary,
        "nominal_fit_comparison": {
            "train_cv_200runs": {
                "s0": round(s0_nom_tr, 6),
                "lambda": round(lam_nom_tr, 5),
                "train_rms_pct": round(ev_train_fit["pin_rms_pct"], 4),
                "testA_rms_pct": round(ev_testA_fit["pin_rms_pct"], 4),
            },
            "all_blockA_236runs_ref_only": {
                "s0": round(s0_nom_all, 6),
                "lambda": round(lam_nom_all, 5),
                "all_rms_pct": round(rms_nom_all, 4),
            },
        },
        "regimes_12": regime_rows,
        "lambda_scaling": {
            "all_12_regimes": scaling_all12,
            "gd_10_regimes": scaling_gd10,
            "fissile_11_regimes": scaling_fiss11,
        },
        "blockA_extrapolation": {
            "fit_params_train_cv": {
                "s0": round(s0_nom_tr, 6),
                "lambda": round(lam_nom_tr, 5),
                "s0_lam1": round(s0_nom_tr_l1, 6),
                "s0_indep": round(s0_nom_tr_ind, 6),
            },
            "train_cv_overall": summarize_subset(nom_train),
            "test_extrap_A_overall": summarize_subset(nom_testA),
            "by_N": blockA_by_N,
            "testA_by_group": testA_by_group,
            "testA_by_N_and_group": testA_by_N_and_group,
        },
        "residual_audit": residual_audit,
        "figure_paths": fig_paths,
    }

    os.makedirs(os.path.dirname(os.path.abspath(summary_out)), exist_ok=True)
    tmp = summary_out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, summary_out)

    print_full_tables(summary, summary_out)
    return summary


def print_full_tables(s: dict, summary_out: str) -> None:
    print("\n" + "=" * 108)
    print("1. CLEAN-LATTICE TWO-GROUP CONSTANTS (ALL 7 CLEAN RUNS)")
    print("=" * 108)
    print(f"{'Run ID':<22} {'k_MC':>9} {'+/-pcm':>7} {'k_2G':>9} {'Diff':>8} {'w_2G':>7} {'H_00':>7} {'D1':>7} {'D2':>7} {'L2(cm)':>7}")
    print("-" * 108)
    for r in s["clean_runs_2g"]:
        print(
            f"{r['run_id']:<22} {r['k_inf_mc']:9.5f} {r['k_inf_std_pcm']:7.1f} {r['k_inf_2g']:9.5f} "
            f"{r['k_diff_pcm']:+7.1f}  {r['w_2g']:7.4f} {r['H_00']:7.4f} {r['D_1']:7.4f} {r['D_2']:7.4f} {r['L2_cm']:7.3f}"
        )

    nf = s["mc_noise_floor"]
    print("\n" + "=" * 108)
    print("2. TRUE MONTE CARLO NOISE FLOOR (A5_noise_dups: 8 PAIRS, 87 PAIRED PINS)")
    print("=" * 108)
    print(f"{'N':>3} {'Original Run':<38} {'Real%':>7} {'Rep%':>7} {'Infl':>6} {'dk(pcm)':>9} {'k_rep':>7} {'|z_k|':>6}")
    print("-" * 108)
    for p in nf["pairs"]:
        print(
            f"{p['n_pins']:3d} {p['orig_run_id']:<38} {p['real_pin_rms_pct']:7.3f} {p['reported_pin_rms_pct']:7.3f} "
            f"{p['inflation_ratio']:6.2f}x {p['dk_inf_pcm']:+9.1f} {p['reported_k_std_pcm']:7.1f} {p['k_z_score']:6.2f}"
        )
    print("-" * 108)
    print(
        f"POOLED (87 pins, 8 pairs): Real pin RMS = {nf['pooled_real_pin_rms_pct']:.3f}% | "
        f"Reported = {nf['pooled_reported_pin_rms_pct']:.3f}% | Inflation = {nf['pooled_pin_inflation_ratio']:.2f}x | "
        f"Single-run k_inf RMS = {nf['pooled_real_k_single_rms_pcm']:.1f} pcm (rep {nf['pooled_reported_k_single_rms_pcm']:.1f} pcm, {nf['pooled_k_inflation_ratio']:.2f}x)"
    )

    print("\n" + "=" * 116)
    print("3. FULL PHYSICS MODEL & LAMBDA SCALING ACROSS ALL 12 REGIMES")
    print("=" * 116)
    print(
        f"{'Regime':<24} {'f_epi':>7} {'(1-f)^2':>8} {'s0':>9} {'lam':>7} "
        f"{'RMS%':>7} {'lam=1%':>7} {'Ind%':>7} {'vs l=1':>7} {'kRMS':>7} {'kBias':>7} {'wOnly':>7}"
    )
    print("-" * 116)
    for r in s["regimes_12"]:
        print(
            f"{r['label']:<24} {r['f_epi']:7.4f} {r['one_minus_f_sq']:8.4f} {r['s0_fit']:9.6f} {r['lambda_fit']:7.4f} "
            f"{r['rms_fit_pct']:7.2f} {r['rms_lam1_pct']:7.2f} {r['rms_indep_pct']:7.2f} {r['improvement_vs_lam1']:6.2f}x "
            f"{r['k_rms_pcm']:7.1f} {r['k_bias_pcm']:+7.1f} {r['k_w_only_rms_pcm']:7.1f}"
        )
    print("-" * 116)
    for tag, sc in [
        ("All 12 regimes", s["lambda_scaling"]["all_12_regimes"]),
        ("10 Gd regimes ", s["lambda_scaling"]["gd_10_regimes"]),
        ("11 Fissile    ", s["lambda_scaling"]["fissile_11_regimes"]),
    ]:
        o = sc["origin_fit"]
        b = sc["blueprint_093"]
        a = sc["affine_fit"]
        print(
            f"  Scaling [{tag}]: origin c={o['prefactor_c']:.4f}, R2={o['r2']:.4f}, RMSE={o['rmse']:.4f} | "
            f"blueprint(0.93) R2={b['r2']:.4f}, RMSE={b['rmse']:.4f} | "
            f"affine {a['intercept']:+.4f}+{a['slope']:.4f}x, R2={a['r2']:.4f}"
        )

    ex = s["blockA_extrapolation"]
    fp = ex["fit_params_train_cv"]
    print("\n" + "=" * 108)
    print(f"4. BLOCK A PURE-PHYSICS EXTRAPOLATION (FITTED ON train_cv N<=12 ONLY: s0={fp['s0']:.6f}, lam={fp['lambda']:.4f})")
    print("=" * 108)
    print(f"{'Subset':<24} {'Runs':>5} {'Pins':>6} {'Fit%':>7} {'Bias%':>7} {'lam=1%':>7} {'Ind%':>7} {'vs l=1':>7} {'kRMS':>7} {'kBias':>8}")
    print("-" * 108)
    for name, row in [
        ("train_cv (N<=12)", ex["train_cv_overall"]),
        ("Test A (N=16,20,24)", ex["test_extrap_A_overall"]),
    ]:
        print(
            f"{name:<24} {row['n_runs']:5d} {row['n_pins_total']:6d} {row['rms_fit_pct']:7.2f} {row['bias_fit_pct']:+7.2f} "
            f"{row['rms_lam1_pct']:7.2f} {row['rms_indep_pct']:7.2f} {row['improvement_vs_lam1']:6.2f}x "
            f"{row['k_rms_pcm']:7.1f} {row['k_bias_pcm']:+8.1f}"
        )
    print("-" * 108)
    for grp in ("symmetric", "random", "clustered"):
        row = ex["testA_by_group"][grp]
        print(
            f"  Test A: {grp:<14} {row['n_runs']:5d} {row['n_pins_total']:6d} {row['rms_fit_pct']:7.2f} {row['bias_fit_pct']:+7.2f} "
            f"{row['rms_lam1_pct']:7.2f} {row['rms_indep_pct']:7.2f} {row['improvement_vs_lam1']:6.2f}x "
            f"{row['k_rms_pcm']:7.1f} {row['k_bias_pcm']:+8.1f}"
        )
    print("-" * 108)
    for row in ex["by_N"]:
        tag = f"N={row['n_pins']:2d} ({'train' if row['n_pins'] <= 12 else 'TestA'})"
        print(
            f"  {tag:<22} {row['n_runs']:5d} {row['n_pins_total']:6d} {row['rms_fit_pct']:7.2f} {row['bias_fit_pct']:+7.2f} "
            f"{row['rms_lam1_pct']:7.2f} {row['rms_indep_pct']:7.2f} {row['improvement_vs_lam1']:6.2f}x "
            f"{row['k_rms_pcm']:7.1f} {row['k_bias_pcm']:+8.1f}"
        )

    print("\n" + "=" * 108)
    print("5. GUIDE-TUBE HETEROGENEITY & SPECTRAL HARDENING RESIDUAL AUDIT")
    print("=" * 108)
    for bkey in ("blockA_train_cv", "blockA_test_extrap_A", "blockA_combined", "blockB_all11"):
        ra = s["residual_audit"][bkey]
        print(f"\n  [{bkey}] Overall (n={ra['overall']['n']}): bias={ra['overall']['bias_pct']:+.2f}%, RMS={ra['overall']['rms_pct']:.2f}%")
        for cls in ("ortho", "diag_only", "non_gt"):
            st = ra["by_gt_class"][cls]
            print(f"    GT {cls:<10} (n={st['n']:4d}): bias={st['bias_pct']:+6.2f}%, med={st['median_pct']:+6.2f}%, RMS={st['rms_pct']:5.2f}%")
        print("    By touching abs neighbors:", {k: f"n={v['n']}, b={v['bias_pct']:+.2f}%, rms={v['rms_pct']:.2f}%" for k, v in ra["by_n_touch_abs"].items() if v["n"] > 0})
        c_s = ra["correlations_with_signed_err"]
        print(
            f"    Correlations (signed err): f_epi r={c_s['f_epi_pin']['pearson_r']}, "
            f"df_epi r={c_s['delta_f_epi_pin']['pearson_r']}, "
            f"n_touch r={c_s['n_touch_abs']['pearson_r']}, "
            f"shadow_dep r={c_s['shadow_dep']['pearson_r']}"
        )
    print("\n" + "=" * 108)
    print(f"Saved summary -> {summary_out}")
    print(f"Saved figures -> {list(s['figure_paths'].keys())}")
    print("=" * 108)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3A Physics Scaling Analysis & Residual Audit.")
    parser.add_argument(
        "--compiled",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json",
        help="Path to compiled_dataset.json.",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/results/stage3a_physics_summary.json",
        help="Output path for lightweight Stage 3A summary JSON.",
    )
    parser.add_argument(
        "--fig-dir",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/figures/stage3a",
        help="Output directory for Stage 3A SVG and 300 DPI PNG figures.",
    )
    parser.add_argument("--max-mode", type=int, default=60, help="Cosine mode truncation M (default 60).")
    args = parser.parse_args()
    run_stage3a(args.compiled, args.summary_out, args.fig_dir, max_mode=args.max_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
