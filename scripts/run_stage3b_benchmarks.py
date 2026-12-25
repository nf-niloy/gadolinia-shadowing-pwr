#!/usr/bin/env python3
"""
Stage 3B: Physics vs Pure ML (GBDT / MLP / GNN / GP) vs Hybrid Physics+ML Benchmarks.

Consumes compiled_dataset.json (from Stage 3A) and evaluates five model families
under strict zero-leakage protocols:
  - M1: Pure Physics (2-parameter two-group shadowing kernel H_ij)
  - M2a / M2b: Pure ML Tabular (GBDT and MLP on pin-level geometry features)
  - M3: Pure GNN (permutation-invariant PyTorch MPNN over complete absorber graph)
  - M4: Pure Gaussian Process (RBF/Matern-2.5 GP on pin-level geometry features)
  - M5a / M5b / M5c: Hybrid Physics + Residual ML (Ridge, GBDT, and Residual GNN
        predicting relative residual r_i = (a_i - a_phys) / a_phys from strictly
        local, dimensionless, regime-transferable features)

Four core evaluations:
  - Eval 1: In-Distribution 5-fold CV on Block A train_cv (N <= 12, 200 runs)
  - Eval 2: Zero-refit Extrapolation on Test A (N in {16, 20, 24}: sym, rand, clustered)
  - Eval 3: Sample Efficiency Curve (n in {1, 3, 10, 25, 50, 100, 200} -> Test A)
  - Eval 4: OOD Regime Transfer across Test B (B01-B09) and Test C (B10 Er2O3, B11 B4C)
            under both strict Zero-Shot and 1-Shot (single 12-pin anchor) protocols.

Saves lightweight metrics JSON to results/stage3b_benchmark_summary.json and
three publication-grade figures (SVG + 300 DPI PNG) to figures/stage3b/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import j1
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn


# =============================================================================
# Geometry, Constants, and Stage 3A Reference Numbers
# =============================================================================
PIN_PITCH_CM = 1.26
ASSY_PITCH_CM = 21.50
HALF_GAP_CM = 0.5 * (ASSY_PITCH_CM - 17 * PIN_PITCH_CM)  # 0.04 cm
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

# Stage 3A locked reference constants
MC_NOISE_FLOOR_PCT = 1.160
MC_K_NOISE_PCM = 42.8
AFFINE_LAM_INTERCEPT = 0.2391  # Stage 3A 10-Gd affine law: lambda = a + b*(1 - f_epi)^2
AFFINE_LAM_SLOPE = 0.6679

SEEDS_3 = [42, 102, 202]
SAMPLE_EFF_NS = [1, 3, 10, 25, 50, 100, 200]

REGIME_ORDER = [
    ("nominal_hfp", "Nominal HFP", "Nominal"),
    ("gd2pct", "B01: 2% Gd", "Absorber wt%"),
    ("gd4pct", "B02: 4% Gd", "Absorber wt%"),
    ("gd12pct", "B03: 12% Gd", "Absorber wt%"),
    ("boron600", "B04: 600 ppm B", "Host lattice"),
    ("boron1200", "B05: 1200 ppm B", "Host lattice"),
    ("rho045", "B06: H2O 0.45", "Host lattice"),
    ("rho065", "B07: H2O 0.65", "Host lattice"),
    ("rho076", "B08: H2O 0.76", "Host lattice"),
    ("enr3pct", "B09: 3% U-235", "Host lattice"),
    ("erbia6pct", "B10: 6% Er2O3", "Test C (Alt.)"),
    ("b4c2pct", "B11: 2% B4C", "Test C (Alt.)"),
]

HOST_PERTURBED_REGIMES = {"boron600", "boron1200", "rho045", "rho065", "rho076", "enr3pct"}
ABSORBER_PERTURBED_REGIMES = {"gd2pct", "gd4pct", "gd12pct", "erbia6pct", "b4c2pct"}


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def pin_rc_to_box_xy(row: int, col: int) -> Tuple[float, float]:
    return (
        HALF_GAP_CM + (col + 0.5) * PIN_PITCH_CM,
        HALF_GAP_CM + (16 - row + 0.5) * PIN_PITCH_CM,
    )


def map_test_a_family(layout_family: str) -> str:
    lf = layout_family.lower()
    if lf.startswith("sym"):
        return "Symmetric"
    if lf.startswith("clus"):
        return "Clustered"
    return "Random"


# =============================================================================
# Exact Two-Group Shadowing Kernel (identical to Stage 3A)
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
    return {
        "delta0": delta0,
        "k0_2g": k0_2g,
        "w": w,
        "G_00": g00,
        "Phi2_total_2g": phi2_total_2g,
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
) -> Tuple[np.ndarray, dict]:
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
    H_full = (psi * W.reshape(-1)[:, None]).T @ psi

    c_self = compute_free_space_self_term(c2g, bar_phi_2, r_pin_cm)
    H_full = H_full - c_self * np.eye(N)

    meta = {
        "k0_2g": float(k0_2g),
        "w_2g": float(derived["w"]),
        "bar_phi_2": float(bar_phi_2),
        "c_self": float(c_self),
    }
    return H_full, meta


def predict_physics_absorption(p: np.ndarray, H: np.ndarray, s0: float, lam: float) -> np.ndarray:
    s = s0 * p
    A_mat = np.eye(len(p)) + lam * (s[:, None] * H)
    return np.linalg.solve(A_mat, s)


def fit_physics_parameters(
    run_objs: Sequence[dict],
    fix_lambda: Optional[float] = None,
) -> Tuple[float, float]:
    ratios = np.concatenate([r["a_tot"] / r["p_clean"] for r in run_objs])
    s0_init = float(np.median(ratios)) * 1.15

    if fix_lambda is not None:
        lam_fixed = float(fix_lambda)

        def res_s0(x: np.ndarray) -> np.ndarray:
            s0 = float(x[0])
            return np.concatenate([
                (predict_physics_absorption(r["p_clean"], r["H"], s0, lam_fixed) - r["a_tot"]) / r["a_tot"]
                for r in run_objs
            ])

        opt = least_squares(res_s0, x0=[s0_init], bounds=([1e-6], [1.0]))
        return float(opt.x[0]), lam_fixed

    best = None
    for lam0 in (0.35, 0.72, 1.0):
        def res_both(x: np.ndarray) -> np.ndarray:
            s0, lam = float(x[0]), float(x[1])
            return np.concatenate([
                (predict_physics_absorption(r["p_clean"], r["H"], s0, lam) - r["a_tot"]) / r["a_tot"]
                for r in run_objs
            ])

        opt = least_squares(res_both, x0=[s0_init, lam0], bounds=([1e-6, 0.0], [1.0, 3.0]))
        if best is None or float(opt.cost) < best[0]:
            best = (float(opt.cost), float(opt.x[0]), float(opt.x[1]))

    assert best is not None
    return best[1], best[2]


# =============================================================================
# Run Preprocessing & Pure-Geometry Feature Extraction (Zero Leakage)
# =============================================================================
def reflective_pairwise_distances_cm(xy: np.ndarray, L: float = ASSY_PITCH_CM) -> np.ndarray:
    """
    Minimum pairwise Euclidean distance across a reflective 2D box [0, L]^2,
    including the 9 nearest mirrored copies of each pin (self-images excluded
    on diagonal -> 0).
    """
    xs = xy[:, 0]
    ys = xy[:, 1]
    dx_candidates = np.stack([
        np.abs(xs[:, None] - xs[None, :]),
        np.abs(xs[:, None] + xs[None, :]),
        np.abs(2.0 * L - xs[:, None] - xs[None, :]),
    ], axis=0)
    dy_candidates = np.stack([
        np.abs(ys[:, None] - ys[None, :]),
        np.abs(ys[:, None] + ys[None, :]),
        np.abs(2.0 * L - ys[:, None] - ys[None, :]),
    ], axis=0)
    dx_min = np.min(dx_candidates, axis=0)
    dy_min = np.min(dy_candidates, axis=0)
    d = np.hypot(dx_min, dy_min)
    np.fill_diagonal(d, 0.0)
    return d


def prepare_run(run: dict, kernels_by_clean: Dict[str, np.ndarray]) -> dict:
    pins = run["absorber_pins"]
    n = len(pins)
    rc = np.array([[int(p["row"]), int(p["col"])] for p in pins], dtype=float)
    xy = np.array([pin_rc_to_box_xy(int(p["row"]), int(p["col"])) for p in pins], dtype=float)
    idxs = np.array([PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in pins], dtype=int)

    H_sub = kernels_by_clean[run["clean_ref"]][np.ix_(idxs, idxs)]
    p_clean = np.array([float(p["clean_power_norm"]) for p in pins], dtype=float)
    a_tot = np.array([float(p["abs_total"]) for p in pins], dtype=float)

    adj_ortho_gt = np.array([1.0 if p["adj_ortho_gt"] else 0.0 for p in pins], dtype=float)
    adj_moore_gt = np.array([1.0 if p["adj_moore_gt"] else 0.0 for p in pins], dtype=float)
    adj_diag_only_gt = np.clip(adj_moore_gt - adj_ortho_gt, 0.0, 1.0)
    n_ortho_gt = np.array([float(p["n_ortho_gt_neighbors"]) for p in pins], dtype=float)
    n_moore_gt = np.array([float(p["n_moore_gt_neighbors"]) for p in pins], dtype=float)
    min_gt_dist = np.array([float(p["min_gt_dist_pitch"]) for p in pins], dtype=float)

    # Boundary & center geometry (cm)
    L = ASSY_PITCH_CM
    dx_edge = np.minimum(xy[:, 0], L - xy[:, 0])
    dy_edge = np.minimum(xy[:, 1], L - xy[:, 1])
    dist_edge_min = np.minimum(dx_edge, dy_edge)
    dist_edge_sum = dx_edge + dy_edge
    dist_center = np.hypot(xy[:, 0] - 0.5 * L, xy[:, 1] - 0.5 * L)

    # Pairwise geometry
    dr = np.abs(rc[:, 0:1] - rc[None, :, 0])
    dc = np.abs(rc[:, 1:2] - rc[None, :, 1])
    manh = dr + dc
    cheb = np.maximum(dr, dc)
    d_pitch = np.hypot(dr, dc)
    d_direct = np.hypot(xy[:, 0:1] - xy[None, :, 0], xy[:, 1:2] - xy[None, :, 1])
    d_refl = reflective_pairwise_distances_cm(xy, L)

    is_touch = (manh == 1).astype(float)
    is_moore = (cheb == 1).astype(float)
    n_touch_abs = np.sum(is_touch, axis=1)
    n_moore_abs = np.sum(is_moore, axis=1)
    n_r2_abs = np.sum((d_pitch > 0.0) & (d_pitch <= 2.5), axis=1).astype(float)
    n_r4_abs = np.sum((d_pitch > 0.0) & (d_pitch <= 4.5), axis=1).astype(float)

    max_d = L * math.sqrt(2.0)
    d_min = np.full(n, max_d, dtype=float)
    d_2nd = np.full(n, max_d, dtype=float)
    d_3rd = np.full(n, max_d, dtype=float)
    d_mean = np.full(n, 0.5 * L, dtype=float)
    inv_d1_sum = np.zeros(n, dtype=float)
    exp_d2_sum = np.zeros(n, dtype=float)
    exp_d5_sum = np.zeros(n, dtype=float)

    if n > 1:
        for i in range(n):
            others = np.delete(d_refl[i], i)
            others_sorted = np.sort(others)
            d_min[i] = others_sorted[0]
            if len(others_sorted) >= 2:
                d_2nd[i] = others_sorted[1]
            if len(others_sorted) >= 3:
                d_3rd[i] = others_sorted[2]
            d_mean[i] = float(np.mean(others))
            inv_d1_sum[i] = float(np.sum(1.0 / (others + 0.5)))
            exp_d2_sum[i] = float(np.sum(np.exp(-others / 2.5)))
            exp_d5_sum[i] = float(np.sum(np.exp(-others / 6.0)))

    # 20 Pure-ML pin-level geometry features (no physics kernel H_ij, no a_phys)
    x_pure_tab = np.column_stack([
        p_clean,
        np.full(n, float(n), dtype=float),
        n_touch_abs,
        n_moore_abs,
        n_r2_abs,
        n_r4_abs,
        inv_d1_sum,
        exp_d2_sum,
        exp_d5_sum,
        d_min,
        d_2nd,
        d_3rd,
        d_mean,
        adj_ortho_gt,
        adj_diag_only_gt,
        n_ortho_gt,
        n_moore_gt,
        min_gt_dist,
        dist_edge_min,
        dist_center,
    ])

    # Pure GNN node features (11 strictly local pin features — no global N!)
    x_pure_gnn_node = np.column_stack([
        p_clean,
        adj_ortho_gt,
        adj_diag_only_gt,
        n_ortho_gt,
        n_moore_gt,
        min_gt_dist,
        dist_edge_min / (0.5 * L),
        dist_edge_sum / L,
        dist_center / (0.5 * L * math.sqrt(2.0)),
        n_touch_abs,
        n_moore_abs,
    ])

    # Pure GNN pairwise edge features [N, N, 9] (pure geometric decay — no fitted physics)
    d_dir_s = d_direct / L
    d_ref_s = d_refl / L
    edge_pure_gnn = np.stack([
        d_dir_s,
        d_ref_s,
        1.0 / (d_direct + 1.0),
        1.0 / (d_refl + 1.0),
        np.exp(-d_direct / 2.0),
        np.exp(-d_direct / 5.0),
        np.exp(-d_refl / 2.0),
        np.exp(-d_refl / 5.0),
        is_touch,
    ], axis=-1)

    return {
        "run_id": run["run_id"],
        "block": run["block"],
        "subblock": run["subblock"],
        "split": run["split"],
        "cv_fold": run["cv_fold"],
        "condition_id": run["condition"]["condition_id"],
        "clean_ref": run["clean_ref"],
        "layout_family": run["layout_family"],
        "n_pins": n,
        "k_inf": float(run["k_inf"]),
        "k_inf_std": float(run["k_inf_std"]),
        "f_epi": float(run["epithermal_fraction_f"]),
        "H": H_sub,
        "p_clean": p_clean,
        "a_tot": a_tot,
        "adj_ortho_gt": adj_ortho_gt,
        "adj_diag_only_gt": adj_diag_only_gt,
        "n_ortho_gt": n_ortho_gt,
        "n_moore_gt": n_moore_gt,
        "min_gt_dist": min_gt_dist,
        "dist_edge_norm": dist_edge_min / (0.5 * L),
        "n_touch_abs": n_touch_abs,
        "n_moore_abs": n_moore_abs,
        "n_r2_abs": n_r2_abs,
        "d_direct": d_direct,
        "d_refl": d_refl,
        "d_pitch": d_pitch,
        "is_touch": is_touch,
        "is_moore": is_moore,
        "x_pure_tab": x_pure_tab,
        "x_pure_gnn_node": x_pure_gnn_node,
        "edge_pure_gnn": edge_pure_gnn,
    }


def build_hybrid_local_features(
    r: dict,
    a_phys: np.ndarray,
    s0: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build strictly local, dimensionless, regime-transferable features for M5 Hybrid
    residual models (Ridge, GBDT, and Residual GNN).

    Notice: NO raw N, NO raw a_phys, NO raw s0 — every physics feature is
    dimensionless so the learned residual transfers across Gd wt%, boron,
    moderator density, enrichment, Er2O3, and B4C without retraining!
    """
    n = r["n_pins"]
    shadow_ratio = np.clip(a_phys / np.maximum(s0 * r["p_clean"], 1e-12), 0.05, 1.25)
    shadow_dep = 1.0 - shadow_ratio  # 0 for isolated pin, ~0.4-0.6 in tight clusters

    # Dimensionless pairwise shadowing contribution: lam * (s0 * p_i) * H_ij * (a_j / (s0 * p_i)) = lam * H_ij * a_j
    H_off = r["H"].copy()
    np.fill_diagonal(H_off, 0.0)
    shad_mat = lam * H_off * a_phys[None, :]  # [N, N]
    total_shad = np.sum(np.maximum(shad_mat, 0.0), axis=1)
    local_mask = (r["d_pitch"] > 0.0) & (r["d_pitch"] <= 2.5)
    local_shad = np.sum(np.where(local_mask, np.maximum(shad_mat, 0.0), 0.0), axis=1)
    local_shad_frac = local_shad / (total_shad + 0.05)

    # Tabular hybrid feature matrix (16 strictly local/dimensionless features)
    x_tab = np.column_stack([
        r["adj_ortho_gt"],
        r["adj_diag_only_gt"],
        r["n_ortho_gt"],
        r["n_moore_gt"],
        r["min_gt_dist"],
        r["n_touch_abs"],
        r["n_moore_abs"],
        r["n_r2_abs"],
        shadow_ratio,
        shadow_dep,
        local_shad,
        local_shad_frac,
        r["dist_edge_norm"],
        r["adj_ortho_gt"] * shadow_dep,
        r["adj_diag_only_gt"] * shadow_dep,
        r["n_touch_abs"] * shadow_dep,
    ])

    # Hybrid GNN node features (11 dimensionless local features)
    x_node = np.column_stack([
        r["adj_ortho_gt"],
        r["adj_diag_only_gt"],
        r["n_ortho_gt"],
        r["n_moore_gt"],
        r["min_gt_dist"],
        r["n_touch_abs"],
        r["n_moore_abs"],
        shadow_ratio,
        shadow_dep,
        local_shad_frac,
        r["dist_edge_norm"],
    ])

    # Hybrid GNN edge features [N, N, 6] (dimensionless physics + local geometry)
    norm_shad_edge = np.clip(shad_mat / (1.0 + total_shad[:, None]), -0.5, 1.0)
    edge_hyb = np.stack([
        r["d_direct"] / ASSY_PITCH_CM,
        r["d_refl"] / ASSY_PITCH_CM,
        np.exp(-r["d_refl"] / 2.5),
        r["is_touch"],
        r["is_moore"],
        norm_shad_edge,
    ], axis=-1)

    return x_tab, x_node, edge_hyb


# =============================================================================
# Evaluation Metrics
# =============================================================================
def compute_metrics(
    run_objs: Sequence[dict],
    preds_by_run: Sequence[np.ndarray],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    rel_all = []
    k_errs_pcm = []
    for r, a_hat in zip(run_objs, preds_by_run):
        a_hat = np.asarray(a_hat, dtype=float)
        rel = (a_hat - r["a_tot"]) / r["a_tot"] * 100.0
        rel_all.append(rel)
        k0 = k0_mc_by_clean[r["clean_ref"]]
        w = w_by_clean[r["clean_ref"]]
        k_pred = k0 - w * float(np.sum(a_hat))
        k_errs_pcm.append((k_pred - r["k_inf"]) * 1e5)

    rel_cat = np.concatenate(rel_all)
    k_arr = np.asarray(k_errs_pcm, dtype=float)
    return {
        "n_runs": int(len(run_objs)),
        "n_pins": int(len(rel_cat)),
        "pin_rms_pct": float(np.sqrt(np.mean(rel_cat ** 2))),
        "pin_mae_pct": float(np.mean(np.abs(rel_cat))),
        "pin_max_abs_pct": float(np.max(np.abs(rel_cat))),
        "pin_bias_pct": float(np.mean(rel_cat)),
        "k_rms_pcm": float(np.sqrt(np.mean(k_arr ** 2))),
        "k_bias_pcm": float(np.mean(k_arr)),
    }


def aggregate_seed_metrics(seed_metrics: Sequence[dict]) -> dict:
    keys = ["pin_rms_pct", "pin_mae_pct", "pin_max_abs_pct", "pin_bias_pct", "k_rms_pcm", "k_bias_pcm"]
    out: Dict[str, Any] = {
        "n_runs": seed_metrics[0]["n_runs"],
        "n_pins": seed_metrics[0]["n_pins"],
        "n_seeds": len(seed_metrics),
    }
    for k in keys:
        vals = np.array([m[k] for m in seed_metrics], dtype=float)
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=0))
    return out


# =============================================================================
# PyTorch Models: Pure MLP (M2b), Pure GNN (M3), Hybrid Residual GNN (M5c)
# =============================================================================
class PinMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PaddedMPNN(nn.Module):
    """
    Compact permutation-invariant Message-Passing Graph Neural Network operating
    on padded graph batches [B, N_max, D]. Works identically for any N >= 1
    (for N=1, edge mask is all zero so message sum is 0 and node MLP predicts).
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        zero_init_head: bool = False,
    ):
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.msg_mlps = nn.ModuleList()
        self.upd_mlps = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.msg_mlps.append(nn.Sequential(
                nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
            self.upd_mlps.append(nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        if zero_init_head:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        x: torch.Tensor,         # [B, N, Dn]
        e: torch.Tensor,         # [B, N, N, De]
        node_mask: torch.Tensor, # [B, N] float 0/1
        edge_mask: torch.Tensor, # [B, N, N] float 0/1 (zero on diagonal & padding)
    ) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.node_enc(x) * node_mask.unsqueeze(-1)
        for msg_mlp, upd_mlp, norm in zip(self.msg_mlps, self.upd_mlps, self.norms):
            hi = h.unsqueeze(2).expand(B, N, N, -1)
            hj = h.unsqueeze(1).expand(B, N, N, -1)
            m_in = torch.cat([hi, hj, e], dim=-1)
            m = msg_mlp(m_in) * edge_mask.unsqueeze(-1)
            agg = torch.sum(m, dim=2)  # Sum aggregation preserves N-scaling of shadowing
            dh = upd_mlp(torch.cat([h, agg], dim=-1))
            h = norm(h + dh) * node_mask.unsqueeze(-1)
        out = self.head(h).squeeze(-1) * node_mask
        return out


def collate_graphs(
    node_list: Sequence[np.ndarray],
    edge_list: Sequence[np.ndarray],
    target_list: Optional[Sequence[np.ndarray]] = None,
    phys_list: Optional[Sequence[np.ndarray]] = None,
) -> dict:
    B = len(node_list)
    N_max = max(arr.shape[0] for arr in node_list)
    Dn = node_list[0].shape[1]
    De = edge_list[0].shape[2]

    X = np.zeros((B, N_max, Dn), dtype=np.float32)
    E = np.zeros((B, N_max, N_max, De), dtype=np.float32)
    nmask = np.zeros((B, N_max), dtype=np.float32)
    emask = np.zeros((B, N_max, N_max), dtype=np.float32)
    Y = np.zeros((B, N_max), dtype=np.float32)
    P = np.ones((B, N_max), dtype=np.float32)
    lens = []

    for b in range(B):
        n = node_list[b].shape[0]
        lens.append(n)
        X[b, :n] = node_list[b]
        E[b, :n, :n] = edge_list[b]
        nmask[b, :n] = 1.0
        if n > 1:
            em = np.ones((n, n), dtype=np.float32) - np.eye(n, dtype=np.float32)
            emask[b, :n, :n] = em
        if target_list is not None:
            Y[b, :n] = target_list[b]
        if phys_list is not None:
            P[b, :n] = phys_list[b]

    return {
        "X": torch.from_numpy(X),
        "E": torch.from_numpy(E),
        "nmask": torch.from_numpy(nmask),
        "emask": torch.from_numpy(emask),
        "Y": torch.from_numpy(Y),
        "P": torch.from_numpy(P),
        "lens": lens,
    }


# =============================================================================
# Model Wrappers (Fit strictly on train_runs -> Predict on any eval_runs)
# =============================================================================
class PureGBDTModel:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model: Optional[GradientBoostingRegressor] = None

    def fit(self, train_runs: Sequence[dict]) -> "PureGBDTModel":
        X = np.vstack([r["x_pure_tab"] for r in train_runs])
        y = np.log(np.concatenate([r["a_tot"] for r in train_runs]))
        n_samples = len(y)
        min_leaf = 1 if n_samples < 25 else (3 if n_samples < 100 else 5)
        n_est = 100 if n_samples < 50 else 220
        self.model = GradientBoostingRegressor(
            n_estimators=n_est,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85 if n_samples >= 20 else 1.0,
            min_samples_leaf=min_leaf,
            random_state=self.seed,
        )
        self.model.fit(X, y)
        return self

    def predict(self, eval_runs: Sequence[dict]) -> List[np.ndarray]:
        assert self.model is not None
        out = []
        for r in eval_runs:
            y_hat = self.model.predict(r["x_pure_tab"])
            out.append(np.exp(np.clip(y_hat, -12.0, 2.0)))
        return out


class PureMLPModel:
    def __init__(self, seed: int = 42, epochs: int = 240):
        self.seed = seed
        self.epochs = epochs
        self.scaler = StandardScaler()
        self.net: Optional[PinMLP] = None
        self.log_scale: float = 0.0

    def fit(self, train_runs: Sequence[dict]) -> "PureMLPModel":
        set_all_seeds(self.seed)
        X_raw = np.vstack([r["x_pure_tab"] for r in train_runs])
        a_all = np.concatenate([r["a_tot"] for r in train_runs])
        self.log_scale = float(np.median(np.log(a_all)))
        X_s = self.scaler.fit_transform(X_raw).astype(np.float32)

        Xt = torch.from_numpy(X_s)
        at = torch.from_numpy(a_all.astype(np.float32))
        self.net = PinMLP(X_s.shape[1], hidden=64)
        wd = 3e-3 if len(a_all) >= 80 else 1e-2
        opt = torch.optim.AdamW(self.net.parameters(), lr=4e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            log_delta = torch.clamp(self.net(Xt), -3.5, 3.5)
            pred = torch.exp(self.log_scale + log_delta)
            loss = torch.mean(((pred - at) / at) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()
            sched.step()
        return self

    def predict(self, eval_runs: Sequence[dict]) -> List[np.ndarray]:
        assert self.net is not None
        self.net.eval()
        out = []
        with torch.no_grad():
            for r in eval_runs:
                X_s = self.scaler.transform(r["x_pure_tab"]).astype(np.float32)
                log_delta = torch.clamp(self.net(torch.from_numpy(X_s)), -3.5, 3.5)
                pred = torch.exp(self.log_scale + log_delta).numpy().astype(float)
                out.append(pred)
        return out


class PureGPModel:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.scaler = StandardScaler()
        self.gp: Optional[GaussianProcessRegressor] = None
        self.y_mean: float = 0.0

    def fit(self, train_runs: Sequence[dict]) -> "PureGPModel":
        X_raw = np.vstack([r["x_pure_tab"] for r in train_runs])
        y = np.log(np.concatenate([r["a_tot"] for r in train_runs]))
        self.y_mean = float(np.mean(y))
        X_s = self.scaler.fit_transform(X_raw)
        kernel = (
            ConstantKernel(1.0, (1e-2, 1e2))
            * Matern(length_scale=2.0, length_scale_bounds=(1e-1, 1e2), nu=2.5)
            + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 5e-1))
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=1,
            random_state=self.seed,
            normalize_y=False,
        )
        self.gp.fit(X_s, y - self.y_mean)
        return self

    def predict(self, eval_runs: Sequence[dict]) -> List[np.ndarray]:
        assert self.gp is not None
        out = []
        for r in eval_runs:
            X_s = self.scaler.transform(r["x_pure_tab"])
            y_hat = self.gp.predict(X_s) + self.y_mean
            out.append(np.exp(np.clip(y_hat, -12.0, 2.0)))
        return out


class PureGNNModel:
    def __init__(self, seed: int = 42, epochs: int = 220):
        self.seed = seed
        self.epochs = epochs
        self.node_scaler = StandardScaler()
        self.net: Optional[PaddedMPNN] = None
        self.log_scale: float = 0.0

    def fit(self, train_runs: Sequence[dict]) -> "PureGNNModel":
        set_all_seeds(self.seed)
        X_all = np.vstack([r["x_pure_gnn_node"] for r in train_runs])
        a_all = np.concatenate([r["a_tot"] for r in train_runs])
        self.log_scale = float(np.median(np.log(a_all)))
        self.node_scaler.fit(X_all)

        nodes_s = [self.node_scaler.transform(r["x_pure_gnn_node"]) for r in train_runs]
        edges = [r["edge_pure_gnn"] for r in train_runs]
        targets = [r["a_tot"] for r in train_runs]
        batch = collate_graphs(nodes_s, edges, target_list=targets)

        Dn = X_all.shape[1]
        De = edges[0].shape[2]
        self.net = PaddedMPNN(Dn, De, hidden_dim=32, n_layers=2, zero_init_head=False)
        wd = 2e-3 if len(train_runs) >= 20 else 8e-3
        opt = torch.optim.AdamW(self.net.parameters(), lr=4e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        X_t, E_t = batch["X"], batch["E"]
        nmask, emask, Y_t = batch["nmask"], batch["emask"], batch["Y"]
        denom_nodes = torch.clamp(torch.sum(nmask), min=1.0)
        safe_Y = torch.where(nmask > 0.5, Y_t, torch.ones_like(Y_t))

        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            log_delta = torch.clamp(self.net(X_t, E_t, nmask, emask), -3.5, 3.5)
            pred = torch.exp(self.log_scale + log_delta)
            rel_sq = (((pred - safe_Y) / safe_Y) ** 2) * nmask
            loss = torch.sum(rel_sq) / denom_nodes
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()
            sched.step()
        return self

    def predict(self, eval_runs: Sequence[dict]) -> List[np.ndarray]:
        assert self.net is not None
        self.net.eval()
        nodes_s = [self.node_scaler.transform(r["x_pure_gnn_node"]) for r in eval_runs]
        edges = [r["edge_pure_gnn"] for r in eval_runs]
        batch = collate_graphs(nodes_s, edges)
        with torch.no_grad():
            log_delta = torch.clamp(
                self.net(batch["X"], batch["E"], batch["nmask"], batch["emask"]),
                -3.5, 3.5,
            )
            pred = torch.exp(self.log_scale + log_delta).numpy().astype(float)
        return [pred[i, :n] for i, n in enumerate(batch["lens"])]


class HybridRidgeModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.ridge: Optional[RidgeCV] = None

    def fit(
        self,
        train_runs: Sequence[dict],
        s0: float,
        lam: float,
    ) -> "HybridRidgeModel":
        X_list, r_list, w_list = [], [], []
        for r in train_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            X_list.append(x_tab)
            r_list.append((r["a_tot"] - a_phys) / a_phys)
            w_list.append((a_phys / r["a_tot"]) ** 2)
        X = np.vstack(X_list)
        y = np.concatenate(r_list)
        w = np.concatenate(w_list)

        X_s = self.scaler.fit_transform(X)
        alphas = np.logspace(0.0, 3.5, 16)
        self.ridge = RidgeCV(alphas=alphas)
        self.ridge.fit(X_s, y, sample_weight=w)
        return self

    def predict(
        self,
        eval_runs: Sequence[dict],
        s0: float,
        lam: float,
    ) -> List[np.ndarray]:
        assert self.ridge is not None
        out = []
        for r in eval_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            r_hat = np.clip(self.ridge.predict(self.scaler.transform(x_tab)), -0.35, 0.35)
            out.append(a_phys * (1.0 + r_hat))
        return out


class HybridGBDTModel:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model: Optional[GradientBoostingRegressor] = None

    def fit(
        self,
        train_runs: Sequence[dict],
        s0: float,
        lam: float,
    ) -> "HybridGBDTModel":
        X_list, r_list, w_list = [], [], []
        for r in train_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            X_list.append(x_tab)
            r_list.append((r["a_tot"] - a_phys) / a_phys)
            w_list.append((a_phys / r["a_tot"]) ** 2)
        X = np.vstack(X_list)
        y = np.concatenate(r_list)
        w = np.concatenate(w_list)

        n_samples = len(y)
        min_leaf = 2 if n_samples < 40 else (5 if n_samples < 150 else 10)
        n_est = 60 if n_samples < 50 else 120
        self.model = GradientBoostingRegressor(
            n_estimators=n_est,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.8 if n_samples >= 25 else 1.0,
            min_samples_leaf=min_leaf,
            random_state=self.seed,
        )
        self.model.fit(X, y, sample_weight=w)
        return self

    def predict(
        self,
        eval_runs: Sequence[dict],
        s0: float,
        lam: float,
    ) -> List[np.ndarray]:
        assert self.model is not None
        out = []
        for r in eval_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            r_hat = np.clip(self.model.predict(x_tab), -0.35, 0.35)
            out.append(a_phys * (1.0 + r_hat))
        return out


class HybridGNNModel:
    def __init__(self, seed: int = 42, epochs: int = 180):
        self.seed = seed
        self.epochs = epochs
        self.node_scaler = StandardScaler()
        self.net: Optional[PaddedMPNN] = None

    def fit(
        self,
        train_runs: Sequence[dict],
        s0: float,
        lam: float,
    ) -> "HybridGNNModel":
        set_all_seeds(self.seed)
        nodes_raw, edges_list, phys_list, targets = [], [], [], []
        for r in train_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            _, x_node, e_hyb = build_hybrid_local_features(r, a_phys, s0, lam)
            nodes_raw.append(x_node)
            edges_list.append(e_hyb)
            phys_list.append(a_phys)
            targets.append(r["a_tot"])

        self.node_scaler.fit(np.vstack(nodes_raw))
        nodes_s = [self.node_scaler.transform(x) for x in nodes_raw]
        batch = collate_graphs(nodes_s, edges_list, target_list=targets, phys_list=phys_list)

        Dn = nodes_raw[0].shape[1]
        De = edges_list[0].shape[2]
        # Zero-initialized readout => epoch 0 equals exact Pure Physics
        self.net = PaddedMPNN(Dn, De, hidden_dim=24, n_layers=2, zero_init_head=True)
        wd = 8e-3 if len(train_runs) >= 25 else 3e-2
        opt = torch.optim.AdamW(self.net.parameters(), lr=2.5e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        X_t, E_t = batch["X"], batch["E"]
        nmask, emask = batch["nmask"], batch["emask"]
        Y_t, P_t = batch["Y"], batch["P"]
        denom_nodes = torch.clamp(torch.sum(nmask), min=1.0)
        safe_Y = torch.where(nmask > 0.5, Y_t, torch.ones_like(Y_t))

        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            r_hat = 0.35 * torch.tanh(self.net(X_t, E_t, nmask, emask))
            pred = P_t * (1.0 + r_hat)
            rel_sq = (((pred - safe_Y) / safe_Y) ** 2) * nmask
            # Mild L2 penalty on residual amplitude to prevent overfitting tiny subsets
            reg = 5e-4 * torch.sum((r_hat ** 2) * nmask) / denom_nodes
            loss = torch.sum(rel_sq) / denom_nodes + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
            opt.step()
            sched.step()
        return self

    def predict(
        self,
        eval_runs: Sequence[dict],
        s0: float,
        lam: float,
    ) -> List[np.ndarray]:
        assert self.net is not None
        self.net.eval()
        nodes_s, edges_list, phys_list = [], [], []
        for r in eval_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            _, x_node, e_hyb = build_hybrid_local_features(r, a_phys, s0, lam)
            nodes_s.append(self.node_scaler.transform(x_node))
            edges_list.append(e_hyb)
            phys_list.append(a_phys)
        batch = collate_graphs(nodes_s, edges_list, phys_list=phys_list)
        with torch.no_grad():
            r_hat = 0.35 * torch.tanh(
                self.net(batch["X"], batch["E"], batch["nmask"], batch["emask"])
            )
            pred = (batch["P"] * (1.0 + r_hat)).numpy().astype(float)
        return [pred[i, :n] for i, n in enumerate(batch["lens"])]


def fit_1shot_multiplicative_scale(anchor_run: dict, pred_anchor: np.ndarray) -> float:
    """
    Optimal 1-parameter scalar recalibration c minimizing relative squared error
    on a single anchor run: min_c sum_i ((c * y_hat_i - y_i) / y_i)^2.
    """
    r = np.asarray(pred_anchor, dtype=float) / anchor_run["a_tot"]
    return float(np.sum(r) / np.maximum(np.sum(r * r), 1e-12))


# =============================================================================
# Four Core Evaluations
# =============================================================================
def run_eval1_5fold_cv(
    train_cv: Sequence[dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    """Strict 5-fold CV using exact manifest cv_fold (0..4, 40 runs/fold)."""
    t0 = time.perf_counter()
    folds = sorted({int(r["cv_fold"]) for r in train_cv})
    assert folds == [0, 1, 2, 3, 4], f"Unexpected CV folds: {folds}"

    # Store out-of-fold predictions per model and per seed
    oof_det: Dict[str, Dict[str, np.ndarray]] = {
        "M1_Physics": {},
        "M4_Pure_GP": {},
        "M5a_Hybrid_Ridge": {},
    }
    oof_seed: Dict[str, List[Dict[str, np.ndarray]]] = {
        "M2a_Pure_GBDT": [{} for _ in SEEDS_3],
        "M2b_Pure_MLP": [{} for _ in SEEDS_3],
        "M3_Pure_GNN": [{} for _ in SEEDS_3],
        "M5b_Hybrid_GBDT": [{} for _ in SEEDS_3],
        "M5c_Hybrid_GNN": [{} for _ in SEEDS_3],
    }

    fold_phys_params = []
    for f in folds:
        tr = [r for r in train_cv if int(r["cv_fold"]) != f]
        va = [r for r in train_cv if int(r["cv_fold"]) == f]

        # M1 Physics
        s0_f, lam_f = fit_physics_parameters(tr)
        fold_phys_params.append({"fold": f, "s0": s0_f, "lambda": lam_f})
        for r in va:
            oof_det["M1_Physics"][r["run_id"]] = predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f)

        # M4 Pure GP
        gp = PureGPModel(seed=42 + f).fit(tr)
        for r, pred in zip(va, gp.predict(va)):
            oof_det["M4_Pure_GP"][r["run_id"]] = pred

        # M5a Hybrid-Ridge
        hr = HybridRidgeModel().fit(tr, s0_f, lam_f)
        for r, pred in zip(va, hr.predict(va, s0_f, lam_f)):
            oof_det["M5a_Hybrid_Ridge"][r["run_id"]] = pred

        # Stochastic models across 3 seeds
        for si, seed in enumerate(SEEDS_3):
            gbdt = PureGBDTModel(seed=seed + f).fit(tr)
            for r, pred in zip(va, gbdt.predict(va)):
                oof_seed["M2a_Pure_GBDT"][si][r["run_id"]] = pred

            mlp = PureMLPModel(seed=seed + f).fit(tr)
            for r, pred in zip(va, mlp.predict(va)):
                oof_seed["M2b_Pure_MLP"][si][r["run_id"]] = pred

            gnn = PureGNNModel(seed=seed + f).fit(tr)
            for r, pred in zip(va, gnn.predict(va)):
                oof_seed["M3_Pure_GNN"][si][r["run_id"]] = pred

            hgb = HybridGBDTModel(seed=seed + f).fit(tr, s0_f, lam_f)
            for r, pred in zip(va, hgb.predict(va, s0_f, lam_f)):
                oof_seed["M5b_Hybrid_GBDT"][si][r["run_id"]] = pred

            hgnn = HybridGNNModel(seed=seed + f).fit(tr, s0_f, lam_f)
            for r, pred in zip(va, hgnn.predict(va, s0_f, lam_f)):
                oof_seed["M5c_Hybrid_GNN"][si][r["run_id"]] = pred

    results: Dict[str, Any] = {"fold_physics_params": fold_phys_params, "models": {}}

    for name, pmap in oof_det.items():
        preds = [pmap[r["run_id"]] for r in train_cv]
        m = compute_metrics(train_cv, preds, k0_mc_by_clean, w_by_clean)
        # Also compute fold-wise RMS std
        f_rms = [
            compute_metrics(
                [r for r in train_cv if int(r["cv_fold"]) == f],
                [pmap[r["run_id"]] for r in train_cv if int(r["cv_fold"]) == f],
                k0_mc_by_clean, w_by_clean,
            )["pin_rms_pct"]
            for f in folds
        ]
        m["fold_pin_rms_std"] = float(np.std(f_rms, ddof=0))
        m["pin_rms_pct_std"] = 0.0
        m["k_rms_pcm_std"] = 0.0
        results["models"][name] = m

    for name, smaps in oof_seed.items():
        s_metrics = [
            compute_metrics(train_cv, [pm[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
            for pm in smaps
        ]
        agg = aggregate_seed_metrics(s_metrics)
        # Ensemble-averaged prediction across seeds for reference
        ens_preds = [
            np.mean([pm[r["run_id"]] for pm in smaps], axis=0)
            for r in train_cv
        ]
        agg["ensemble_pin_rms_pct"] = compute_metrics(train_cv, ens_preds, k0_mc_by_clean, w_by_clean)["pin_rms_pct"]
        results["models"][name] = agg

    results["wall_time_s"] = round(time.perf_counter() - t0, 2)
    return results


def fit_full_train_models(train_cv: Sequence[dict]) -> dict:
    """Train all models strictly on the 200 Block A train_cv runs (zero test leakage)."""
    t0 = time.perf_counter()
    s0_full, lam_full = fit_physics_parameters(train_cv)

    fitted: Dict[str, Any] = {
        "s0_nom": s0_full,
        "lam_nom": lam_full,
        "M4_Pure_GP": PureGPModel(seed=42).fit(train_cv),
        "M5a_Hybrid_Ridge": HybridRidgeModel().fit(train_cv, s0_full, lam_full),
        "M2a_Pure_GBDT": [PureGBDTModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M2b_Pure_MLP": [PureMLPModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M3_Pure_GNN": [PureGNNModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M5b_Hybrid_GBDT": [HybridGBDTModel(seed=s).fit(train_cv, s0_full, lam_full) for s in SEEDS_3],
        "M5c_Hybrid_GNN": [HybridGNNModel(seed=s).fit(train_cv, s0_full, lam_full) for s in SEEDS_3],
        "wall_time_s": 0.0,
    }
    fitted["wall_time_s"] = round(time.perf_counter() - t0, 2)
    return fitted


def run_eval2_test_a(
    test_a: Sequence[dict],
    fitted: dict,
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    """Zero-refit evaluation on Test A (N in {16, 20, 24}: Symmetric, Random, Clustered)."""
    s0_nom, lam_nom = fitted["s0_nom"], fitted["lam_nom"]

    by_fam = {
        fam: [r for r in test_a if map_test_a_family(r["layout_family"]) == fam]
        for fam in ("Symmetric", "Random", "Clustered")
    }
    by_N = {
        N: [r for r in test_a if r["n_pins"] == N]
        for N in (16, 20, 24)
    }

    def eval_single_pred_fn(pred_fn: Callable[[Sequence[dict]], List[np.ndarray]]) -> dict:
        out = {
            "overall": compute_metrics(test_a, pred_fn(test_a), k0_mc_by_clean, w_by_clean),
            "by_family": {
                fam: compute_metrics(sub, pred_fn(sub), k0_mc_by_clean, w_by_clean)
                for fam, sub in by_fam.items()
            },
            "by_N": {
                str(N): compute_metrics(sub, pred_fn(sub), k0_mc_by_clean, w_by_clean)
                for N, sub in by_N.items()
            },
        }
        return out

    def eval_seeded(models: Sequence[Any], is_hybrid: bool) -> dict:
        seed_outs = []
        for m in models:
            if is_hybrid:
                seed_outs.append(eval_single_pred_fn(lambda rs, _m=m: _m.predict(rs, s0_nom, lam_nom)))
            else:
                seed_outs.append(eval_single_pred_fn(lambda rs, _m=m: _m.predict(rs)))

        return {
            "overall": aggregate_seed_metrics([so["overall"] for so in seed_outs]),
            "by_family": {
                fam: aggregate_seed_metrics([so["by_family"][fam] for so in seed_outs])
                for fam in ("Symmetric", "Random", "Clustered")
            },
            "by_N": {
                str(N): aggregate_seed_metrics([so["by_N"][str(N)] for so in seed_outs])
                for N in (16, 20, 24)
            },
        }

    models_out: Dict[str, Any] = {}
    # Deterministic models
    for name, fn in [
        ("M1_Physics", lambda rs: [predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in rs]),
        ("M4_Pure_GP", lambda rs: fitted["M4_Pure_GP"].predict(rs)),
        ("M5a_Hybrid_Ridge", lambda rs: fitted["M5a_Hybrid_Ridge"].predict(rs, s0_nom, lam_nom)),
    ]:
        res = eval_single_pred_fn(fn)
        res["overall"]["pin_rms_pct_std"] = 0.0
        res["overall"]["k_rms_pcm_std"] = 0.0
        for fam in res["by_family"]:
            res["by_family"][fam]["pin_rms_pct_std"] = 0.0
        models_out[name] = res

    # Seeded models
    for name, is_hyb in [
        ("M2a_Pure_GBDT", False),
        ("M2b_Pure_MLP", False),
        ("M3_Pure_GNN", False),
        ("M5b_Hybrid_GBDT", True),
        ("M5c_Hybrid_GNN", True),
    ]:
        models_out[name] = eval_seeded(fitted[name], is_hybrid=is_hyb)

    return {"models": models_out}


def run_eval3_sample_efficiency(
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    eval2_models: dict,
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    """
    Train all models on n in {1, 3, 10, 25, 50, 100, 200} Block A layouts
    (3 deterministic random subsets per n < 200; n=200 reuses Eval 2) and
    evaluate on Test A (N=16, 20, 24).
    """
    t0 = time.perf_counter()
    model_names = [
        "M1_Physics",
        "M2a_Pure_GBDT",
        "M2b_Pure_MLP",
        "M3_Pure_GNN",
        "M4_Pure_GP",
        "M5a_Hybrid_Ridge",
        "M5b_Hybrid_GBDT",
        "M5c_Hybrid_GNN",
    ]
    test_a_clus = [r for r in test_a if map_test_a_family(r["layout_family"]) == "Clustered"]

    # Pre-index eligible multi-pin layouts for n=1 identifiability (N >= 6 so 2-param physics is identifiable)
    multi_ge6_idx = [i for i, r in enumerate(train_cv) if r["n_pins"] >= 6]

    curves: Dict[str, Dict[str, Any]] = {m: {} for m in model_names}
    subset_manifest: Dict[str, Any] = {}

    for n in SAMPLE_EFF_NS:
        if n == len(train_cv):
            subset_manifest[str(n)] = {"n_subsets": 1, "note": "Full train_cv (200 runs, matches Eval 2)"}
            for m in model_names:
                ov = eval2_models[m]["overall"]
                cl = eval2_models[m]["by_family"]["Clustered"]
                curves[m][str(n)] = {
                    "pin_rms_mean": ov["pin_rms_pct"],
                    "pin_rms_std": ov.get("pin_rms_pct_std", 0.0),
                    "clustered_rms_mean": cl["pin_rms_pct"],
                    "clustered_rms_std": cl.get("pin_rms_pct_std", 0.0),
                    "k_rms_mean": ov["k_rms_pcm"],
                    "k_rms_std": ov.get("k_rms_pcm_std", 0.0),
                }
            continue

        per_model_ov: Dict[str, List[float]] = {m: [] for m in model_names}
        per_model_cl: Dict[str, List[float]] = {m: [] for m in model_names}
        per_model_k: Dict[str, List[float]] = {m: [] for m in model_names}
        sub_info = []

        for rep in range(3):
            rng = np.random.default_rng(20260420 + 1000 * n + rep * 37)
            if n == 1:
                pick = int(rng.choice(multi_ge6_idx))
                idxs = [pick]
            else:
                # Draw uniform subset ensuring at least one multi-pin run (N >= 4)
                for _ in range(100):
                    idxs = rng.choice(len(train_cv), size=n, replace=False).tolist()
                    if any(train_cv[i]["n_pins"] >= 4 for i in idxs):
                        break
            sub = [train_cv[i] for i in idxs]
            sub_pins = int(sum(r["n_pins"] for r in sub))
            sub_info.append({
                "rep": rep,
                "n_pins": sub_pins,
                "run_ids": [r["run_id"] for r in sub] if n <= 10 else [r["run_id"] for r in sub[:3]] + ["..."],
            })

            seed = SEEDS_3[rep]
            s0_s, lam_s = fit_physics_parameters(sub)

            preds_all = {
                "M1_Physics": [predict_physics_absorption(r["p_clean"], r["H"], s0_s, lam_s) for r in test_a],
                "M2a_Pure_GBDT": PureGBDTModel(seed=seed).fit(sub).predict(test_a),
                "M2b_Pure_MLP": PureMLPModel(seed=seed, epochs=200).fit(sub).predict(test_a),
                "M3_Pure_GNN": PureGNNModel(seed=seed, epochs=200).fit(sub).predict(test_a),
                "M4_Pure_GP": PureGPModel(seed=seed).fit(sub).predict(test_a),
                "M5a_Hybrid_Ridge": HybridRidgeModel().fit(sub, s0_s, lam_s).predict(test_a, s0_s, lam_s),
                "M5b_Hybrid_GBDT": HybridGBDTModel(seed=seed).fit(sub, s0_s, lam_s).predict(test_a, s0_s, lam_s),
                "M5c_Hybrid_GNN": HybridGNNModel(seed=seed, epochs=160).fit(sub, s0_s, lam_s).predict(test_a, s0_s, lam_s),
            }

            clus_indices = [i for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == "Clustered"]
            for m, p_all in preds_all.items():
                ov = compute_metrics(test_a, p_all, k0_mc_by_clean, w_by_clean)
                cl = compute_metrics(test_a_clus, [p_all[i] for i in clus_indices], k0_mc_by_clean, w_by_clean)
                per_model_ov[m].append(ov["pin_rms_pct"])
                per_model_cl[m].append(cl["pin_rms_pct"])
                per_model_k[m].append(ov["k_rms_pcm"])

        subset_manifest[str(n)] = {"n_subsets": 3, "subsets": sub_info}
        for m in model_names:
            curves[m][str(n)] = {
                "pin_rms_mean": float(np.mean(per_model_ov[m])),
                "pin_rms_std": float(np.std(per_model_ov[m], ddof=0)),
                "clustered_rms_mean": float(np.mean(per_model_cl[m])),
                "clustered_rms_std": float(np.std(per_model_cl[m], ddof=0)),
                "k_rms_mean": float(np.mean(per_model_k[m])),
                "k_rms_std": float(np.std(per_model_k[m], ddof=0)),
            }

    return {
        "n_values": SAMPLE_EFF_NS,
        "subsets": subset_manifest,
        "curves": curves,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }


def run_eval4_ood_transfer(
    all_runs: Sequence[dict],
    fitted: dict,
    clean_metas: Dict[str, dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    """
    Evaluate all models across all 11 OOD regimes (Test B: B01-B09; Test C: B10 Er2O3, B11 B4C)
    under BOTH:
      1. Zero-Shot (0 target poisoned runs):
         - Pure Physics uses clean-lattice H_ij, p_clean, clean-flux-scaled s0 = s0_nom * (phi2 / phi2_nom)
           and lam_nom (also reports raw unscaled s0_nom and Stage 3A affine lambda variants).
         - Pure ML/GNN/GP use frozen Block A train_cv models directly.
         - Hybrid uses zero-shot physics + FROZEN Block A residual ML/GNN models.
      2. 1-Shot Recalibration (single 12-pin anchor `*_n12_anchor_stage1`, evaluated strictly
         on the remaining 9 held-out runs = 107 pins per regime):
         - Pure Physics 1-shot (2-param): fit (s0, lam) on the 12-pin anchor.
         - Pure Physics 1-shot (affine-lam): fit 1 scalar s0 on anchor using Stage 3A affine lambda(f_epi_anchor).
         - Hybrid 1-shot: recalibrate ONLY physics scalars (s0, lam) on anchor, keeping Block A residual ML FROZEN!
         - Pure ML 1-shot (for fairness): fit 1 multiplicative scale c on the same 12-pin anchor.
    """
    s0_nom = fitted["s0_nom"]
    lam_nom = fitted["lam_nom"]
    phi2_nom = clean_metas["A0_clean_nominal"]["bar_phi_2"]

    per_regime: Dict[str, Any] = {}
    # Pooled aggregators on held-out 9 runs per regime
    pooled_groups = {
        "test_B_all9": [cid for cid, _, _ in REGIME_ORDER[1:10]],
        "test_B_host6": [cid for cid, _, _ in REGIME_ORDER[4:10]],
        "test_B_gd3": [cid for cid, _, _ in REGIME_ORDER[1:4]],
        "test_C_alt2": ["erbia6pct", "b4c2pct"],
        "all_11_ood": [cid for cid, _, _ in REGIME_ORDER[1:]],
    }

    def pred_seeded_avg(models: Sequence[Any], rs: Sequence[dict], hyb_params: Optional[Tuple[float, float]] = None) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
        per_seed = [
            m.predict(rs, hyb_params[0], hyb_params[1]) if hyb_params is not None else m.predict(rs)
            for m in models
        ]
        avg = [np.mean([per_seed[s][i] for s in range(len(models))], axis=0) for i in range(len(rs))]
        return avg, per_seed

    for cond_id, label, grp in REGIME_ORDER[1:]:
        reg_runs = [r for r in all_runs if r["condition_id"] == cond_id]
        anchor_list = [r for r in reg_runs if "n12_anchor_stage1" in r["run_id"]]
        held = [r for r in reg_runs if "n12_anchor_stage1" not in r["run_id"]]
        assert len(anchor_list) == 1 and len(held) == 9, f"Unexpected anchor split for {cond_id}"
        anchor = anchor_list[0]
        cref = anchor["clean_ref"]

        # Clean-lattice zero-shot physics parameters
        phi2_ratio = clean_metas[cref]["bar_phi_2"] / phi2_nom
        s0_0s_phi2 = s0_nom * phi2_ratio
        # Affine lambda using target regime anchor f_epi (for 1-shot affine & diagnostic 0-shot affine)
        lam_aff_anch = AFFINE_LAM_INTERCEPT + AFFINE_LAM_SLOPE * ((1.0 - anchor["f_epi"]) ** 2)

        # 1-shot physics calibration on single 12-pin anchor ONLY
        s0_1s_2p, lam_1s_2p = fit_physics_parameters([anchor])
        s0_1s_aff, _ = fit_physics_parameters([anchor], fix_lambda=lam_aff_anch)

        # Evaluate ALL models on the exact 9 held-out runs (apples-to-apples 0-shot vs 1-shot!)
        zero_shot: Dict[str, Any] = {}
        one_shot: Dict[str, Any] = {}

        # --- M1 Pure Physics ---
        zero_shot["M1_Physics_phi2"] = compute_metrics(
            held, [predict_physics_absorption(r["p_clean"], r["H"], s0_0s_phi2, lam_nom) for r in held],
            k0_mc_by_clean, w_by_clean,
        )
        zero_shot["M1_Physics_raw"] = compute_metrics(
            held, [predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in held],
            k0_mc_by_clean, w_by_clean,
        )
        zero_shot["M1_Physics_phi2_aff"] = compute_metrics(
            held, [predict_physics_absorption(r["p_clean"], r["H"], s0_0s_phi2, lam_aff_anch) for r in held],
            k0_mc_by_clean, w_by_clean,
        )
        one_shot["M1_Physics_2p"] = compute_metrics(
            held, [predict_physics_absorption(r["p_clean"], r["H"], s0_1s_2p, lam_1s_2p) for r in held],
            k0_mc_by_clean, w_by_clean,
        )
        one_shot["M1_Physics_aff"] = compute_metrics(
            held, [predict_physics_absorption(r["p_clean"], r["H"], s0_1s_aff, lam_aff_anch) for r in held],
            k0_mc_by_clean, w_by_clean,
        )

        # --- M4 Pure GP (deterministic) ---
        gp_p_held = fitted["M4_Pure_GP"].predict(held)
        gp_p_anch = fitted["M4_Pure_GP"].predict([anchor])[0]
        c_gp = fit_1shot_multiplicative_scale(anchor, gp_p_anch)
        zero_shot["M4_Pure_GP"] = compute_metrics(held, gp_p_held, k0_mc_by_clean, w_by_clean)
        one_shot["M4_Pure_GP_scale"] = compute_metrics(held, [c_gp * p for p in gp_p_held], k0_mc_by_clean, w_by_clean)

        # --- M2a, M2b, M3 Pure ML/GNN (seeded) ---
        for name in ("M2a_Pure_GBDT", "M2b_Pure_MLP", "M3_Pure_GNN"):
            _, p_held_seeds = pred_seeded_avg(fitted[name], held)
            _, p_anch_seeds = pred_seeded_avg(fitted[name], [anchor])
            m_0s = [compute_metrics(held, ps, k0_mc_by_clean, w_by_clean) for ps in p_held_seeds]
            m_1s = []
            for ps_h, ps_a in zip(p_held_seeds, p_anch_seeds):
                c = fit_1shot_multiplicative_scale(anchor, ps_a[0])
                m_1s.append(compute_metrics(held, [c * p for p in ps_h], k0_mc_by_clean, w_by_clean))
            zero_shot[name] = aggregate_seed_metrics(m_0s)
            one_shot[f"{name}_scale"] = aggregate_seed_metrics(m_1s)

        # --- M5a Hybrid-Ridge (FROZEN residual weights!) ---
        hr = fitted["M5a_Hybrid_Ridge"]
        zero_shot["M5a_Hybrid_Ridge"] = compute_metrics(
            held, hr.predict(held, s0_0s_phi2, lam_nom), k0_mc_by_clean, w_by_clean,
        )
        one_shot["M5a_Hybrid_Ridge_2p"] = compute_metrics(
            held, hr.predict(held, s0_1s_2p, lam_1s_2p), k0_mc_by_clean, w_by_clean,
        )
        one_shot["M5a_Hybrid_Ridge_aff"] = compute_metrics(
            held, hr.predict(held, s0_1s_aff, lam_aff_anch), k0_mc_by_clean, w_by_clean,
        )

        # --- M5b Hybrid-GBDT & M5c Hybrid-GNN (FROZEN residual weights!) ---
        for name in ("M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"):
            _, ps_0s = pred_seeded_avg(fitted[name], held, hyb_params=(s0_0s_phi2, lam_nom))
            _, ps_1s_2p = pred_seeded_avg(fitted[name], held, hyb_params=(s0_1s_2p, lam_1s_2p))
            _, ps_1s_aff = pred_seeded_avg(fitted[name], held, hyb_params=(s0_1s_aff, lam_aff_anch))
            zero_shot[name] = aggregate_seed_metrics([compute_metrics(held, ps, k0_mc_by_clean, w_by_clean) for ps in ps_0s])
            one_shot[f"{name}_2p"] = aggregate_seed_metrics([compute_metrics(held, ps, k0_mc_by_clean, w_by_clean) for ps in ps_1s_2p])
            one_shot[f"{name}_aff"] = aggregate_seed_metrics([compute_metrics(held, ps, k0_mc_by_clean, w_by_clean) for ps in ps_1s_aff])

        per_regime[cond_id] = {
            "label": label,
            "group": grp,
            "split": anchor["split"],
            "anchor_run_id": anchor["run_id"],
            "anchor_f_epi": round(anchor["f_epi"], 5),
            "phi2_ratio": round(phi2_ratio, 5),
            "s0_0shot_phi2": round(s0_0s_phi2, 6),
            "s0_1shot_2p": round(s0_1s_2p, 6),
            "lam_1shot_2p": round(lam_1s_2p, 5),
            "s0_1shot_aff": round(s0_1s_aff, 6),
            "lam_aff_anchor": round(lam_aff_anch, 5),
            "zero_shot": zero_shot,
            "one_shot": one_shot,
        }

    # Aggregate mean RMS% across regime groups
    group_summary: Dict[str, Any] = {}
    zs_keys = list(next(iter(per_regime.values()))["zero_shot"].keys())
    os_keys = list(next(iter(per_regime.values()))["one_shot"].keys())
    for gname, cids in pooled_groups.items():
        group_summary[gname] = {
            "regimes": cids,
            "zero_shot_mean_pin_rms_pct": {
                k: round(float(np.mean([per_regime[c]["zero_shot"][k]["pin_rms_pct"] for c in cids])), 3)
                for k in zs_keys
            },
            "one_shot_mean_pin_rms_pct": {
                k: round(float(np.mean([per_regime[c]["one_shot"][k]["pin_rms_pct"] for c in cids])), 3)
                for k in os_keys
            },
            "one_shot_mean_k_rms_pcm": {
                k: round(float(np.mean([per_regime[c]["one_shot"][k]["k_rms_pcm"] for c in cids])), 1)
                for k in os_keys
            },
        }

    return {"per_regime": per_regime, "group_summary": group_summary}


# =============================================================================
# Publication-Grade Figures (SVG + 300 DPI PNG)
# =============================================================================
def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def save_dual(fig: plt.Figure, fig_dir: str, stem: str) -> Dict[str, str]:
    os.makedirs(fig_dir, exist_ok=True)
    svg_p = os.path.join(fig_dir, f"{stem}.svg")
    png_p = os.path.join(fig_dir, f"{stem}.png")
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return {"svg": svg_p, "png": png_p}


# Okabe-Ito / Nature-aligned colorblind-safe palette
MODEL_STYLES = {
    "M1_Physics":        {"label": "M1: Pure Physics (2-param)", "color": "#1E3A5F", "marker": "o", "ls": "-"},
    "M2a_Pure_GBDT":     {"label": "M2a: Pure GBDT",             "color": "#D55E00", "marker": "s", "ls": "--"},
    "M2b_Pure_MLP":      {"label": "M2b: Pure MLP",              "color": "#E69F00", "marker": "^", "ls": "--"},
    "M3_Pure_GNN":       {"label": "M3: Pure GNN (MPNN)",        "color": "#CC79A7", "marker": "D", "ls": "-."},
    "M4_Pure_GP":        {"label": "M4: Pure GP (Matérn-2.5)",   "color": "#56B4E9", "marker": "v", "ls": ":"},
    "M5a_Hybrid_Ridge":  {"label": "M5a: Hybrid Physics+Ridge",  "color": "#009E73", "marker": "P", "ls": "-"},
    "M5b_Hybrid_GBDT":   {"label": "M5b: Hybrid Physics+GBDT",   "color": "#2E8B57", "marker": "X", "ls": "-"},
    "M5c_Hybrid_GNN":    {"label": "M5c: Hybrid Physics+GNN",    "color": "#0072B2", "marker": "*", "ls": "-"},
}


def make_fig1_sample_efficiency(summary: dict, fig_dir: str) -> Dict[str, str]:
    """Fig 1: Sample Efficiency Curve (Test A overall & Clustered RMS% vs training size n)."""
    set_pub_style()
    e3 = summary["eval3_sample_efficiency"]
    ns = np.array(e3["n_values"], dtype=float)
    curves = e3["curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"wspace": 0.24})

    plot_models = [
        "M2a_Pure_GBDT",
        "M2b_Pure_MLP",
        "M3_Pure_GNN",
        "M4_Pure_GP",
        "M1_Physics",
        "M5a_Hybrid_Ridge",
        "M5b_Hybrid_GBDT",
        "M5c_Hybrid_GNN",
    ]

    for ax, metric_key, std_key, title, panel_tag in [
        (ax1, "pin_rms_mean", "pin_rms_std", "Test A Overall Extrapolation (N = 16, 20, 24)", "a"),
        (ax2, "clustered_rms_mean", "clustered_rms_std", "Test A Clustered Extrapolation (Hardest Regime)", "b"),
    ]:
        ax.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
        ax.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, zorder=2)

        for m in plot_models:
            st = MODEL_STYLES[m]
            ys = np.array([curves[m][str(int(n))][metric_key] for n in ns], dtype=float)
            sd = np.array([curves[m][str(int(n))][std_key] for n in ns], dtype=float)
            lw = 2.05 if m in ("M1_Physics", "M5b_Hybrid_GBDT") else (1.7 if m.startswith("M5") else 1.35)
            ms = 5.6 if m in ("M5b_Hybrid_GBDT", "M5c_Hybrid_GNN") else 4.6
            zo = 7 if m == "M5b_Hybrid_GBDT" else (6 if m.startswith(("M1", "M5")) else 4)
            ax.plot(
                ns, ys,
                color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=lw, ms=ms, mec="white", mew=0.45, label=st["label"], zorder=zo,
            )
            ax.fill_between(
                ns, np.maximum(ys - sd, 0.4), ys + sd,
                color=st["color"], alpha=0.10, lw=0, zorder=zo - 1,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(int(n)) for n in ns])
        ax.set_xlabel("Number of Block A training layouts (n)")
        ax.set_ylabel("Per-pin absorption RMS error (%)")
        ax.set_title(title, pad=8)
        ax.set_ylim(0.85, 72.0 if panel_tag == "a" else 110.0)
        yticks = [1, 2, 5, 10, 20, 50] if panel_tag == "a" else [1, 2, 5, 10, 20, 50, 100]
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y}%" for y in yticks])
        ax.grid(True, which="major", color="#E5E9EE", lw=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.12, 1.04, panel_tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
        ax.text(
            1.08, MC_NOISE_FLOOR_PCT * 0.94, "MC noise floor (1.16%)",
            fontsize=7.3, color="#37434F", va="top", ha="left",
        )

    # Clean non-overlapping callouts on panel a
    p_n1 = curves["M1_Physics"]["1"]["pin_rms_mean"]
    hr_n1 = curves["M5a_Hybrid_Ridge"]["1"]["pin_rms_mean"]
    hg_n200 = curves["M5b_Hybrid_GBDT"]["200"]["pin_rms_mean"]
    p_n200 = curves["M1_Physics"]["200"]["pin_rms_mean"]
    ax1.annotate(
        f"n=1: Physics {p_n1:.2f}%\nHybrid-Ridge {hr_n1:.2f}%",
        xy=(1.0, hr_n1), xytext=(1.55, 1.48),
        fontsize=7.1, color="#1E3A5F",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7FAFC", ec="#B8C7D6", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#1E3A5F", lw=0.7),
    )
    ax1.annotate(
        f"n=200: Hybrid-GBDT {hg_n200:.2f}%\n(Physics {p_n200:.2f}%)",
        xy=(200.0, hg_n200), xytext=(22.0, 1.36),
        fontsize=7.1, color="#1E6B43",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F2FAF5", ec="#99CBB0", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#1E6B43", lw=0.7),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.08),
        ncol=4, frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2",
    )
    return save_dual(fig, fig_dir, "fig1_sample_efficiency")


def make_fig2_extrapolation_breakdown(summary: dict, fig_dir: str) -> Dict[str, str]:
    """Fig 2: In-Dist 5-Fold CV vs Test A (Sym, Rand, Clustered) breakdown across M1-M5 + k_inf panel."""
    set_pub_style()
    e1 = summary["eval1_5fold_cv"]["models"]
    e2 = summary["eval2_test_a"]["models"]

    models_order = [
        "M2a_Pure_GBDT",
        "M2b_Pure_MLP",
        "M3_Pure_GNN",
        "M4_Pure_GP",
        "M1_Physics",
        "M5a_Hybrid_Ridge",
        "M5b_Hybrid_GBDT",
        "M5c_Hybrid_GNN",
    ]
    short_labels = [
        "Pure\nGBDT",
        "Pure\nMLP",
        "Pure\nGNN",
        "Pure\nGP",
        "Pure\nPhysics",
        "Hybrid\nRidge",
        "Hybrid\nGBDT",
        "Hybrid\nGNN",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.24})

    # Panel a: Per-pin RMS% grouped by evaluation regime
    x = np.arange(len(models_order))
    w = 0.20
    regimes = [
        ("In-Dist 5-Fold CV (N ≤ 12)", "#5A7D9A", lambda m: (e1[m]["pin_rms_pct"], e1[m].get("pin_rms_pct_std", 0.0))),
        ("Test A: Symmetric",          "#2E8B57", lambda m: (e2[m]["by_family"]["Symmetric"]["pin_rms_pct"], e2[m]["by_family"]["Symmetric"].get("pin_rms_pct_std", 0.0))),
        ("Test A: Random",             "#E69F00", lambda m: (e2[m]["by_family"]["Random"]["pin_rms_pct"], e2[m]["by_family"]["Random"].get("pin_rms_pct_std", 0.0))),
        ("Test A: Clustered",          "#C85A32", lambda m: (e2[m]["by_family"]["Clustered"]["pin_rms_pct"], e2[m]["by_family"]["Clustered"].get("pin_rms_pct_std", 0.0))),
    ]

    ax1.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax1.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    max_y = 0.0
    for idx, (rlabel, col, getter) in enumerate(regimes):
        vals, errs = zip(*[getter(m) for m in models_order])
        vals_arr = np.array(vals, dtype=float)
        errs_arr = np.array(errs, dtype=float)
        max_y = max(max_y, float(np.max(vals_arr + errs_arr)))
        pos = x + (idx - 1.5) * w
        bars = ax1.bar(
            pos, vals_arr, width=w * 0.92, yerr=errs_arr,
            color=col, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#222222", lw=0.7, capsize=1.8),
            label=rlabel, zorder=3,
        )
        if idx == 3:
            for b, v, er in zip(bars, vals_arr, errs_arr):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, v + er + 0.35, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.8, color="#8E3616", fontweight="bold",
                )

    ax1.axvline(3.5, color="#8A99A8", ls="--", lw=0.8, zorder=2)
    ax1.set_ylim(0.0, max_y * 1.24)
    ax1.text(1.5, max_y * 1.13, "Pure Data-Driven ML", ha="center", va="bottom", fontsize=8.0, color="#6A4035", fontweight="bold")
    ax1.text(5.5, max_y * 1.13, "Physics & Hybrid Physics+ML", ha="center", va="bottom", fontsize=8.0, color="#1E3A5F", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.6)
    ax1.set_ylabel("Per-pin absorption RMS error (%)")
    ax1.set_title("Per-Pin Absorption: In-Dist CV vs Test A Extrapolation", pad=10)
    ax1.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.88),
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.2,
    )
    ax1.text(-0.10, 1.04, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="bottom")

    # Panel b: Assembly k_inf RMS (pcm) on In-Dist CV vs Test A Overall
    w2 = 0.34
    k_cv = np.array([e1[m]["k_rms_pcm"] for m in models_order], dtype=float)
    k_ta = np.array([e2[m]["overall"]["k_rms_pcm"] for m in models_order], dtype=float)
    k_ta_sd = np.array([e2[m]["overall"].get("k_rms_pcm_std", 0.0) for m in models_order], dtype=float)

    ax2.axhspan(0.0, MC_K_NOISE_PCM, color="#DCE3EA", alpha=0.55, zorder=1)
    ax2.axhline(MC_K_NOISE_PCM, color="#4D5D6C", ls=":", lw=1.1, label="MC k floor (43 pcm)", zorder=2)

    ax2.bar(x - w2 / 2, k_cv, width=w2 * 0.92, color="#5A7D9A", edgecolor="white", lw=0.5, label="In-Dist 5-Fold CV", zorder=3)
    b2 = ax2.bar(
        x + w2 / 2, k_ta, width=w2 * 0.92, yerr=k_ta_sd,
        color="#1E3A5F", edgecolor="white", lw=0.5,
        error_kw=dict(ecolor="#222222", lw=0.7, capsize=1.8),
        label="Test A Overall (N = 16–24)", zorder=3,
    )
    for b, v, er in zip(b2, k_ta, k_ta_sd):
        ax2.text(
            b.get_x() + b.get_width() / 2.0, v + er + 22.0, f"{v:.0f}",
            ha="center", va="bottom", fontsize=6.8, color="#1E3A5F", fontweight="bold",
        )

    ax2.axvline(3.5, color="#8A99A8", ls="--", lw=0.8, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.4)
    ax2.set_ylabel(r"Assembly $k_\infty$ RMS error (pcm)")
    ax2.set_ylim(0.0, float(np.max(k_ta + k_ta_sd)) * 1.18)
    ax2.set_title(r"Assembly $k_\infty$ Prediction (Unfitted Two-Group $w$)", pad=10)
    ax2.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.2)
    ax2.text(-0.14, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="bottom")

    return save_dual(fig, fig_dir, "fig2_extrapolation_breakdown")


def make_fig3_ood_regime_transfer(summary: dict, fig_dir: str) -> Dict[str, str]:
    """Fig 3: OOD Transfer across all 11 regimes (Test B B01-B09 & Test C B10-B11), 0-shot vs 1-shot."""
    set_pub_style()
    per_reg = summary["eval4_ood_transfer"]["per_regime"]
    cids = [cid for cid, _, _ in REGIME_ORDER[1:]]
    xlabels = [
        "B01\n2% Gd", "B02\n4% Gd", "B03\n12% Gd",
        "B04\n600B", "B05\n1200B", "B06\nρ0.45", "B07\nρ0.65", "B08\nρ0.76", "B09\n3% U",
        "B10\nEr2O3", "B11\nB4C",
    ]
    x = np.arange(len(cids))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.6, 7.6), sharex=True, gridspec_kw={"hspace": 0.28})

    # Panel a: Zero-Shot Transfer (0 target poisoned runs, log scale)
    w1 = 0.19
    zs_series = [
        ("M2a_Pure_GBDT",    "Pure GBDT (0-shot)",                    "#D55E00"),
        ("M3_Pure_GNN",      "Pure GNN (0-shot)",                     "#CC79A7"),
        ("M1_Physics_phi2",  r"Pure Physics (0-shot, clean $\bar{\phi}_2$)", "#1E3A5F"),
        ("M5b_Hybrid_GBDT",  "Hybrid Physics+GBDT (0-shot, frozen ML)", "#2E8B57"),
    ]
    ax1.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax1.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    for idx, (key, lbl, col) in enumerate(zs_series):
        vals = np.array([per_reg[c]["zero_shot"][key]["pin_rms_pct"] for c in cids], dtype=float)
        pos = x + (idx - 1.5) * w1
        ax1.bar(pos, vals, width=w1 * 0.90, color=col, edgecolor="white", lw=0.45, label=lbl, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.85, 420.0)
    ax1.set_yticks([1, 2, 5, 10, 25, 60, 150])
    ax1.set_yticklabels(["1%", "2%", "5%", "10%", "25%", "60%", "150%"])
    ax1.axvline(2.5, color="#8A99A8", ls="--", lw=0.8)
    ax1.axvline(8.5, color="#8A99A8", ls="--", lw=0.8)
    ax1.text(1.0, 255.0, "Absorber wt% Change\n(0-shot blind to $s_0$)", ha="center", va="center", fontsize=7.5, color="#6A4035", fontweight="bold")
    ax1.text(5.5, 255.0, r"Host Lattice Perturbations (Test B)" + "\n" + r"(Clean 2G $\bar{\phi}_2$-scaling transfers zero-shot)", ha="center", va="center", fontsize=7.5, color="#1E3A5F", fontweight="bold")
    ax1.text(9.5, 255.0, "Test C\n(New Absorber)", ha="center", va="center", fontsize=7.5, color="#7A3E65", fontweight="bold")
    ax1.set_ylabel("Per-pin RMS error (%, log)")
    ax1.set_title("Zero-Shot OOD Transfer (0 Target Poisoned Runs; 9 Held-Out Runs / Regime)", pad=28)
    ax1.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5,
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.0,
    )
    ax1.text(-0.07, 1.08, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="bottom")

    # Panel b: 1-Shot Anchor Recalibration (single 12-pin anchor, evaluated on 9 held-out runs)
    w2 = 0.165
    os_series = [
        ("M2a_Pure_GBDT_scale",  "Pure GBDT (1-shot scale)",           "#D55E00"),
        ("M3_Pure_GNN_scale",    "Pure GNN (1-shot scale)",            "#CC79A7"),
        ("M1_Physics_2p",        "Pure Physics (1-shot 2-param)",      "#1E3A5F"),
        ("M5b_Hybrid_GBDT_2p",   "Hybrid-GBDT (1-shot, frozen ML)",    "#2E8B57"),
        ("M5c_Hybrid_GNN_2p",    "Hybrid-GNN (1-shot, frozen GNN)",    "#0072B2"),
    ]
    ax2.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax2.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    ymax_b = 0.0
    for idx, (key, lbl, col) in enumerate(os_series):
        vals = np.array([per_reg[c]["one_shot"][key]["pin_rms_pct"] for c in cids], dtype=float)
        ymax_b = max(ymax_b, float(np.max(vals)))
        pos = x + (idx - 2.0) * w2
        bars = ax2.bar(pos, vals, width=w2 * 0.90, color=col, edgecolor="white", lw=0.45, label=lbl, zorder=3)
        if key == "M5b_Hybrid_GBDT_2p":
            for b, v in zip(bars, vals):
                ax2.text(
                    b.get_x() + b.get_width() / 2.0, v + 0.25, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.6, color="#1B5E3A", fontweight="bold",
                )

    ax2.axvline(2.5, color="#8A99A8", ls="--", lw=0.8)
    ax2.axvline(8.5, color="#8A99A8", ls="--", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=7.8)
    ax2.set_ylabel("Per-pin RMS error (%)")
    ax2.set_ylim(0.0, min(max(ymax_b * 1.24, 13.0), 20.0))
    ax2.set_title("1-Shot Anchor Recalibration (Single 12-Pin Anchor; Residual ML/GNN Kept 100% Frozen)", pad=8)
    ax2.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.1)
    ax2.text(-0.07, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="bottom")

    return save_dual(fig, fig_dir, "fig3_ood_regime_transfer")


def generate_all_figures(summary: dict, fig_dir: str) -> dict:
    return {
        "fig1_sample_efficiency": make_fig1_sample_efficiency(summary, fig_dir),
        "fig2_extrapolation_breakdown": make_fig2_extrapolation_breakdown(summary, fig_dir),
        "fig3_ood_regime_transfer": make_fig3_ood_regime_transfer(summary, fig_dir),
    }


# =============================================================================
# Console Summary Printer
# =============================================================================
def print_summary_tables(summary: dict) -> None:
    print("=" * 98)
    print("STAGE 3B BENCHMARK SUMMARY — PHYSICS vs PURE ML/GNN/GP vs HYBRID PHYSICS+ML")
    print("=" * 98)

    e1 = summary["eval1_5fold_cv"]["models"]
    e2 = summary["eval2_test_a"]["models"]
    print("\n[EVAL 1 & EVAL 2] In-Dist 5-Fold CV (N<=12) vs Zero-Refit Test A Extrapolation (N=16,20,24)")
    print(f"MC noise floor: pin = {MC_NOISE_FLOOR_PCT:.2f}%, k_inf = {MC_K_NOISE_PCM:.1f} pcm")
    hdr = f"{'Model':18s} | {'CV RMS%':11s} {'CV Max%':7s} {'CV k(pcm)':9s} | {'TA All%':11s} {'Sym%':6s} {'Rand%':6s} {'Clus%':6s} {'TA k(pcm)':9s}"
    print(hdr)
    print("-" * len(hdr))
    order = [
        "M1_Physics",
        "M2a_Pure_GBDT",
        "M2b_Pure_MLP",
        "M3_Pure_GNN",
        "M4_Pure_GP",
        "M5a_Hybrid_Ridge",
        "M5b_Hybrid_GBDT",
        "M5c_Hybrid_GNN",
    ]
    for m in order:
        c = e1[m]
        t = e2[m]["overall"]
        bf = e2[m]["by_family"]
        cv_s = f"{c['pin_rms_pct']:.2f}±{c.get('pin_rms_pct_std', 0.0):.2f}"
        ta_s = f"{t['pin_rms_pct']:.2f}±{t.get('pin_rms_pct_std', 0.0):.2f}"
        print(
            f"{m:18s} | {cv_s:11s} {c['pin_max_abs_pct']:6.2f}% {c['k_rms_pcm']:9.1f} | "
            f"{ta_s:11s} {bf['Symmetric']['pin_rms_pct']:5.2f}% {bf['Random']['pin_rms_pct']:5.2f}% "
            f"{bf['Clustered']['pin_rms_pct']:5.2f}% {t['k_rms_pcm']:9.1f}"
        )

    print("\n[EVAL 3] Sample Efficiency on Test A (Pin RMS% mean ± std across 3 subsets)")
    e3 = summary["eval3_sample_efficiency"]["curves"]
    hdr3 = f"{'Model':18s} | " + " ".join([f"{'n='+str(n):>10s}" for n in SAMPLE_EFF_NS])
    print(hdr3)
    print("-" * len(hdr3))
    for m in order:
        row = " ".join([f"{e3[m][str(n)]['pin_rms_mean']:5.2f}±{e3[m][str(n)]['pin_rms_std']:4.2f}" for n in SAMPLE_EFF_NS])
        print(f"{m:18s} | {row}")

    print("\n[EVAL 4] OOD Transfer Across 11 Regimes (9 Held-Out Runs/Regime): 0-Shot vs 1-Shot Anchor")
    pr = summary["eval4_ood_transfer"]["per_regime"]
    hdr4 = (
        f"{'Regime':14s} | {'0s GBDT':7s} {'0s GNN':7s} {'0s Phy':7s} {'0s HyG':7s} | "
        f"{'1s GBDT':7s} {'1s GNN':7s} {'1s Phy':7s} {'1s HyR':7s} {'1s HyG':7s} {'1s Aff':7s}"
    )
    print(hdr4)
    print("-" * len(hdr4))
    for cid, lbl, _ in REGIME_ORDER[1:]:
        zs = pr[cid]["zero_shot"]
        os_ = pr[cid]["one_shot"]
        print(
            f"{cid:14s} | "
            f"{zs['M2a_Pure_GBDT']['pin_rms_pct']:6.2f}% "
            f"{zs['M3_Pure_GNN']['pin_rms_pct']:6.2f}% "
            f"{zs['M1_Physics_phi2']['pin_rms_pct']:6.2f}% "
            f"{zs['M5c_Hybrid_GNN']['pin_rms_pct']:6.2f}% | "
            f"{os_['M2a_Pure_GBDT_scale']['pin_rms_pct']:6.2f}% "
            f"{os_['M3_Pure_GNN_scale']['pin_rms_pct']:6.2f}% "
            f"{os_['M1_Physics_2p']['pin_rms_pct']:6.2f}% "
            f"{os_['M5a_Hybrid_Ridge_2p']['pin_rms_pct']:6.2f}% "
            f"{os_['M5c_Hybrid_GNN_2p']['pin_rms_pct']:6.2f}% "
            f"{os_['M5c_Hybrid_GNN_aff']['pin_rms_pct']:6.2f}%"
        )

    gs = summary["eval4_ood_transfer"]["group_summary"]
    print("\n[EVAL 4 GROUP AVERAGES (1-Shot Mean Pin RMS%)]")
    for gname in ("test_B_all9", "test_B_host6", "test_B_gd3", "test_C_alt2", "all_11_ood"):
        d = gs[gname]["one_shot_mean_pin_rms_pct"]
        print(
            f"  {gname:14s}: GBDT={d['M2a_Pure_GBDT_scale']:.2f}% | MLP={d['M2b_Pure_MLP_scale']:.2f}% | "
            f"GNN={d['M3_Pure_GNN_scale']:.2f}% | GP={d['M4_Pure_GP_scale']:.2f}% | "
            f"Phys(2p)={d['M1_Physics_2p']:.2f}% | Hyb-Ridge={d['M5a_Hybrid_Ridge_2p']:.2f}% | "
            f"Hyb-GBDT={d['M5b_Hybrid_GBDT_2p']:.2f}% | Hyb-GNN={d['M5c_Hybrid_GNN_2p']:.2f}%"
        )
    print("=" * 98)


# =============================================================================
# Main Entrypoint
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3B Physics vs Pure ML/GNN/GP vs Hybrid Benchmarks.")
    parser.add_argument(
        "--compiled",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/results/stage3b_benchmark_summary.json",
    )
    parser.add_argument(
        "--fig-dir",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/figures/stage3b",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Reload existing summary JSON and regenerate figures only.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "part1", "part2", "figures"],
        help="Execution stage: all (default), part1 (Eval1+2+4), part2 (Eval3+figures), or figures.",
    )
    args = parser.parse_args()

    if args.figures_only or args.stage == "figures":
        with open(args.summary_out, "r", encoding="utf-8") as f:
            summary = json.load(f)
        figs = generate_all_figures(summary, args.fig_dir)
        print("Regenerated figures:", figs)
        return 0

    t_total = time.perf_counter()
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    print(f"Loading compiled dataset: {args.compiled}")
    with open(args.compiled, "r", encoding="utf-8") as f:
        ds = json.load(f)

    t0 = time.perf_counter()
    kernels_by_clean: Dict[str, np.ndarray] = {}
    clean_metas: Dict[str, dict] = {}
    k0_mc_by_clean: Dict[str, float] = {}
    w_by_clean: Dict[str, float] = {}

    for cid, cr in ds["clean_runs"].items():
        H_full, meta = build_full_264_kernel(cr["two_group_constants"])
        kernels_by_clean[cid] = H_full
        clean_metas[cid] = meta
        k0_mc_by_clean[cid] = float(cr["k_inf"])
        w_by_clean[cid] = float(meta["w_2g"])

    all_runs = [prepare_run(r, kernels_by_clean) for r in ds["runs"]]
    train_cv = [r for r in all_runs if r["split"] == "train_cv"]
    test_a = [r for r in all_runs if r["split"] == "test_extrap_A"]
    print(f"Prepared {len(all_runs)} runs ({len(train_cv)} train_cv, {len(test_a)} test_A) in {time.perf_counter() - t0:.2f} s")

    os.makedirs(os.path.dirname(os.path.abspath(args.summary_out)), exist_ok=True)

    if args.stage in ("all", "part1"):
        print("Running Eval 1 (5-fold CV on train_cv)...")
        eval1 = run_eval1_5fold_cv(train_cv, k0_mc_by_clean, w_by_clean)
        print(f"  Eval 1 complete in {eval1['wall_time_s']:.1f} s")

        print("Fitting full train_cv models (200 runs, zero test leakage)...")
        fitted = fit_full_train_models(train_cv)
        print(f"  Full fit complete in {fitted['wall_time_s']:.1f} s (s0={fitted['s0_nom']:.6f}, lam={fitted['lam_nom']:.4f})")

        print("Running Eval 2 (Test A zero-refit extrapolation)...")
        eval2 = run_eval2_test_a(test_a, fitted, k0_mc_by_clean, w_by_clean)

        print("Running Eval 4 (OOD regime transfer across all 11 regimes B01-B11)...")
        eval4 = run_eval4_ood_transfer(all_runs, fitted, clean_metas, k0_mc_by_clean, w_by_clean)

        summary = {
            "schema_version": "stage3b_benchmark_v1",
            "seeds": SEEDS_3,
            "mc_noise_floor_pin_rms_pct": MC_NOISE_FLOOR_PCT,
            "mc_noise_floor_k_rms_pcm": MC_K_NOISE_PCM,
            "full_train_physics_params": {
                "s0": round(fitted["s0_nom"], 6),
                "lambda": round(fitted["lam_nom"], 5),
            },
            "eval1_5fold_cv": eval1,
            "eval2_test_a": eval2,
            "eval4_ood_transfer": eval4,
            "part1_wall_time_s": round(time.perf_counter() - t_total, 2),
        }
        with open(args.summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if args.stage == "part1":
            print(f"Part 1 saved to {args.summary_out} in {summary['part1_wall_time_s']:.1f} s")
            return 0
    else:
        with open(args.summary_out, "r", encoding="utf-8") as f:
            summary = json.load(f)
        eval2 = summary["eval2_test_a"]

    print("Running Eval 3 (Sample efficiency curve n in {1,3,10,25,50,100,200})...")
    eval3 = run_eval3_sample_efficiency(train_cv, test_a, eval2["models"], k0_mc_by_clean, w_by_clean)
    print(f"  Eval 3 complete in {eval3['wall_time_s']:.1f} s")

    summary["eval3_sample_efficiency"] = eval3
    summary["total_wall_time_s"] = round(
        summary.get("part1_wall_time_s", 0.0) + eval3["wall_time_s"], 2
    )

    print("Generating publication figures (SVG + 300 DPI PNG)...")
    fig_paths = generate_all_figures(summary, args.fig_dir)
    summary["figures"] = fig_paths
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_summary_tables(summary)
    print(f"\nSaved summary JSON: {args.summary_out}")
    print(f"Saved figures dir : {args.fig_dir}")
    print(f"Total runtime     : {summary['total_wall_time_s']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
