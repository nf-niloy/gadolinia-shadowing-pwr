#!/usr/bin/env python3
"""
Revision Step 2: 13 Targeted OpenMC Verification Runs (M4 & M6).

Reuses the exact Stage 2 OpenMC builder (scripts/run_stage2.py) and identical
physics settings (20,000 particles/batch, 30 inactive, 100 active = 2M active
histories/run; ENDF/B-VIII.0; 900 K fissile / 600 K mod+clad+non-fissile B4C;
c_H_in_H2O; exact VERA 17x17 PWR geometry and tallies).

13 Verification Runs (saved atomically with skip-if-exists resume safety to
/content/drive/MyDrive/gd_shadowing/dataset/revision_step2/):

  Part A — M4 Screening Extremes & Top-End Discrimination (6 Nominal 8% Gd, N=16):
    V01_screen_top1_D4       : Rank #1 overall (= Best D4, pred dk=20,233.5 pcm)
    V02_screen_top2_D4       : Rank #2 overall (D4)
    V03_screen_top3_D4       : Rank #3 overall (D4)
    V04_screen_best_nonD4    : Best unconstrained (non-D4) in 10k screening pool
    V05_screen_worst_D4      : Worst D4 layout (pred dk=10,480.3 pcm)
    V06_screen_worst_cluster : Worst overall 4x4 corner cluster (pred dk=7,432.2 pcm)

  Part B — M6 Causal Fissile-10B Control & Second Non-Fissile B4C Loading (7 runs):
    B1: Causal Fissile UO2 (4.5 wt%) + exact B11 B4C/10B atom density at 900 K:
      V07_fissileB10_n02_touch
      V08_fissileB10_n12_anchor
      V09_fissileB10_n24_sym
      V10_fissileB10_n24_clus
    B2: Non-Fissile Al2O3 + 5.0 wt% B4C at 600 K:
      V11_b4c5pct_n12_anchor
      V12_b4c5pct_n24_sym
      V13_b4c5pct_n24_clus

Outputs:
  - /content/drive/MyDrive/gd_shadowing/dataset/revision_step2/<run_id>.json (13 files)
  - results/revision_step2_openmc_verify.json (complete Part A & B metrics)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmc
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import j1
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_stage2 as s2

# =============================================================================
# Constants & Locked Reference Parameters (Zero-Leakage Parity with Stages 3A-3C)
# =============================================================================
PIN_PITCH_CM = s2.PIN_PITCH_CM
ASSY_PITCH_CM = s2.ASSY_PITCH_CM
R_FUEL_CM = s2.R_FUEL_CM
GUIDE_TUBE_POSITIONS = s2.GUIDE_TUBE_POSITIONS
GT_SET = s2.GT_SET
FUEL_PINS = [(r, c) for r in range(17) for c in range(17) if (r, c) not in GT_SET]
PIN_TO_IDX = {rc: idx for idx, rc in enumerate(FUEL_PINS)}

SEEDS_3 = [42, 102, 202]
SCREENING_POOL_SEED = 20260430

# Locked Step 1 affine laws: lambda = a + b * (1 - f_epi)^2
AFFINE_11_FISSILE = {"a": 0.29017, "b": 0.60024, "in_rmse": 0.01983, "loro_rmse": 0.02511}
AFFINE_10_GD = {"a": 0.23907, "b": 0.66789, "in_rmse": 0.01906, "loro_rmse": 0.02316}

# Register causal fissile UO2+B4C absorber nuclides identically to B11
s2.ABSORBER_NUCLIDES["UO2_B4C_fissile"] = ["B10", "B11"]

# Stage 2 identical transport parameters
STAGE2_PARTICLES = 20000
STAGE2_INACTIVE = 30
STAGE2_ACTIVE = 100
STEP2_SEED_BASE = 20261
STEP2_SEED_STEP = 17


# =============================================================================
# Pure-NumPy Two-Group Kernel & Screening Surrogates (Exact Stage 3B/3C Parity)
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
    w2 = (nsf2 * sr1 + nsf1 * s21) / delta0
    w1 = k0_2g  # Exact 2x2 flat-mode fast/epithermal worth
    g00 = sr1 / delta0
    phi2_total_2g = s12 / delta0
    return {
        "delta0": delta0,
        "k0_2g": k0_2g,
        "w": w2,
        "w1": w1,
        "w2": w2,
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

    coords = np.array([s2.pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)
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
        "w_2g": float(derived["w2"]),
        "w1_2g": float(derived["w1"]),
        "w2_2g": float(derived["w2"]),
        "bar_phi_2": float(bar_phi_2),
        "c_self": float(c_self),
    }
    return H_full, meta


def predict_physics_absorption(p: np.ndarray, H: np.ndarray, s0: float, lam: float) -> np.ndarray:
    s = s0 * p
    A_mat = np.eye(len(p)) + lam * (s[:, None] * H)
    return np.linalg.solve(A_mat, s)


def fit_physics_parameters_with_se(run_objs: Sequence[dict]) -> dict:
    """Fit (s0, lambda) and return Gauss-Newton + layout-clustered SEs and baselines."""
    ratios = np.concatenate([r["a_tot"] / r["p_clean"] for r in run_objs])
    s0_init = float(np.median(ratios)) * 1.15

    best_opt = None
    for lam0 in (0.3, 0.7, 1.0):
        def res_both(x: np.ndarray) -> np.ndarray:
            s0, lam = float(x[0]), float(x[1])
            return np.concatenate([
                (predict_physics_absorption(r["p_clean"], r["H"], s0, lam) - r["a_tot"]) / r["a_tot"]
                for r in run_objs
            ])

        opt = least_squares(res_both, x0=[s0_init, lam0], bounds=([1e-6, 0.0], [1.0, 3.0]))
        if best_opt is None or float(opt.cost) < float(best_opt.cost):
            best_opt = opt

    assert best_opt is not None
    s0_hat, lam_hat = float(best_opt.x[0]), float(best_opt.x[1])
    res = best_opt.fun
    J = best_opt.jac
    n_pins = int(len(res))
    n_runs = int(len(run_objs))
    dof = max(n_pins - 2, 1)
    s2_var = float(np.sum(res ** 2) / dof)

    jtj_inv = np.linalg.inv(J.T @ J)
    cov_gn = s2_var * jtj_inv
    se_s0_gn = float(math.sqrt(max(cov_gn[0, 0], 0.0)))
    se_lam_gn = float(math.sqrt(max(cov_gn[1, 1], 0.0)))
    corr_gn = float(cov_gn[0, 1] / max(se_s0_gn * se_lam_gn, 1e-18))

    # Layout-clustered sandwich SE
    meat = np.zeros((2, 2), dtype=float)
    offset = 0
    for r in run_objs:
        m = r["n_pins"]
        u_g = J[offset:offset + m].T @ res[offset:offset + m]
        meat += np.outer(u_g, u_g)
        offset += m
    if n_runs > 1:
        scale_g = (n_runs / (n_runs - 1.0)) * ((n_pins - 1.0) / dof)
        cov_cl = scale_g * (jtj_inv @ meat @ jtj_inv)
        se_s0_cl = float(math.sqrt(max(cov_cl[0, 0], 0.0)))
        se_lam_cl = float(math.sqrt(max(cov_cl[1, 1], 0.0)))
        corr_cl = float(cov_cl[0, 1] / max(se_s0_cl * se_lam_cl, 1e-18))
    else:
        se_s0_cl, se_lam_cl, corr_cl = se_s0_gn, se_lam_gn, corr_gn

    # Baselines: lambda=1 (fit s0 only) and independent (lambda=0, fit s0 only)
    def fit_s0_only(lam_fixed: float) -> Tuple[float, float]:
        def rf(x: np.ndarray) -> np.ndarray:
            s0 = float(x[0])
            return np.concatenate([
                (predict_physics_absorption(r["p_clean"], r["H"], s0, lam_fixed) - r["a_tot"]) / r["a_tot"]
                for r in run_objs
            ])
        o = least_squares(rf, x0=[s0_init], bounds=([1e-6], [1.0]))
        return float(o.x[0]), float(np.sqrt(np.mean(o.fun ** 2)) * 100.0)

    s0_lam1, rms_lam1 = fit_s0_only(1.0)
    s0_indep, rms_indep = fit_s0_only(0.0)

    return {
        "n_runs": n_runs,
        "n_pins": n_pins,
        "s0": s0_hat,
        "lambda": lam_hat,
        "pin_rms_pct": float(np.sqrt(np.mean(res ** 2)) * 100.0),
        "lam1_s0": s0_lam1,
        "lam1_pin_rms_pct": rms_lam1,
        "indep_s0": s0_indep,
        "indep_pin_rms_pct": rms_indep,
        "improvement_vs_lam1": float(rms_lam1 / max(float(np.sqrt(np.mean(res ** 2)) * 100.0), 1e-9)),
        "se_s0_gn": se_s0_gn,
        "se_lam_gn": se_lam_gn,
        "corr_s0_lam_gn": corr_gn,
        "se_s0_cluster": se_s0_cl,
        "se_lam_cluster": se_lam_cl,
        "corr_s0_lam_cluster": corr_cl,
    }


def reflective_pairwise_distances_cm(xy: np.ndarray, L: float = ASSY_PITCH_CM) -> np.ndarray:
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
    d = np.hypot(np.min(dx_candidates, axis=0), np.min(dy_candidates, axis=0))
    np.fill_diagonal(d, 0.0)
    return d


def build_264_lookup_tables(clean_nominal: dict, H_nom: np.ndarray) -> dict:
    n_tot = len(FUEL_PINS)
    rc = np.array(FUEL_PINS, dtype=float)
    xy = np.array([s2.pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)

    p_clean_264 = np.zeros(n_tot, dtype=float)
    for row, col, pnorm, _, _ in clean_nominal["clean_pin_powers"]:
        p_clean_264[PIN_TO_IDX[(int(row), int(col))]] = float(pnorm)
    assert np.all(p_clean_264 > 0.0)

    n_ortho_gt = np.zeros(n_tot, dtype=float)
    n_moore_gt = np.zeros(n_tot, dtype=float)
    min_gt_dist = np.zeros(n_tot, dtype=float)
    for idx, (r, c) in enumerate(FUEL_PINS):
        n_ortho_gt[idx] = sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if abs(r - gr) + abs(c - gc) == 1)
        n_moore_gt[idx] = sum(1 for gr, gc in GUIDE_TUBE_POSITIONS if max(abs(r - gr), abs(c - gc)) == 1)
        min_gt_dist[idx] = round(min(math.hypot(r - gr, c - gc) for gr, gc in GUIDE_TUBE_POSITIONS), 4)

    adj_ortho_gt = (n_ortho_gt > 0).astype(float)
    adj_moore_gt = (n_moore_gt > 0).astype(float)
    adj_diag_only_gt = np.clip(adj_moore_gt - adj_ortho_gt, 0.0, 1.0)

    L = ASSY_PITCH_CM
    dx_edge = np.minimum(xy[:, 0], L - xy[:, 0])
    dy_edge = np.minimum(xy[:, 1], L - xy[:, 1])
    dist_edge_norm = np.minimum(dx_edge, dy_edge) / (0.5 * L)

    dr = np.abs(rc[:, 0:1] - rc[None, :, 0])
    dc = np.abs(rc[:, 1:2] - rc[None, :, 1])
    d_pitch = np.hypot(dr, dc)
    d_refl = reflective_pairwise_distances_cm(xy, L)

    H_off_nom = H_nom.copy()
    np.fill_diagonal(H_off_nom, 0.0)

    return {
        "p_clean_264": p_clean_264,
        "H_nom": H_nom,
        "H_off_nom": H_off_nom,
        "adj_ortho_gt": adj_ortho_gt,
        "adj_diag_only_gt": adj_diag_only_gt,
        "adj_moore_gt": adj_moore_gt,
        "n_ortho_gt": n_ortho_gt,
        "n_moore_gt": n_moore_gt,
        "min_gt_dist": min_gt_dist,
        "dist_edge_norm": dist_edge_norm,
        "is_touch": ((dr + dc) == 1).astype(float),
        "is_moore": (np.maximum(dr, dc) == 1).astype(float),
        "is_r2": ((d_pitch > 0.0) & (d_pitch <= 2.5)).astype(float),
        "d_refl": d_refl,
    }


def eval_batch_physics_and_hybrid_features(
    layouts_idx: np.ndarray,
    lookup: dict,
    s0: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Stage 3C vectorized physics solve + 16-feature local hybrid extraction."""
    M, N = layouts_idx.shape
    p = lookup["p_clean_264"][layouts_idx]
    H_sub = lookup["H_nom"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
    s = s0 * p
    A_mat = np.eye(N, dtype=float)[None, :, :] + lam * (s[:, :, None] * H_sub)
    a_phys = np.linalg.solve(A_mat, s[:, :, None])[..., 0]

    shadow_ratio = np.clip(a_phys / np.maximum(s, 1e-12), 0.05, 1.25)
    shadow_dep = 1.0 - shadow_ratio

    H_off = lookup["H_off_nom"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
    shad_mat = np.maximum(lam * H_off * a_phys[:, None, :], 0.0)
    total_shad = np.sum(shad_mat, axis=2)

    is_r2_sub = lookup["is_r2"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
    local_shad = np.sum(shad_mat * is_r2_sub, axis=2)
    local_shad_frac = local_shad / (total_shad + 0.05)

    is_touch_sub = lookup["is_touch"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
    is_moore_sub = lookup["is_moore"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
    n_touch_abs = np.sum(is_touch_sub, axis=2)
    n_moore_abs = np.sum(is_moore_sub, axis=2)
    n_r2_abs = np.sum(is_r2_sub, axis=2)

    adj_ortho_gt = lookup["adj_ortho_gt"][layouts_idx]
    adj_diag_only_gt = lookup["adj_diag_only_gt"][layouts_idx]
    n_ortho_gt = lookup["n_ortho_gt"][layouts_idx]
    n_moore_gt = lookup["n_moore_gt"][layouts_idx]
    min_gt_dist = lookup["min_gt_dist"][layouts_idx]
    dist_edge_norm = lookup["dist_edge_norm"][layouts_idx]

    X_hyb = np.stack([
        adj_ortho_gt, adj_diag_only_gt, n_ortho_gt, n_moore_gt, min_gt_dist,
        n_touch_abs, n_moore_abs, n_r2_abs, shadow_ratio, shadow_dep,
        local_shad, local_shad_frac, dist_edge_norm,
        adj_ortho_gt * shadow_dep, adj_diag_only_gt * shadow_dep, n_touch_abs * shadow_dep,
    ], axis=-1).reshape(M * N, 16)
    return a_phys, X_hyb


def build_single_run_hybrid_features(
    idxs: np.ndarray,
    lookup: dict,
    s0: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    a_phys_2d, X_hyb = eval_batch_physics_and_hybrid_features(idxs[None, :], lookup, s0, lam)
    return a_phys_2d[0], X_hyb


def generate_exhaustive_d4_n16_layouts() -> List[Tuple[int, ...]]:
    def d4_orbit(r: int, c: int) -> Tuple[int, ...]:
        pts = {
            (r, c), (c, r),
            (r, 16 - c), (16 - c, r),
            (16 - r, c), (c, 16 - r),
            (16 - r, 16 - c), (16 - c, 16 - r),
        }
        return tuple(sorted(PIN_TO_IDX[p] for p in pts))

    seen_orbits = set()
    orbits_8, orbits_4 = [], []
    for r, c in FUEL_PINS:
        orb = d4_orbit(r, c)
        if orb in seen_orbits:
            continue
        seen_orbits.add(orb)
        (orbits_8 if len(orb) == 8 else orbits_4).append(orb)

    assert len(orbits_8) == 27 and len(orbits_4) == 12
    layouts: List[Tuple[int, ...]] = []
    for o1, o2 in itertools.combinations(orbits_8, 2):
        layouts.append(tuple(sorted(o1 + o2)))
    for o8 in orbits_8:
        for o4a, o4b in itertools.combinations(orbits_4, 2):
            layouts.append(tuple(sorted(o8 + o4a + o4b)))
    for comb in itertools.combinations(orbits_4, 4):
        layouts.append(tuple(sorted(comb[0] + comb[1] + comb[2] + comb[3])))
    assert len(layouts) == 2628 and len(set(layouts)) == 2628
    return layouts


def generate_10k_n16_candidates(lookup: dict, seed: int = SCREENING_POOL_SEED) -> Tuple[np.ndarray, List[str]]:
    """Verbatim Stage 3C 10,000-layout N=16 candidate pool."""
    rng = np.random.default_rng(seed)
    d4_layouts = generate_exhaustive_d4_n16_layouts()
    seen = set(d4_layouts)
    all_layouts: List[Tuple[int, ...]] = list(d4_layouts)
    categories: List[str] = ["octant_symmetric"] * len(d4_layouts)

    n_fuel = len(FUEL_PINS)
    d_refl = lookup["d_refl"]
    moore_nbrs = [np.where(lookup["is_moore"][i] > 0.5)[0].tolist() for i in range(n_fuel)]
    touch_nbrs = [np.where(lookup["is_touch"][i] > 0.5)[0].tolist() for i in range(n_fuel)]

    n_clus = 0
    while n_clus < 1000:
        n_seeds = 1 if rng.random() < 0.7 else 2
        chosen = list(rng.choice(n_fuel, size=n_seeds, replace=False).tolist())
        chosen_set = set(chosen)
        nbr_map = touch_nbrs if rng.random() < 0.65 else moore_nbrs
        while len(chosen) < 16:
            frontier = {v for u in chosen for v in nbr_map[u] if v not in chosen_set}
            if not frontier:
                frontier = {v for u in chosen for v in moore_nbrs[u] if v not in chosen_set}
            if frontier:
                f_list = list(frontier)
                cand = f_list[int(rng.integers(0, len(f_list)))]
            else:
                cand = int(rng.integers(0, n_fuel))
                while cand in chosen_set:
                    cand = int(rng.integers(0, n_fuel))
            chosen.append(cand)
            chosen_set.add(cand)
        key = tuple(sorted(chosen))
        if key not in seen:
            seen.add(key)
            all_layouts.append(key)
            categories.append("unconstrained_clustered")
            n_clus += 1

    n_disp = 0
    while n_disp < 1000:
        first = int(rng.integers(0, n_fuel))
        chosen = [first]
        min_d = d_refl[first].copy()
        min_d[first] = -1.0
        top_k = int(rng.choice([1, 2, 3, 5, 8]))
        while len(chosen) < 16:
            if top_k == 1:
                nxt = int(np.argmax(min_d))
            else:
                top_idxs = np.argpartition(min_d, -top_k)[-top_k:]
                nxt = int(top_idxs[int(rng.integers(0, len(top_idxs)))])
            chosen.append(nxt)
            min_d = np.minimum(min_d, d_refl[nxt])
            min_d[nxt] = -1.0
        key = tuple(sorted(chosen))
        if key not in seen:
            seen.add(key)
            all_layouts.append(key)
            categories.append("unconstrained_dispersed")
            n_disp += 1

    while len(all_layouts) < 10000:
        key = tuple(sorted(rng.choice(n_fuel, size=16, replace=False).tolist()))
        if key not in seen:
            seen.add(key)
            all_layouts.append(key)
            categories.append("unconstrained_random")

    return np.asarray(all_layouts, dtype=np.int32), categories


def fit_locked_nominal_models(ds: dict) -> dict:
    """Fit exact Stage 3B/3C Physics, Hybrid-GBDT (3 seeds), and Hybrid-Ridge strictly on train_cv."""
    clean_runs = ds["clean_runs"]
    clean_nom = clean_runs["A0_clean_nominal"] if isinstance(clean_runs, dict) else next(
        c for c in clean_runs if c["run_id"] == "A0_clean_nominal"
    )
    H_nom, meta_nom = build_full_264_kernel(clean_nom["two_group_constants"])
    lookup = build_264_lookup_tables(clean_nom, H_nom)
    k0_nom = float(clean_nom["k_inf"])
    k0_nom_std = float(clean_nom["k_inf_std"])
    w_nom = float(meta_nom["w_2g"])
    w1_nom = float(meta_nom["w1_2g"])

    train_cv_raw = [r for r in ds["runs"] if r["split"] == "train_cv"]
    assert len(train_cv_raw) == 200

    train_objs = []
    for r in train_cv_raw:
        pins = r["absorber_pins"]
        idxs = np.array([PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in pins], dtype=int)
        train_objs.append({
            "run_id": r["run_id"],
            "n_pins": len(pins),
            "idxs": idxs,
            "p_clean": np.array([float(p["clean_power_norm"]) for p in pins], dtype=float),
            "a_tot": np.array([float(p["abs_total"]) for p in pins], dtype=float),
            "H": H_nom[np.ix_(idxs, idxs)],
        })

    phys_fit = fit_physics_parameters_with_se(train_objs)
    s0_nom = float(phys_fit["s0"])
    lam_nom = float(phys_fit["lambda"])
    assert abs(s0_nom - 0.007250) < 1e-5 and abs(lam_nom - 0.70967) < 1e-4, (
        f"Nominal physics parity mismatch: s0={s0_nom}, lam={lam_nom}"
    )

    X_list, r_list, w_list = [], [], []
    for ro in train_objs:
        a_phys, x_tab = build_single_run_hybrid_features(ro["idxs"], lookup, s0_nom, lam_nom)
        X_list.append(x_tab)
        r_list.append((ro["a_tot"] - a_phys) / a_phys)
        w_list.append((a_phys / ro["a_tot"]) ** 2)
    X_tr = np.vstack(X_list)
    y_tr = np.concatenate(r_list)
    w_tr = np.concatenate(w_list)

    # Exact Stage 3B/3C Hybrid-GBDT (3 seeds)
    gbdt_models = []
    for seed in SEEDS_3:
        m = GradientBoostingRegressor(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=seed,
        )
        m.fit(X_tr, y_tr, sample_weight=w_tr)
        gbdt_models.append(m)

    # Exact Stage 3B/3C Hybrid-Ridge
    ridge_scaler = StandardScaler()
    X_tr_s = ridge_scaler.fit_transform(X_tr)
    ridge_model = RidgeCV(alphas=np.logspace(0.0, 3.5, 16))
    ridge_model.fit(X_tr_s, y_tr, sample_weight=w_tr)

    return {
        "clean_nom": clean_nom,
        "H_nom": H_nom,
        "meta_nom": meta_nom,
        "lookup": lookup,
        "k0_nom": k0_nom,
        "k0_nom_std": k0_nom_std,
        "w_nom": w_nom,
        "w1_nom": w1_nom,
        "s0_nom": s0_nom,
        "lam_nom": lam_nom,
        "gbdt_models": gbdt_models,
        "ridge_scaler": ridge_scaler,
        "ridge_model": ridge_model,
    }


def predict_hybrid_gbdt_for_idxs(
    idxs: np.ndarray,
    ctx: dict,
    s0: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (a_phys, a_hyb_gbdt_3seed, a_hyb_ridge) for a single layout."""
    a_phys, X_hyb = build_single_run_hybrid_features(idxs, ctx["lookup"], s0, lam)
    r_gbdt = np.mean([np.clip(m.predict(X_hyb), -0.35, 0.35) for m in ctx["gbdt_models"]], axis=0)
    a_gbdt = a_phys * (1.0 + r_gbdt)
    r_ridge = np.clip(ctx["ridge_model"].predict(ctx["ridge_scaler"].transform(X_hyb)), -0.35, 0.35)
    a_ridge = a_phys * (1.0 + r_ridge)
    return a_phys, a_gbdt, a_ridge


# =============================================================================
# Causal Fissile-10B Material Construction & Exact Stage 2 Model Builder
# =============================================================================
def _extract_atom_densities(mat: openmc.Material) -> Dict[str, float]:
    raw = mat.get_nuclide_atom_densities()
    out: Dict[str, float] = {}
    for nuc, val in raw.items():
        if isinstance(val, (tuple, list)):
            out[str(nuc)] = float(val[1])
        else:
            out[str(nuc)] = float(val)
    return out


_ORIG_S2_BUILD_MATERIALS = s2.build_materials


def build_materials_step2(cond: dict, has_absorber: bool) -> Dict[str, openmc.Material]:
    """
    Use run_stage2.build_materials verbatim for Gd2O3 and Al2O3_B4C;
    for UO2_B4C_fissile, construct fissile 4.5 wt% UO2 (900 K, 10.257 g/cm^3)
    doped with the EXACT B and C nuclide atom densities of B11 (Al2O3 + 2 wt% B4C, 3.70 g/cm^3).
    """
    if not has_absorber or str(cond["absorber_type"]) != "UO2_B4C_fissile":
        return _ORIG_S2_BUILD_MATERIALS(cond, has_absorber=has_absorber)

    # 1. Build exact nominal host materials (UO2 4.5 wt% 10.257 g/cm^3 @ 900 K, gap, clad, water)
    mats = _ORIG_S2_BUILD_MATERIALS(cond, has_absorber=False)
    uo2 = mats["fuel_uo2"]
    nd_uo2 = _extract_atom_densities(uo2)

    # 2. Build exact B11 reference material (Al2O3 + 2.0 wt% B4C @ 3.70 g/cm^3) to extract B/C atom densities
    b11_ref_cond = dict(cond)
    b11_ref_cond["absorber_type"] = "Al2O3_B4C"
    b11_ref_cond["absorber_wt_pct"] = 2.0
    b11_ref_cond["t_absorber_K"] = 600.0
    b11_mat = _ORIG_S2_BUILD_MATERIALS(b11_ref_cond, has_absorber=True)["absorber_pin"]
    nd_b11 = _extract_atom_densities(b11_mat)

    bc_densities = {
        nuc: val for nuc, val in nd_b11.items()
        if nuc.startswith("B") or nuc.startswith("C")
    }
    assert "B10" in bc_densities and "B11" in bc_densities and bc_densities["B10"] > 0.0, (
        f"Missing B10/B11 in B11 reference: {bc_densities}"
    )

    combined: Dict[str, float] = {}
    for nuc, val in nd_uo2.items():
        combined[nuc] = combined.get(nuc, 0.0) + val
    for nuc, val in bc_densities.items():
        combined[nuc] = combined.get(nuc, 0.0) + val

    tot_nd = float(sum(combined.values()))
    t_abs = float(cond.get("t_absorber_K", cond["t_fuel_K"]))
    fiss_b10 = openmc.Material(name=f"UO2_4.5pct_matchedB10_{int(t_abs)}K")
    fiss_b10.set_density("atom/b-cm", tot_nd)
    for nuc, val in sorted(combined.items()):
        fiss_b10.add_nuclide(nuc, val / tot_nd, "ao")
    fiss_b10.temperature = t_abs

    # Strict parity assertions against B11 B10/B11 and nominal UO2 U235/U238
    nd_check = _extract_atom_densities(fiss_b10)
    for nuc in ("B10", "B11"):
        rel_err = abs(nd_check[nuc] - nd_b11[nuc]) / nd_b11[nuc]
        assert rel_err < 1e-12, f"{nuc} atom-density mismatch: {rel_err}"
    for nuc in ("U235", "U238"):
        rel_err = abs(nd_check[nuc] - nd_uo2[nuc]) / nd_uo2[nuc]
        assert rel_err < 1e-12, f"{nuc} atom-density mismatch: {rel_err}"

    mats["absorber_pin"] = fiss_b10
    return mats


def audit_part_b_material_densities(nom_cond: dict, b11_cond: dict, b4c5_cond: dict, fiss_b10_cond: dict) -> dict:
    """Record exact OpenMC nuclide atom densities and mass densities for Part B audit."""
    openmc.reset_auto_ids()
    m_uo2 = build_materials_step2(nom_cond, has_absorber=False)["fuel_uo2"]
    m_b11 = build_materials_step2(b11_cond, has_absorber=True)["absorber_pin"]
    m_b4c5 = build_materials_step2(b4c5_cond, has_absorber=True)["absorber_pin"]
    m_fb10 = build_materials_step2(fiss_b10_cond, has_absorber=True)["absorber_pin"]

    def summarize_mat(m: openmc.Material) -> dict:
        nd = _extract_atom_densities(m)
        return {
            "name": m.name,
            "temperature_K": float(m.temperature),
            "mass_density_g_cm3": round(float(m.get_mass_density()), 5),
            "atom_densities_atom_b_cm": {k: float(f"{v:.8e}") for k, v in sorted(nd.items())},
        }

    s_b11 = summarize_mat(m_b11)
    s_fb10 = summarize_mat(m_fb10)
    s_b4c5 = summarize_mat(m_b4c5)
    s_uo2 = summarize_mat(m_uo2)

    b10_b11 = _extract_atom_densities(m_b11)["B10"]
    b10_fb10 = _extract_atom_densities(m_fb10)["B10"]
    b10_b4c5 = _extract_atom_densities(m_b4c5)["B10"]
    u235_uo2 = _extract_atom_densities(m_uo2)["U235"]
    u235_fb10 = _extract_atom_densities(m_fb10)["U235"]

    return {
        "nominal_uo2": s_uo2,
        "B11_Al2O3_2wtB4C": s_b11,
        "B1_UO2_matchedB10_fissile": s_fb10,
        "B2_Al2O3_5wtB4C_nonfissile": s_b4c5,
        "parity_checks": {
            "B10_rel_diff_fissile_vs_B11": float(abs(b10_fb10 - b10_b11) / b10_b11),
            "U235_rel_diff_fissile_vs_UO2": float(abs(u235_fb10 - u235_uo2) / u235_uo2),
            "B10_ratio_5wt_vs_2wt": float(b10_b4c5 / b10_b11),
        },
    }


def build_model_step2(
    cond: dict,
    abs_positions: Sequence[Tuple[int, int]],
    particles: int,
    inactive: int,
    active: int,
    seed: int,
) -> Tuple[openmc.Model, dict]:
    """Call run_stage2.build_model verbatim, substituting only build_materials_step2."""
    orig_bm = s2.build_materials
    s2.build_materials = build_materials_step2
    try:
        return s2.build_model(
            cond=cond,
            abs_positions=abs_positions,
            particles=particles,
            inactive=inactive,
            active=active,
            seed=seed,
            include_mgxs=False,
        )
    finally:
        s2.build_materials = orig_bm


def run_single_verification(
    spec: dict,
    out_dir: str,
    work_root: str,
    threads: Optional[int],
    xs_xml: str,
    force: bool = False,
) -> dict:
    """Execute one verification run via exact Stage 2 builder with atomic JSON checkpoint + [SKIP]."""
    run_id = spec["run_id"]
    cond = spec["condition"]
    abs_positions = [(int(p[0]), int(p[1])) for p in spec["pins"]]
    s2.validate_layout(run_id, abs_positions)

    particles = int(spec["particles"])
    inactive = int(spec["inactive"])
    active = int(spec["active"])
    active_histories = particles * active
    seed = int(spec["seed"])

    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"{run_id}.json")

    if not force and os.path.isfile(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if (
                existing.get("run_id") == run_id
                and int(existing.get("active_histories", -1)) == active_histories
                and int(existing.get("seed", -1)) == seed
                and int(existing.get("n_pins", -1)) == len(abs_positions)
                and existing.get("pins") == [[r, c] for r, c in abs_positions]
            ):
                print(
                    f"[SKIP] {run_id:<28} | k_inf={existing['k_inf']:.5f} +/- {existing['k_inf_std']*1e5:4.1f} pcm | "
                    f"sum_a={existing['sum_absorber_absorption']:.5f} | f_epi={existing['epithermal_fraction_f']:.4f} | cached"
                )
                return existing
        except Exception:
            pass

    work_dir = os.path.join(work_root, run_id)
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    os.environ["OPENMC_CROSS_SECTIONS"] = xs_xml
    model, handles = build_model_step2(
        cond=cond,
        abs_positions=abs_positions,
        particles=particles,
        inactive=inactive,
        active=active,
        seed=seed,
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
        fiss_mean, fiss_std = s2.extract_pin_mesh_2d(t_fiss, pin_mesh, score_index=0)
        kfiss_mean, _ = s2.extract_pin_mesh_2d(t_fiss, pin_mesh, score_index=1)

        abs_set = set(abs_positions)
        abs_is_fissile = bool(cond.get("absorber_is_fissile", True))
        fissile_mask = np.ones((17, 17), dtype=bool)
        for gr, gc in GT_SET:
            fissile_mask[gr, gc] = False
        if not abs_is_fissile:
            for ar, ac in abs_set:
                fissile_mask[ar, ac] = False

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
                    x_cm, y_cm = s2.pin_rc_to_box_xy(r, c)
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

        t_nuc = sp.get_tally(name="absorber_pin_absorption")
        t_mat = sp.get_tally(name="absorber_pin_mat_absorption")
        abs_records, f_epi = s2.extract_absorber_pin_absorption(
            t_nuc, t_mat, pin_mesh, abs_positions, len(handles["absorber_nuclides"])
        )
        sum_a = sum(p["abs_total"] for p in abs_records)

    result = {
        "schema_version": "revision_step2_v1",
        "run_id": run_id,
        "part": spec["part"],
        "role": spec["role"],
        "condition": cond,
        "clean_ref": "A0_clean_nominal",
        "n_pins": len(abs_positions),
        "pins": [[r, c] for r, c in abs_positions],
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
        "absorber_nuclides": handles["absorber_nuclides"],
        "absorber_pins": abs_records,
        "sum_absorber_absorption": float(sum_a),
        "epithermal_fraction_f": float(f_epi),
        "pin_powers": pin_powers,
    }

    tmp_json = out_json + ".tmp"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp_json, out_json)
    shutil.rmtree(work_dir, ignore_errors=True)

    print(
        f"[DONE] {run_id:<28} | k_inf={k_val:.5f} +/- {k_std*1e5:4.1f} pcm | "
        f"sum_a={sum_a:.5f} | f_epi={f_epi:.4f} | ppf={peak_p:.3f} | "
        f"{active_hist_per_sec:7.0f} h/s | {wall_s:5.1f}s"
    )
    return result


# =============================================================================
# Build the Exact 13-Run Specification List (Part A + Part B)
# =============================================================================
def build_13_run_specs(ds: dict, ctx: dict) -> Tuple[List[dict], dict]:
    lookup = ctx["lookup"]
    s0_nom = ctx["s0_nom"]
    lam_nom = ctx["lam_nom"]
    k0_nom = ctx["k0_nom"]
    w_nom = ctx["w_nom"]

    # Reconstruct exact Stage 3C 10,000-layout N=16 screening pool
    layouts_idx, categories = generate_10k_n16_candidates(lookup, seed=SCREENING_POOL_SEED)
    cat_arr = np.array(categories)
    M, N = layouts_idx.shape
    a_phys_all, X_hyb = eval_batch_physics_and_hybrid_features(layouts_idx, lookup, s0_nom, lam_nom)
    r_hats = [np.clip(m.predict(X_hyb), -0.35, 0.35).reshape(M, N) for m in ctx["gbdt_models"]]
    a_hyb_ens = a_phys_all * (1.0 + np.mean(r_hats, axis=0))

    worth_hyb = np.sum(a_hyb_ens, axis=1)
    worth_phys = np.sum(a_phys_all, axis=1)
    dk_hyb_pcm = w_nom * worth_hyb * 1e5

    oct_mask = cat_arr == "octant_symmetric"
    unc_mask = ~oct_mask
    order_all = np.argsort(-worth_hyb)
    oct_idxs = np.where(oct_mask)[0]
    order_oct = oct_idxs[np.argsort(-worth_hyb[oct_idxs])]
    unc_idxs = np.where(unc_mask)[0]
    order_unc = unc_idxs[np.argsort(-worth_hyb[unc_idxs])]

    # Strict parity assertions against locked Stage 3C screening metrics & indices
    assert [int(order_all[0]), int(order_all[1]), int(order_all[2])] == [1310, 1322, 1323], (
        f"Top-3 index mismatch: {order_all[:3].tolist()}"
    )
    assert int(order_unc[0]) == 7128, f"Best nonD4 index mismatch: {order_unc[0]}"
    assert int(order_oct[-1]) == 352, f"Worst D4 index mismatch: {order_oct[-1]}"
    assert int(order_all[-1]) == 3197, f"Worst clus index mismatch: {order_all[-1]}"
    assert str(cat_arr[order_all[0]]) == "octant_symmetric"
    assert str(cat_arr[order_all[1]]) == "octant_symmetric"
    assert str(cat_arr[order_all[2]]) == "octant_symmetric"
    assert abs(float(dk_hyb_pcm[order_all[0]]) - 20233.5) < 1.0, f"Top1 mismatch: {dk_hyb_pcm[order_all[0]]}"
    assert abs(float(dk_hyb_pcm[order_unc[0]]) - 19508.2) < 1.0, f"Best nonD4 mismatch: {dk_hyb_pcm[order_unc[0]]}"
    assert abs(float(dk_hyb_pcm[order_oct[-1]]) - 10480.3) < 1.0, f"Worst D4 mismatch: {dk_hyb_pcm[order_oct[-1]]}"
    assert abs(float(dk_hyb_pcm[order_all[-1]]) - 7432.2) < 1.0, f"Worst clus mismatch: {dk_hyb_pcm[order_all[-1]]}"

    nom_cond = {
        "condition_id": "nominal_hfp",
        "description": "Nominal HFP PWR: 4.5 wt% U-235, 8.0 wt% Gd2O3, 0.71 g/cm^3 H2O, 0 ppm B, 900K/600K",
        "enrichment_wt_pct": 4.5,
        "absorber_type": "Gd2O3",
        "absorber_wt_pct": 8.0,
        "absorber_is_fissile": True,
        "boron_ppm": 0.0,
        "water_density_g_cm3": 0.71,
        "t_fuel_K": 900.0,
        "t_mod_clad_K": 600.0,
        "t_absorber_K": 900.0,
    }

    part_a_picks = [
        ("V01_screen_top1_D4", "Rank #1 overall (Best D4)", int(order_all[0]), 1),
        ("V02_screen_top2_D4", "Rank #2 overall (D4)", int(order_all[1]), 2),
        ("V03_screen_top3_D4", "Rank #3 overall (D4)", int(order_all[2]), 3),
        ("V04_screen_best_nonD4", "Best unconstrained (non-D4)", int(order_unc[0]), int(np.where(order_all == order_unc[0])[0][0]) + 1),
        ("V05_screen_worst_D4", "Worst D4 layout", int(order_oct[-1]), int(np.where(order_all == order_oct[-1])[0][0]) + 1),
        ("V06_screen_worst_cluster", "Worst overall 4x4 corner cluster", int(order_all[-1]), 10000),
    ]

    # Exact B11 anchor layouts from compiled_dataset.json
    by_id = {r["run_id"]: r for r in ds["runs"]}
    b11_pin_map = {
        "n02_touch": [[int(p["row"]), int(p["col"])] for p in by_id["B11_b4c2pct_n02_anchor_touch"]["absorber_pins"]],
        "n12_anchor": [[int(p["row"]), int(p["col"])] for p in by_id["B11_b4c2pct_n12_anchor_stage1"]["absorber_pins"]],
        "n24_sym": [[int(p["row"]), int(p["col"])] for p in by_id["B11_b4c2pct_n24_anchor_sym"]["absorber_pins"]],
        "n24_clus": [[int(p["row"]), int(p["col"])] for p in by_id["B11_b4c2pct_n24_anchor_clustered"]["absorber_pins"]],
    }

    fiss_b10_cond = {
        "condition_id": "fissile_b10_ctrl",
        "description": "Causal control: fissile 4.5 wt% UO2 (10.257 g/cm^3, 900 K) + exact B11 B4C/B10 atom density",
        "enrichment_wt_pct": 4.5,
        "absorber_type": "UO2_B4C_fissile",
        "absorber_wt_pct": 2.0,
        "absorber_is_fissile": True,
        "boron_ppm": 0.0,
        "water_density_g_cm3": 0.71,
        "t_fuel_K": 900.0,
        "t_mod_clad_K": 600.0,
        "t_absorber_K": 900.0,
    }
    b4c5_cond = {
        "condition_id": "b4c5pct_nonfissile",
        "description": "Second non-fissile loading: Al2O3 + 5.0 wt% natural B4C rod at 600 K (3.70 g/cm^3)",
        "enrichment_wt_pct": 4.5,
        "absorber_type": "Al2O3_B4C",
        "absorber_wt_pct": 5.0,
        "absorber_is_fissile": False,
        "boron_ppm": 0.0,
        "water_density_g_cm3": 0.71,
        "t_fuel_K": 900.0,
        "t_mod_clad_K": 600.0,
        "t_absorber_K": 600.0,
    }
    b11_cond = dict(by_id["B11_b4c2pct_n12_anchor_stage1"]["condition"])

    specs: List[dict] = []
    idx_counter = 0

    for run_id, role, pool_i, rank_all in part_a_picks:
        iv = layouts_idx[pool_i]
        pins_rc = [[int(FUEL_PINS[k][0]), int(FUEL_PINS[k][1])] for k in iv]
        pred_k_hyb = k0_nom - w_nom * float(worth_hyb[pool_i])
        pred_k_phys = k0_nom - w_nom * float(worth_phys[pool_i])
        specs.append({
            "run_id": run_id,
            "part": "A_screening",
            "role": role,
            "pool_index": pool_i,
            "pool_category": str(cat_arr[pool_i]),
            "pool_rank_hyb": int(rank_all),
            "pins": pins_rc,
            "idxs": iv.tolist(),
            "condition": nom_cond,
            "particles": STAGE2_PARTICLES,
            "inactive": STAGE2_INACTIVE,
            "active": STAGE2_ACTIVE,
            "seed": STEP2_SEED_BASE + STEP2_SEED_STEP * idx_counter,
            "screen_pred_worth_hyb": float(worth_hyb[pool_i]),
            "screen_pred_worth_phys": float(worth_phys[pool_i]),
            "screen_pred_dk_hyb_pcm": float(dk_hyb_pcm[pool_i]),
            "screen_pred_drho_hyb_pcm": float((1.0 / pred_k_hyb - 1.0 / k0_nom) * 1e5),
            "screen_pred_dk_phys_pcm": float(w_nom * float(worth_phys[pool_i]) * 1e5),
            "screen_pred_drho_phys_pcm": float((1.0 / pred_k_phys - 1.0 / k0_nom) * 1e5),
        })
        idx_counter += 1

    part_b_defs = [
        ("V07_fissileB10_n02_touch", "B1_fissile_B10", "n02_touch", fiss_b10_cond, "B11_b4c2pct_n02_anchor_touch"),
        ("V08_fissileB10_n12_anchor", "B1_fissile_B10", "n12_anchor", fiss_b10_cond, "B11_b4c2pct_n12_anchor_stage1"),
        ("V09_fissileB10_n24_sym", "B1_fissile_B10", "n24_sym", fiss_b10_cond, "B11_b4c2pct_n24_anchor_sym"),
        ("V10_fissileB10_n24_clus", "B1_fissile_B10", "n24_clus", fiss_b10_cond, "B11_b4c2pct_n24_anchor_clustered"),
        ("V11_b4c5pct_n12_anchor", "B2_b4c5pct", "n12_anchor", b4c5_cond, "B11_b4c2pct_n12_anchor_stage1"),
        ("V12_b4c5pct_n24_sym", "B2_b4c5pct", "n24_sym", b4c5_cond, "B11_b4c2pct_n24_anchor_sym"),
        ("V13_b4c5pct_n24_clus", "B2_b4c5pct", "n24_clus", b4c5_cond, "B11_b4c2pct_n24_anchor_clustered"),
    ]
    for run_id, part_tag, layout_key, cond, matched_b11_id in part_b_defs:
        pins_rc = b11_pin_map[layout_key]
        specs.append({
            "run_id": run_id,
            "part": part_tag,
            "role": layout_key,
            "matched_b11_run_id": matched_b11_id,
            "pins": pins_rc,
            "idxs": [PIN_TO_IDX[(r, c)] for r, c in pins_rc],
            "condition": cond,
            "particles": STAGE2_PARTICLES,
            "inactive": STAGE2_INACTIVE,
            "active": STAGE2_ACTIVE,
            "seed": STEP2_SEED_BASE + STEP2_SEED_STEP * idx_counter,
        })
        idx_counter += 1

    mat_audit = audit_part_b_material_densities(nom_cond, b11_cond, b4c5_cond, fiss_b10_cond)
    return specs, mat_audit


# =============================================================================
# Analysis: Part A (M4 Screening) & Part B (M6 Causal Fissile-10B & 5% B4C)
# =============================================================================
def reactivity_pcm(k_val: float, k0: float) -> float:
    return float((1.0 / k_val - 1.0 / k0) * 1e5)


def analyze_part_a(specs_a: Sequence[dict], results_by_id: Dict[str, dict], ctx: dict) -> dict:
    lookup = ctx["lookup"]
    s0_nom = ctx["s0_nom"]
    lam_nom = ctx["lam_nom"]
    k0_nom = ctx["k0_nom"]
    k0_std = ctx["k0_nom_std"]
    w_nom = ctx["w_nom"]
    w1_nom = ctx["w1_nom"]

    rows = []
    all_rel_phys, all_rel_hyb, all_rel_ridge = [], [], []

    for spec in specs_a:
        rid = spec["run_id"]
        res = results_by_id[rid]
        idxs = np.array(spec["idxs"], dtype=int)
        pins = res["absorber_pins"]
        assert [[int(p["row"]), int(p["col"])] for p in pins] == spec["pins"]

        a_mc = np.array([float(p["abs_total"]) for p in pins], dtype=float)
        a_th = np.array([float(p["abs_thermal"]) for p in pins], dtype=float)
        a_epi = np.array([float(p["abs_epithermal"]) for p in pins], dtype=float)
        p_clean = lookup["p_clean_264"][idxs]
        indep_w = float(np.sum(s0_nom * p_clean))

        a_phys, a_hyb, a_ridge = predict_hybrid_gbdt_for_idxs(idxs, ctx, s0_nom, lam_nom)
        rel_phys = (a_phys - a_mc) / a_mc * 100.0
        rel_hyb = (a_hyb - a_mc) / a_mc * 100.0
        rel_ridge = (a_ridge - a_mc) / a_mc * 100.0

        all_rel_phys.append(rel_phys)
        all_rel_hyb.append(rel_hyb)
        all_rel_ridge.append(rel_ridge)

        k_mc = float(res["k_inf"])
        k_sd_pcm = float(res["k_inf_std"] * 1e5)
        sum_a_mc = float(np.sum(a_mc))
        dk_mc = (k0_nom - k_mc) * 1e5
        dk_mc_sd = math.hypot(k0_std, float(res["k_inf_std"])) * 1e5
        drho_mc = reactivity_pcm(k_mc, k0_nom)
        drho_mc_sd = math.hypot(float(res["k_inf_std"]) / (k_mc ** 2), k0_std / (k0_nom ** 2)) * 1e5

        sum_a_phys = float(np.sum(a_phys))
        sum_a_hyb = float(np.sum(a_hyb))
        sum_a_ridge = float(np.sum(a_ridge))

        k_phys = k0_nom - w_nom * sum_a_phys
        k_hyb = k0_nom - w_nom * sum_a_hyb
        k_ridge = k0_nom - w_nom * sum_a_ridge
        k_exact_w2 = k0_nom - w_nom * sum_a_mc
        k_exact_w12 = k0_nom - (w1_nom * float(np.sum(a_epi)) + w_nom * float(np.sum(a_th)))

        dk_phys = (k0_nom - k_phys) * 1e5
        dk_hyb = (k0_nom - k_hyb) * 1e5
        drho_phys = reactivity_pcm(k_phys, k0_nom)
        drho_hyb = reactivity_pcm(k_hyb, k0_nom)

        # Layout descriptors
        n_gt_ortho = int(np.sum(lookup["adj_ortho_gt"][idxs]))
        n_touch_pairs = int(np.sum(lookup["is_touch"][np.ix_(idxs, idxs)]) // 2)
        d_r = lookup["d_refl"][np.ix_(idxs, idxs)].copy()
        np.fill_diagonal(d_r, np.inf)
        mean_nn_pitch = float(np.mean(np.min(d_r, axis=1)) / PIN_PITCH_CM)

        rows.append({
            "run_id": rid,
            "role": spec["role"],
            "pool_category": spec["pool_category"],
            "pool_rank_hyb": spec["pool_rank_hyb"],
            "n_gt_ortho_pins": n_gt_ortho,
            "n_touching_pairs": n_touch_pairs,
            "mean_nn_dist_pitch": round(mean_nn_pitch, 3),
            "mc_k_inf": round(k_mc, 5),
            "mc_k_inf_std_pcm": round(k_sd_pcm, 1),
            "mc_sum_a": round(sum_a_mc, 6),
            "mc_f_epi": round(float(res["epithermal_fraction_f"]), 5),
            "mc_shadowing_eff_pct": round(sum_a_mc / indep_w * 100.0, 2),
            "mc_delta_kinf_pcm": round(dk_mc, 1),
            "mc_delta_kinf_std_pcm": round(dk_mc_sd, 1),
            "mc_delta_rho_pcm": round(drho_mc, 1),
            "mc_delta_rho_std_pcm": round(drho_mc_sd, 1),
            "mc_ppf": round(float(res["peak_pin_power"]), 4),
            "mc_wall_time_s": round(float(res["wall_time_s"]), 1),
            "mc_active_hist_per_s": round(float(res["active_hist_per_sec"]), 1),
            "physics": {
                "pin_rms_pct": round(float(np.sqrt(np.mean(rel_phys ** 2))), 3),
                "pin_max_err_pct": round(float(np.max(np.abs(rel_phys))), 3),
                "pin_bias_pct": round(float(np.mean(rel_phys)), 3),
                "sum_a_pred": round(sum_a_phys, 6),
                "sum_a_err_pct": round((sum_a_phys - sum_a_mc) / sum_a_mc * 100.0, 3),
                "shadowing_eff_pct": round(sum_a_phys / indep_w * 100.0, 2),
                "pred_k_inf": round(k_phys, 5),
                "k_inf_err_pcm": round((k_phys - k_mc) * 1e5, 1),
                "delta_kinf_pcm": round(dk_phys, 1),
                "delta_kinf_err_pcm": round(dk_phys - dk_mc, 1),
                "delta_rho_pcm": round(drho_phys, 1),
                "delta_rho_err_pcm": round(drho_phys - drho_mc, 1),
            },
            "hybrid_gbdt": {
                "pin_rms_pct": round(float(np.sqrt(np.mean(rel_hyb ** 2))), 3),
                "pin_max_err_pct": round(float(np.max(np.abs(rel_hyb))), 3),
                "pin_bias_pct": round(float(np.mean(rel_hyb)), 3),
                "sum_a_pred": round(sum_a_hyb, 6),
                "sum_a_err_pct": round((sum_a_hyb - sum_a_mc) / sum_a_mc * 100.0, 3),
                "shadowing_eff_pct": round(sum_a_hyb / indep_w * 100.0, 2),
                "pred_k_inf": round(k_hyb, 5),
                "k_inf_err_pcm": round((k_hyb - k_mc) * 1e5, 1),
                "delta_kinf_pcm": round(dk_hyb, 1),
                "delta_kinf_err_pcm": round(dk_hyb - dk_mc, 1),
                "delta_rho_pcm": round(drho_hyb, 1),
                "delta_rho_err_pcm": round(drho_hyb - drho_mc, 1),
            },
            "hybrid_ridge": {
                "pin_rms_pct": round(float(np.sqrt(np.mean(rel_ridge ** 2))), 3),
                "sum_a_pred": round(sum_a_ridge, 6),
                "sum_a_err_pct": round((sum_a_ridge - sum_a_mc) / sum_a_mc * 100.0, 3),
                "k_inf_err_pcm": round((k_ridge - k_mc) * 1e5, 1),
            },
            "exact_a_unfitted_w2_k_err_pcm": round((k_exact_w2 - k_mc) * 1e5, 1),
            "exact_a_unfitted_w12_k_err_pcm": round((k_exact_w12 - k_mc) * 1e5, 1),
            "pins_rc": spec["pins"],
        })

    # Pooled accuracy across all 6 layouts (96 pins)
    rp_all = np.concatenate(all_rel_phys)
    rh_all = np.concatenate(all_rel_hyb)
    rr_all = np.concatenate(all_rel_ridge)

    mc_w = np.array([r["mc_sum_a"] for r in rows])
    ph_w = np.array([r["physics"]["sum_a_pred"] for r in rows])
    hy_w = np.array([r["hybrid_gbdt"]["sum_a_pred"] for r in rows])
    mc_k = np.array([r["mc_k_inf"] for r in rows])
    ph_k = np.array([r["physics"]["pred_k_inf"] for r in rows])
    hy_k = np.array([r["hybrid_gbdt"]["pred_k_inf"] for r in rows])
    mc_dr = np.array([r["mc_delta_rho_pcm"] for r in rows])
    ph_dr = np.array([r["physics"]["delta_rho_pcm"] for r in rows])
    hy_dr = np.array([r["hybrid_gbdt"]["delta_rho_pcm"] for r in rows])

    # Exact ordering across V01..V06 and top-end discrimination V01..V04
    order_mc_w = [rows[i]["run_id"] for i in np.argsort(-mc_w)]
    order_mc_k = [rows[i]["run_id"] for i in np.argsort(mc_k)]
    order_ph_w = [rows[i]["run_id"] for i in np.argsort(-ph_w)]
    order_hy_w = [rows[i]["run_id"] for i in np.argsort(-hy_w)]

    top4_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            ri, rj = rows[i], rows[j]
            dk_diff = (rj["mc_k_inf"] - ri["mc_k_inf"]) * 1e5  # positive if ri has MORE worth (lower k_inf)
            dk_sd = math.hypot(ri["mc_k_inf_std_pcm"], rj["mc_k_inf_std_pcm"])
            dw_pct = (ri["mc_sum_a"] - rj["mc_sum_a"]) / rj["mc_sum_a"] * 100.0
            top4_pairs.append({
                "pair": f"{ri['run_id']} vs {rj['run_id']}",
                "mc_worth_diff_pct": round(dw_pct, 3),
                "mc_dk_diff_pcm": round(dk_diff, 1),
                "mc_dk_diff_sigma": round(dk_diff / max(dk_sd, 1e-9), 2),
                "mc_drho_diff_pcm": round(ri["mc_delta_rho_pcm"] - rj["mc_delta_rho_pcm"], 1),
                "hyb_drho_diff_pcm": round(ri["hybrid_gbdt"]["delta_rho_pcm"] - rj["hybrid_gbdt"]["delta_rho_pcm"], 1),
                "phys_drho_diff_pcm": round(ri["physics"]["delta_rho_pcm"] - rj["physics"]["delta_rho_pcm"], 1),
            })

    r1, r5, r6 = rows[0], rows[4], rows[5]
    envelope = {
        "overall_V01_minus_V06": {
            "mc_delta_kinf_spread_pcm": round(r1["mc_delta_kinf_pcm"] - r6["mc_delta_kinf_pcm"], 1),
            "hyb_delta_kinf_spread_pcm": round(r1["hybrid_gbdt"]["delta_kinf_pcm"] - r6["hybrid_gbdt"]["delta_kinf_pcm"], 1),
            "phys_delta_kinf_spread_pcm": round(r1["physics"]["delta_kinf_pcm"] - r6["physics"]["delta_kinf_pcm"], 1),
            "mc_delta_rho_spread_pcm": round(r1["mc_delta_rho_pcm"] - r6["mc_delta_rho_pcm"], 1),
            "hyb_delta_rho_spread_pcm": round(r1["hybrid_gbdt"]["delta_rho_pcm"] - r6["hybrid_gbdt"]["delta_rho_pcm"], 1),
            "phys_delta_rho_spread_pcm": round(r1["physics"]["delta_rho_pcm"] - r6["physics"]["delta_rho_pcm"], 1),
            "mc_worth_spread_pct_of_max": round((r1["mc_sum_a"] - r6["mc_sum_a"]) / r1["mc_sum_a"] * 100.0, 2),
            "hyb_worth_spread_pct_of_max": round((r1["hybrid_gbdt"]["sum_a_pred"] - r6["hybrid_gbdt"]["sum_a_pred"]) / r1["hybrid_gbdt"]["sum_a_pred"] * 100.0, 2),
        },
        "d4_V01_minus_V05": {
            "mc_delta_kinf_spread_pcm": round(r1["mc_delta_kinf_pcm"] - r5["mc_delta_kinf_pcm"], 1),
            "hyb_delta_kinf_spread_pcm": round(r1["hybrid_gbdt"]["delta_kinf_pcm"] - r5["hybrid_gbdt"]["delta_kinf_pcm"], 1),
            "mc_delta_rho_spread_pcm": round(r1["mc_delta_rho_pcm"] - r5["mc_delta_rho_pcm"], 1),
            "hyb_delta_rho_spread_pcm": round(r1["hybrid_gbdt"]["delta_rho_pcm"] - r5["hybrid_gbdt"]["delta_rho_pcm"], 1),
        },
    }

    return {
        "n_layouts": len(rows),
        "n_pins_total": int(len(rp_all)),
        "per_layout": rows,
        "pooled_accuracy": {
            "physics": {
                "pin_rms_pct": round(float(np.sqrt(np.mean(rp_all ** 2))), 3),
                "pin_max_err_pct": round(float(np.max(np.abs(rp_all))), 3),
                "k_inf_rms_pcm": round(float(np.sqrt(np.mean(((ph_k - mc_k) * 1e5) ** 2))), 1),
                "k_inf_bias_pcm": round(float(np.mean((ph_k - mc_k) * 1e5)), 1),
                "delta_rho_rms_pcm": round(float(np.sqrt(np.mean((ph_dr - mc_dr) ** 2))), 1),
                "delta_rho_bias_pcm": round(float(np.mean(ph_dr - mc_dr)), 1),
                "spearman_rho_worth": round(float(spearmanr(mc_w, ph_w)[0]), 5),
                "kendall_tau_worth": round(float(kendalltau(mc_w, ph_w)[0]), 5),
                "spearman_rho_kinf": round(float(spearmanr(mc_k, ph_k)[0]), 5),
            },
            "hybrid_gbdt": {
                "pin_rms_pct": round(float(np.sqrt(np.mean(rh_all ** 2))), 3),
                "pin_max_err_pct": round(float(np.max(np.abs(rh_all))), 3),
                "k_inf_rms_pcm": round(float(np.sqrt(np.mean(((hy_k - mc_k) * 1e5) ** 2))), 1),
                "k_inf_bias_pcm": round(float(np.mean((hy_k - mc_k) * 1e5)), 1),
                "delta_rho_rms_pcm": round(float(np.sqrt(np.mean((hy_dr - mc_dr) ** 2))), 1),
                "delta_rho_bias_pcm": round(float(np.mean(hy_dr - mc_dr)), 1),
                "spearman_rho_worth": round(float(spearmanr(mc_w, hy_w)[0]), 5),
                "kendall_tau_worth": round(float(kendalltau(mc_w, hy_w)[0]), 5),
                "spearman_rho_kinf": round(float(spearmanr(mc_k, hy_k)[0]), 5),
            },
            "hybrid_ridge": {
                "pin_rms_pct": round(float(np.sqrt(np.mean(rr_all ** 2))), 3),
                "pin_max_err_pct": round(float(np.max(np.abs(rr_all))), 3),
            },
        },
        "ranking_orders": {
            "mc_by_sum_a_desc": order_mc_w,
            "mc_by_k_inf_asc": order_mc_k,
            "physics_by_sum_a_desc": order_ph_w,
            "hybrid_gbdt_by_sum_a_desc": order_hy_w,
            "exact_order_match_hyb_vs_mc_worth": bool(order_hy_w == order_mc_w),
            "exact_order_match_hyb_vs_mc_kinf": bool(order_hy_w == order_mc_k),
        },
        "top4_discrimination": top4_pairs,
        "envelope_validation": envelope,
    }


def _build_regime_objs(runs_list: Sequence[dict], ctx: dict) -> List[dict]:
    lookup = ctx["lookup"]
    H_nom = ctx["H_nom"]
    objs = []
    for r in runs_list:
        pins = r["absorber_pins"]
        idxs = np.array([PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in pins], dtype=int)
        objs.append({
            "run_id": r["run_id"],
            "n_pins": len(pins),
            "idxs": idxs,
            "p_clean": lookup["p_clean_264"][idxs],
            "a_tot": np.array([float(p["abs_total"]) for p in pins], dtype=float),
            "a_th": np.array([float(p["abs_thermal"]) for p in pins], dtype=float),
            "a_epi": np.array([float(p["abs_epithermal"]) for p in pins], dtype=float),
            "H": H_nom[np.ix_(idxs, idxs)],
            "k_inf": float(r["k_inf"]),
            "k_inf_std": float(r["k_inf_std"]),
            "f_epi": float(r["epithermal_fraction_f"]),
            "wall_time_s": float(r.get("wall_time_s", 0.0)),
            "active_hist_per_sec": float(r.get("active_hist_per_sec", 0.0)),
            "peak_pin_power": float(r.get("peak_pin_power", 0.0)),
        })
    return objs


def _analyze_b_regime(name: str, runs_list: Sequence[dict], anchor_run_id: str, ctx: dict) -> dict:
    objs = _build_regime_objs(runs_list, ctx)
    k0_nom = ctx["k0_nom"]
    w2 = ctx["w_nom"]
    w1 = ctx["w1_nom"]

    fit = fit_physics_parameters_with_se(objs)
    s0_fit, lam_fit = fit["s0"], fit["lambda"]

    sum_epi = sum(float(np.sum(o["a_epi"])) for o in objs)
    sum_tot = sum(float(np.sum(o["a_tot"])) for o in objs)
    f_epi_wt = sum_epi / sum_tot
    x_val = (1.0 - f_epi_wt) ** 2

    lam_aff11 = AFFINE_11_FISSILE["a"] + AFFINE_11_FISSILE["b"] * x_val
    lam_aff10 = AFFINE_10_GD["a"] + AFFINE_10_GD["b"] * x_val
    resid11 = lam_fit - lam_aff11
    resid10 = lam_fit - lam_aff10

    # Per-run k_inf bias/RMS for (a) fitted physics w2, (b) exact-a w2, (c) exact-a w1+w2
    per_run = []
    err_k_fit_w2, err_k_ex_w2, err_k_ex_w12 = [], [], []
    for o in objs:
        a_pred = predict_physics_absorption(o["p_clean"], o["H"], s0_fit, lam_fit)
        pin_rms = float(np.sqrt(np.mean(((a_pred - o["a_tot"]) / o["a_tot"] * 100.0) ** 2)))
        k_fit_w2 = k0_nom - w2 * float(np.sum(a_pred))
        k_ex_w2 = k0_nom - w2 * float(np.sum(o["a_tot"]))
        k_ex_w12 = k0_nom - (w1 * float(np.sum(o["a_epi"])) + w2 * float(np.sum(o["a_th"])))

        ek_fit = (k_fit_w2 - o["k_inf"]) * 1e5
        ek_w2 = (k_ex_w2 - o["k_inf"]) * 1e5
        ek_w12 = (k_ex_w12 - o["k_inf"]) * 1e5
        err_k_fit_w2.append(ek_fit)
        err_k_ex_w2.append(ek_w2)
        err_k_ex_w12.append(ek_w12)

        per_run.append({
            "run_id": o["run_id"],
            "n_pins": o["n_pins"],
            "k_inf": round(o["k_inf"], 5),
            "k_inf_std_pcm": round(o["k_inf_std"] * 1e5, 1),
            "sum_a": round(float(np.sum(o["a_tot"])), 6),
            "f_epi": round(o["f_epi"], 5),
            "delta_kinf_pcm": round((k0_nom - o["k_inf"]) * 1e5, 1),
            "delta_rho_pcm": round(reactivity_pcm(o["k_inf"], k0_nom), 1),
            "fit_pin_rms_pct": round(pin_rms, 3),
            "fit_w2_k_err_pcm": round(ek_fit, 1),
            "exact_a_w2_k_err_pcm": round(ek_w2, 1),
            "exact_a_w12_k_err_pcm": round(ek_w12, 1),
            "ppf": round(o["peak_pin_power"], 4),
            "wall_time_s": round(o["wall_time_s"], 1),
        })

    # 1-shot anchor transfer (fit (s0, lam) on n12 anchor only, evaluate held-out runs)
    anch = next(o for o in objs if o["run_id"] == anchor_run_id)
    held = [o for o in objs if o["run_id"] != anchor_run_id]
    fit_1s = fit_physics_parameters_with_se([anch])
    s0_1s, lam_1s = fit_1s["s0"], fit_1s["lambda"]

    rel_1s_phys, rel_1s_hyb, rel_1s_ridge = [], [], []
    ek_1s_phys, ek_1s_hyb = [], []
    for o in held:
        ap, ah, ar = predict_hybrid_gbdt_for_idxs(o["idxs"], ctx, s0_1s, lam_1s)
        rel_1s_phys.append((ap - o["a_tot"]) / o["a_tot"] * 100.0)
        rel_1s_hyb.append((ah - o["a_tot"]) / o["a_tot"] * 100.0)
        rel_1s_ridge.append((ar - o["a_tot"]) / o["a_tot"] * 100.0)
        ek_1s_phys.append((k0_nom - w2 * float(np.sum(ap)) - o["k_inf"]) * 1e5)
        ek_1s_hyb.append((k0_nom - w2 * float(np.sum(ah)) - o["k_inf"]) * 1e5)

    return {
        "regime_name": name,
        "n_runs": len(objs),
        "n_pins": int(sum(o["n_pins"] for o in objs)),
        "f_epi_weighted": round(f_epi_wt, 5),
        "x_one_minus_f_sq": round(x_val, 5),
        "physics_fit": {
            "s0": round(s0_fit, 6),
            "se_s0_gn": round(fit["se_s0_gn"], 6),
            "se_s0_cluster": round(fit["se_s0_cluster"], 6),
            "lambda": round(lam_fit, 5),
            "se_lam_gn": round(fit["se_lam_gn"], 5),
            "se_lam_cluster": round(fit["se_lam_cluster"], 5),
            "corr_s0_lam_gn": round(fit["corr_s0_lam_gn"], 4),
            "pin_rms_pct": round(fit["pin_rms_pct"], 3),
            "lam1_pin_rms_pct": round(fit["lam1_pin_rms_pct"], 3),
            "indep_pin_rms_pct": round(fit["indep_pin_rms_pct"], 3),
            "improvement_vs_lam1": round(fit["improvement_vs_lam1"], 2),
        },
        "affine_law_comparison": {
            "pred_lambda_11fissile_eq18": round(lam_aff11, 5),
            "resid_vs_11fissile_eq18": round(resid11, 5),
            "z_vs_11fissile_loro_rmse": round(resid11 / AFFINE_11_FISSILE["loro_rmse"], 2),
            "z_vs_11fissile_in_rmse": round(resid11 / AFFINE_11_FISSILE["in_rmse"], 2),
            "pred_lambda_10gd": round(lam_aff10, 5),
            "resid_vs_10gd": round(resid10, 5),
            "z_vs_10gd_loro_rmse": round(resid10 / AFFINE_10_GD["loro_rmse"], 2),
        },
        "k_inf_worth_accounting": {
            "fit_w2_bias_pcm": round(float(np.mean(err_k_fit_w2)), 1),
            "fit_w2_rms_pcm": round(float(np.sqrt(np.mean(np.square(err_k_fit_w2)))), 1),
            "exact_a_w2_bias_pcm": round(float(np.mean(err_k_ex_w2)), 1),
            "exact_a_w2_rms_pcm": round(float(np.sqrt(np.mean(np.square(err_k_ex_w2)))), 1),
            "exact_a_w12_bias_pcm": round(float(np.mean(err_k_ex_w12)), 1),
            "exact_a_w12_rms_pcm": round(float(np.sqrt(np.mean(np.square(err_k_ex_w12)))), 1),
        },
        "one_shot_anchor_transfer": {
            "anchor_run_id": anchor_run_id,
            "anchor_s0": round(s0_1s, 6),
            "anchor_lambda": round(lam_1s, 5),
            "n_held_runs": len(held),
            "n_held_pins": int(sum(o["n_pins"] for o in held)),
            "physics_held_pin_rms_pct": round(float(np.sqrt(np.mean(np.concatenate(rel_1s_phys) ** 2))), 3),
            "hybrid_gbdt_frozen_held_pin_rms_pct": round(float(np.sqrt(np.mean(np.concatenate(rel_1s_hyb) ** 2))), 3),
            "hybrid_ridge_frozen_held_pin_rms_pct": round(float(np.sqrt(np.mean(np.concatenate(rel_1s_ridge) ** 2))), 3),
            "physics_held_k_rms_pcm": round(float(np.sqrt(np.mean(np.square(ek_1s_phys)))), 1),
            "hybrid_gbdt_frozen_held_k_rms_pcm": round(float(np.sqrt(np.mean(np.square(ek_1s_hyb)))), 1),
        },
        "per_run": per_run,
    }


def analyze_part_b(ds: dict, results_by_id: Dict[str, dict], ctx: dict, mat_audit: dict) -> dict:
    by_id = {r["run_id"]: r for r in ds["runs"]}

    b1_runs = [
        results_by_id["V07_fissileB10_n02_touch"],
        results_by_id["V08_fissileB10_n12_anchor"],
        results_by_id["V09_fissileB10_n24_sym"],
        results_by_id["V10_fissileB10_n24_clus"],
    ]
    b2_runs = [
        results_by_id["V11_b4c5pct_n12_anchor"],
        results_by_id["V12_b4c5pct_n24_sym"],
        results_by_id["V13_b4c5pct_n24_clus"],
    ]
    b11_all = [r for r in ds["runs"] if r["condition"]["condition_id"] == "b4c2pct"]
    b11_4_matched = [
        by_id["B11_b4c2pct_n02_anchor_touch"],
        by_id["B11_b4c2pct_n12_anchor_stage1"],
        by_id["B11_b4c2pct_n24_anchor_sym"],
        by_id["B11_b4c2pct_n24_anchor_clustered"],
    ]
    b11_3_matched = [
        by_id["B11_b4c2pct_n12_anchor_stage1"],
        by_id["B11_b4c2pct_n24_anchor_sym"],
        by_id["B11_b4c2pct_n24_anchor_clustered"],
    ]

    rep_b1 = _analyze_b_regime("B1_fissile_UO2_matchedB10", b1_runs, "V08_fissileB10_n12_anchor", ctx)
    rep_b2 = _analyze_b_regime("B2_nonfissile_Al2O3_5wtB4C", b2_runs, "V11_b4c5pct_n12_anchor", ctx)
    rep_b11_all = _analyze_b_regime("B11_nonfissile_Al2O3_2wtB4C_all10", b11_all, "B11_b4c2pct_n12_anchor_stage1", ctx)
    rep_b11_4 = _analyze_b_regime("B11_nonfissile_Al2O3_2wtB4C_matched4", b11_4_matched, "B11_b4c2pct_n12_anchor_stage1", ctx)
    rep_b11_3 = _analyze_b_regime("B11_nonfissile_Al2O3_2wtB4C_matched3", b11_3_matched, "B11_b4c2pct_n12_anchor_stage1", ctx)

    # Direct causal deltas (fissile UO2+B10 minus non-fissile Al2O3+2% B4C on identical 4 layouts)
    lam_fb10 = rep_b1["physics_fit"]["lambda"]
    lam_b11_4 = rep_b11_4["physics_fit"]["lambda"]
    lam_b11_10 = rep_b11_all["physics_fit"]["lambda"]
    lam_b4c5 = rep_b2["physics_fit"]["lambda"]

    causal_summary = {
        "delta_lambda_fissile_minus_B11_matched4": round(lam_fb10 - lam_b11_4, 5),
        "delta_lambda_fissile_minus_B11_all10": round(lam_fb10 - lam_b11_10, 5),
        "fissile_B10_resid_vs_eq18": rep_b1["affine_law_comparison"]["resid_vs_11fissile_eq18"],
        "B11_matched4_resid_vs_eq18": rep_b11_4["affine_law_comparison"]["resid_vs_11fissile_eq18"],
        "B11_all10_resid_vs_eq18": rep_b11_all["affine_law_comparison"]["resid_vs_11fissile_eq18"],
        "b4c5pct_resid_vs_eq18": rep_b2["affine_law_comparison"]["resid_vs_11fissile_eq18"],
        "delta_k_w2_bias_fissile_vs_B11_matched4_pcm": round(
            rep_b1["k_inf_worth_accounting"]["exact_a_w2_bias_pcm"]
            - rep_b11_4["k_inf_worth_accounting"]["exact_a_w2_bias_pcm"], 1
        ),
        "delta_k_w12_bias_fissile_vs_B11_matched4_pcm": round(
            rep_b1["k_inf_worth_accounting"]["exact_a_w12_bias_pcm"]
            - rep_b11_4["k_inf_worth_accounting"]["exact_a_w12_bias_pcm"], 1
        ),
        "b4c5pct_vs_B11_matched3_lambda_diff": round(lam_b4c5 - rep_b11_3["physics_fit"]["lambda"], 5),
    }

    return {
        "material_parity_audit": mat_audit,
        "B1_fissile_UO2_matchedB10": rep_b1,
        "B2_nonfissile_Al2O3_5wtB4C": rep_b2,
        "B11_reference_all10": rep_b11_all,
        "B11_reference_matched4": rep_b11_4,
        "B11_reference_matched3": rep_b11_3,
        "causal_summary": causal_summary,
    }


def print_verification_tables(summary: dict) -> None:
    print("\n" + "=" * 116)
    print("REVISION STEP 2: 13 TARGETED OPENMC VERIFICATION RUNS (M4 & M6)")
    print("=" * 116)

    pa = summary["part_a_screening_verification"]
    print("\n[PART A — M4] 6 Nominal HFP 8% Gd (N=16) Screening Extremes & Top-End Discrimination")
    hdr_a = (
        f"{'Run ID':26s} | {'k_inf (MC)':14s} | {'sum_a MC':8s} | "
        f"{'Phys Pin%':9s} {'Hyb Pin%':8s} | "
        f"{'dk MC':7s} {'dk Hyb':7s} {'Err':6s} | "
        f"{'drho MC':7s} {'drho Hyb':8s} {'Err':6s}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))
    for r in pa["per_layout"]:
        ph, hy = r["physics"], r["hybrid_gbdt"]
        print(
            f"{r['run_id']:26s} | {r['mc_k_inf']:7.5f}±{r['mc_k_inf_std_pcm']:4.1f} | {r['mc_sum_a']:8.5f} | "
            f"{ph['pin_rms_pct']:8.2f}% {hy['pin_rms_pct']:7.2f}% | "
            f"{r['mc_delta_kinf_pcm']:7.1f} {hy['delta_kinf_pcm']:7.1f} {hy['delta_kinf_err_pcm']:+6.1f} | "
            f"{r['mc_delta_rho_pcm']:7.1f} {hy['delta_rho_pcm']:8.1f} {hy['delta_rho_err_pcm']:+6.1f}"
        )
    po = pa["pooled_accuracy"]
    print(
        f"Pooled (6 layouts, 96 pins): Physics Pin RMS = {po['physics']['pin_rms_pct']:.2f}% "
        f"(k RMS={po['physics']['k_inf_rms_pcm']:.1f} pcm, drho RMS={po['physics']['delta_rho_rms_pcm']:.1f} pcm, rho_W={po['physics']['spearman_rho_worth']:.4f}) | "
        f"Hybrid-GBDT Pin RMS = {po['hybrid_gbdt']['pin_rms_pct']:.2f}% "
        f"(k RMS={po['hybrid_gbdt']['k_inf_rms_pcm']:.1f} pcm, drho RMS={po['hybrid_gbdt']['delta_rho_rms_pcm']:.1f} pcm, rho_W={po['hybrid_gbdt']['spearman_rho_worth']:.4f})"
    )
    rk = pa["ranking_orders"]
    print(f"Ranking MC (sum_a): {rk['mc_by_sum_a_desc']}")
    print(f"Ranking MC (k_inf): {rk['mc_by_k_inf_asc']}")
    print(f"Ranking Hyb-GBDT  : {rk['hybrid_gbdt_by_sum_a_desc']} (exact match sum_a={rk['exact_order_match_hyb_vs_mc_worth']}, k_inf={rk['exact_order_match_hyb_vs_mc_kinf']})")
    print("Top-4 Pairwise Discrimination (V01-V04):")
    for tp in pa["top4_discrimination"]:
        print(
            f"  {tp['pair']:48s} | dW={tp['mc_worth_diff_pct']:+6.2f}% | "
            f"dk={tp['mc_dk_diff_pcm']:+6.1f} pcm ({tp['mc_dk_diff_sigma']:+5.2f}σ) | "
            f"drho MC={tp['mc_drho_diff_pcm']:+6.1f} vs Hyb={tp['hyb_drho_diff_pcm']:+6.1f} pcm"
        )
    ev = pa["envelope_validation"]
    print(
        f"Envelope (V01 - V06): MC dk={ev['overall_V01_minus_V06']['mc_delta_kinf_spread_pcm']:.1f} vs Hyb={ev['overall_V01_minus_V06']['hyb_delta_kinf_spread_pcm']:.1f} pcm | "
        f"MC drho={ev['overall_V01_minus_V06']['mc_delta_rho_spread_pcm']:.1f} vs Hyb={ev['overall_V01_minus_V06']['hyb_delta_rho_spread_pcm']:.1f} pcm"
    )

    pb = summary["part_b_causal_b4c_verification"]
    print("\n[PART B — M6] Causal Fissile-10B Control & Non-Fissile 5.0 wt% B4C vs B11 (2.0 wt% B4C)")
    hdr_b = (
        f"{'Regime':34s} | {'Runs':4s} | {'f_epi':6s} {'(1-f)^2':7s} | "
        f"{'s0':8s} {'lam ± SE(GN)':15s} | {'Eq18':6s} {'Resid':7s} | "
        f"{'Fit%':5s} | {'w2 bias':8s} {'w1+w2 bias':10s}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    for key in (
        "B1_fissile_UO2_matchedB10",
        "B11_reference_matched4",
        "B11_reference_all10",
        "B2_nonfissile_Al2O3_5wtB4C",
        "B11_reference_matched3",
    ):
        d = pb[key]
        pf = d["physics_fit"]
        al = d["affine_law_comparison"]
        kw = d["k_inf_worth_accounting"]
        print(
            f"{d['regime_name']:34s} | {d['n_runs']:4d} | {d['f_epi_weighted']:6.4f} {d['x_one_minus_f_sq']:7.4f} | "
            f"{pf['s0']:8.6f} {pf['lambda']:6.4f}±{pf['se_lam_gn']:6.4f} | "
            f"{al['pred_lambda_11fissile_eq18']:6.4f} {al['resid_vs_11fissile_eq18']:+7.4f} | "
            f"{pf['pin_rms_pct']:4.2f}% | {kw['exact_a_w2_bias_pcm']:+8.1f} {kw['exact_a_w12_bias_pcm']:+10.1f}"
        )
    cs = pb["causal_summary"]
    print(
        f"Causal Delta (Fissile UO2+B10 minus B11 matched-4): Δλ = {cs['delta_lambda_fissile_minus_B11_matched4']:+.4f} "
        f"(fissile resid vs Eq.18 = {cs['fissile_B10_resid_vs_eq18']:+.4f} vs B11 matched-4 = {cs['B11_matched4_resid_vs_eq18']:+.4f}) | "
        f"Δ(w2 k_inf bias) = {cs['delta_k_w2_bias_fissile_vs_B11_matched4_pcm']:+.1f} pcm, "
        f"Δ(w1+w2 k_inf bias) = {cs['delta_k_w12_bias_fissile_vs_B11_matched4_pcm']:+.1f} pcm"
    )
    for key in ("B1_fissile_UO2_matchedB10", "B2_nonfissile_Al2O3_5wtB4C"):
        os1 = pb[key]["one_shot_anchor_transfer"]
        print(
            f"1-Shot Transfer ({pb[key]['regime_name']} from {os1['anchor_run_id']}): "
            f"Physics={os1['physics_held_pin_rms_pct']:.2f}% | Frozen Hybrid-GBDT={os1['hybrid_gbdt_frozen_held_pin_rms_pct']:.2f}% "
            f"| Frozen Hybrid-Ridge={os1['hybrid_ridge_frozen_held_pin_rms_pct']:.2f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Revision Step 2: 13 Targeted OpenMC Verification Runs.")
    parser.add_argument(
        "--compiled",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/dataset/revision_step2",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/results/revision_step2_openmc_verify.json",
    )
    parser.add_argument("--work-dir", type=str, default="/tmp/openmc_rev_step2_work")
    parser.add_argument("--xs-xml", type=str, default=None)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--run-ids", type=str, default=None, help="Optional comma-separated subset of run_ids to execute.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify screening parity, B10 parity, and XML export without transport.")
    parser.add_argument("--analyze-only", action="store_true", help="Skip OpenMC execution and analyze existing JSONs.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    with open(args.compiled, "r", encoding="utf-8") as f:
        ds = json.load(f)

    ctx = fit_locked_nominal_models(ds)
    specs, mat_audit = build_13_run_specs(ds, ctx)
    print(f"Prepared {len(specs)} Revision Step 2 verification specs (Stage 3C & B10 parity checks PASSED).")
    pc = mat_audit["parity_checks"]
    print(
        f"Material parity: B10 rel_diff(fissile vs B11)={pc['B10_rel_diff_fissile_vs_B11']:.2e}, "
        f"U235 rel_diff(fissile vs UO2)={pc['U235_rel_diff_fissile_vs_UO2']:.2e}, "
        f"B10 ratio(5wt/2wt)={pc['B10_ratio_5wt_vs_2wt']:.4f}"
    )

    if args.dry_run:
        xs_xml = s2.resolve_cross_sections_xml(args.xs_xml)
        os.environ["OPENMC_CROSS_SECTIONS"] = xs_xml
        for spec in specs:
            model, _ = build_model_step2(
                cond=spec["condition"],
                abs_positions=[(r, c) for r, c in spec["pins"]],
                particles=100,
                inactive=2,
                active=2,
                seed=spec["seed"],
            )
            d = os.path.join(args.work_dir, f"_dry_{spec['run_id']}")
            os.makedirs(d, exist_ok=True)
            model.export_to_xml(directory=d)
            shutil.rmtree(d, ignore_errors=True)
        print(f"[DRY-RUN OK] All {len(specs)} OpenMC XML models exported cleanly.")
        for spec in specs:
            extra = f"pred_dk={spec['screen_pred_dk_hyb_pcm']:.1f} pcm" if spec["part"] == "A_screening" else f"cond={spec['condition']['condition_id']}"
            print(f"  {spec['run_id']:28s} | N={len(spec['pins']):2d} | seed={spec['seed']} | {extra}")
        return 0

    results_by_id: Dict[str, dict] = {}
    if not args.analyze_only:
        xs_xml = s2.resolve_cross_sections_xml(args.xs_xml)
        wanted = None
        if args.run_ids:
            wanted = {x.strip() for x in args.run_ids.split(",") if x.strip()}
        run_list = [sp for sp in specs if wanted is None or sp["run_id"] in wanted]
        print(
            f"=== REVISION STEP 2 RUNNER | runs={len(run_list)}/{len(specs)} | threads={args.threads} | "
            f"20k x 100 active (2M/run) | XS={os.path.basename(os.path.dirname(xs_xml))} | out={args.out_dir} ==="
        )
        for i, spec in enumerate(run_list, start=1):
            sys.stdout.write(f"({i:2d}/{len(run_list):2d}) ")
            sys.stdout.flush()
            res = run_single_verification(
                spec=spec,
                out_dir=args.out_dir,
                work_root=args.work_dir,
                threads=args.threads,
                xs_xml=xs_xml,
                force=args.force,
            )
            results_by_id[spec["run_id"]] = res

    # Load any remaining completed JSONs from out_dir
    for spec in specs:
        rid = spec["run_id"]
        if rid not in results_by_id:
            p = os.path.join(args.out_dir, f"{rid}.json")
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    results_by_id[rid] = json.load(f)

    missing = [sp["run_id"] for sp in specs if sp["run_id"] not in results_by_id]
    if missing:
        print(f"[INFO] Partial execution complete; {len(missing)} runs still pending: {missing}")
        return 0

    specs_a = [sp for sp in specs if sp["part"] == "A_screening"]
    part_a = analyze_part_a(specs_a, results_by_id, ctx)
    part_b = analyze_part_b(ds, results_by_id, ctx, mat_audit)

    total_openmc_wall = sum(float(results_by_id[sp["run_id"]]["wall_time_s"]) for sp in specs)
    summary = {
        "schema_version": "revision_step2_openmc_verify_v1",
        "openmc_version": str(openmc.__version__),
        "transport_settings": {
            "particles_per_batch": STAGE2_PARTICLES,
            "inactive_batches": STAGE2_INACTIVE,
            "active_batches": STAGE2_ACTIVE,
            "active_histories_per_run": STAGE2_PARTICLES * STAGE2_ACTIVE,
            "total_new_runs": len(specs),
            "total_new_active_histories": len(specs) * STAGE2_PARTICLES * STAGE2_ACTIVE,
            "total_openmc_wall_time_s": round(total_openmc_wall, 1),
            "mean_wall_time_s_per_run": round(total_openmc_wall / len(specs), 1),
        },
        "reference_nominal": {
            "k0_mc": ctx["k0_nom"],
            "k0_mc_std_pcm": round(ctx["k0_nom_std"] * 1e5, 2),
            "w2_2g": round(ctx["w_nom"], 6),
            "w1_2g": round(ctx["w1_nom"], 6),
            "s0_nom": round(ctx["s0_nom"], 6),
            "lam_nom": round(ctx["lam_nom"], 5),
        },
        "part_a_screening_verification": part_a,
        "part_b_causal_b4c_verification": part_b,
        "script_wall_time_s": round(time.perf_counter() - t_start, 2),
    }

    os.makedirs(os.path.dirname(args.summary_out), exist_ok=True)
    tmp_out = args.summary_out + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_out, args.summary_out)
    print(f"\nSaved verification summary -> {args.summary_out}")
    print_verification_tables(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
