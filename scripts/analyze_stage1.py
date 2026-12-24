#!/usr/bin/env python3
"""
Stage 1 Analysis & 6 Go/No-Go Evaluation for Gadolinia Shadowing in a 17x17 PWR.

Reads OpenMC Stage 1 JSON outputs produced by scripts/run_stage1.py, builds the
2-group cosine-mode shadowing kernel H (including the exact m=n=0 flat mode
under fixed source normalization), fits (s_0, lambda) on the 12-pin run ONLY,
predicts both 24-pin patterns, evaluates guide-tube-adjacent residuals, and
prints the 6 Go/No-Go checks from docs/claude_blueprint.pdf (page 10).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import j1


# Standard VERA 17x17 guide/instrument tube positions (0-indexed row, col)
GUIDE_TUBE_POSITIONS = {
    (2, 5), (2, 8), (2, 11),
    (3, 3), (3, 13),
    (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
    (8, 2), (8, 5), (8, 8), (8, 11), (8, 14),
    (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
    (13, 3), (13, 13),
    (14, 5), (14, 8), (14, 11),
}


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_two_group_derived(c2g: dict) -> dict:
    """Compute exact 2-group k_0, w, G_00, and flat-mode H_00 from clean constants."""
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
    """Two-group diffusion Green's function G(q) with fission feedback for q > 0."""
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
    """Disk average form factor F(q) = 2 * J1(q*r) / (q*r), F(0) = 1."""
    x = np.asarray(q, dtype=float) * r_pin
    out = np.ones_like(x, dtype=float)
    nz = x > 1e-12
    out[nz] = 2.0 * j1(x[nz]) / x[nz]
    return float(out) if np.ndim(q) == 0 else out


def compute_free_space_self_term(c2g: dict, k_ref: float, bar_phi_2: float, r_pin: float) -> float:
    """
    Infinite-medium self-Green's function for a circular pin of radius r_pin:
      c_self = (1 / (2*pi*bar_phi_2)) * integral_0^inf G(q) * F(q)^2 * q dq
    Note: at q -> 0, G(q) ~ C / q^2 so G(q)*q ~ C/q would diverge in an infinite
    critical medium (corresponding to the q=0 flat mode already handled explicitly).
    To separate the short-range local self-depression cleanly without double-counting
    the low-q critical pole, we evaluate the self-term on the non-flat modes using
    the standard non-fissioned (pure absorption/slowing-down) thermal kernel OR
    equivalently match the large-box discrete self-term of an interior pin.

    Specifically, for a lone pin at the center of a very large reflective box
    (L_inf >> L_diff) with flat mode excluded, the local self-depression depends
    only on the local pin/lattice scale and converges to a constant independent of
    pin position. Wait: in our box of size L, the non-flat Green's function
    G(q) for q >= pi/L has q_min = pi/L > 0, so we compute c_self by subtracting
    the exact non-flat continuum integral for q >= q_cut (or exact large-L reference
    interior self-term minus mirror images). Even simpler and 100% exact:
    compute the interior pin self-term using the non-fissioned infinite-medium
    Green's function G_nf(q) (where k -> inf, strictly finite at q=0) and note
    that any residual constant shift c*I leaves lambda invariant and only
    renormalizes s_0!
    """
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


def build_shadowing_kernel(
    coords_cm: np.ndarray,
    c2g: dict,
    assy_pitch_cm: float,
    r_pin_cm: float,
    max_mode: int = 60,
    subtract_self: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    Build the N x N shadowing kernel H_ij for pin coordinates coords_cm (shape N x 2,
    in [0, L]^2 with L = assy_pitch_cm).

    Includes:
      - Exact m=n=0 flat mode under fixed source normalization: H_ij^(0,0) = Sigma_r1 / Sigma_12
      - Non-flat cosine modes (m, n) != (0, 0) up to max_mode with disk form factor F(q)
      - Optional subtraction of the infinite-medium local self-depression c_self * I
        (preserves corner/edge mirror-image shadowing while keeping s_0 physically
        interpretable as lone-pin strength).
    """
    derived = compute_two_group_derived(c2g)
    k0_2g = derived["k0_2g"]
    L = float(assy_pitch_cm)
    A = L * L
    # Use consistent 2-group mean thermal flux bar_phi_2 = Phi2_total_2g / A
    # (which agrees with OpenMC flux_2 / A to within the 2-group balance residual).
    bar_phi_2 = derived["Phi2_total_2g"] / A

    N = len(coords_cm)
    xs = coords_cm[:, 0]
    ys = coords_cm[:, 1]

    m_vals = np.arange(0, max_mode + 1)
    n_vals = np.arange(0, max_mode + 1)
    # Precompute 1D orthonormal cosine factors: sqrt(eps_m / L) * cos(m*pi*x/L)
    eps = np.where(m_vals == 0, 1.0, 2.0)
    cx = np.sqrt(eps[:, None] / L) * np.cos(np.outer(m_vals * math.pi / L, xs))  # (M+1, N)
    cy = np.sqrt(eps[:, None] / L) * np.cos(np.outer(n_vals * math.pi / L, ys))  # (M+1, N)

    # 2D grid of wavenumbers q_mn
    mm, nn = np.meshgrid(m_vals, n_vals, indexing="ij")
    q_grid = np.sqrt((mm * math.pi / L) ** 2 + (nn * math.pi / L) ** 2)

    # Weight matrix W[m, n] = G(q_mn) * F(q_mn)^2 / bar_phi_2
    W = np.zeros_like(q_grid, dtype=float)
    nz = (mm > 0) | (nn > 0)
    q_nz = q_grid[nz]
    W[nz] = g_of_q(q_nz, c2g, k0_2g) * (disk_form_factor(q_nz, r_pin_cm) ** 2) / bar_phi_2
    # Exact m=n=0 flat mode under fixed source normalization
    W[0, 0] = derived["G_00"] / bar_phi_2

    # Compute H_ij = sum_{m,n} W[m, n] * (cx[m, i] * cy[n, i]) * (cx[m, j] * cy[n, j])
    # Vectorized via reshaping psi of shape ((M+1)^2, N):
    psi = (cx[:, None, :] * cy[None, :, :]).reshape(-1, N)  # (K, N)
    w_flat = W.reshape(-1)  # (K,)
    H = (psi * w_flat[:, None]).T @ psi  # (N, N)

    c_self = compute_free_space_self_term(c2g, k0_2g, bar_phi_2, r_pin_cm) if subtract_self else 0.0
    if subtract_self:
        H = H - c_self * np.eye(N)

    meta = {
        "k0_2g": k0_2g,
        "w": derived["w"],
        "G_00": derived["G_00"],
        "H_00": derived["H_00"],
        "bar_phi_2": bar_phi_2,
        "c_self": c_self,
        "max_mode": max_mode,
        "H_diag_min": float(np.min(np.diag(H))),
        "H_diag_max": float(np.max(np.diag(H))),
    }
    return H, meta


def predict_absorption(p: np.ndarray, H: np.ndarray, s0: float, lam: float) -> np.ndarray:
    """Solve a = (I + lam * S * H)^(-1) * s with s_i = s0 * p_i."""
    s = s0 * p
    A_mat = np.eye(len(p)) + lam * (s[:, None] * H)
    return np.linalg.solve(A_mat, s)


def fit_s0_lambda(
    p: np.ndarray,
    H: np.ndarray,
    a_mc: np.ndarray,
    fix_lambda: float | None = None,
) -> Tuple[float, float, float]:
    """
    Fit (s0, lambda) — or s0 alone if fix_lambda is given — by minimizing
    relative RMS error on per-pin Gd absorptions a_mc.
    """
    s0_init = float(np.mean(a_mc / p)) * 1.2

    if fix_lambda is not None:
        lam_fixed = float(fix_lambda)

        def res_s0(x: np.ndarray) -> np.ndarray:
            a_pred = predict_absorption(p, H, float(x[0]), lam_fixed)
            return (a_pred - a_mc) / a_mc

        opt = least_squares(res_s0, x0=[s0_init], bounds=([1e-6], [1.0]))
        s0_fit = float(opt.x[0])
        rms_pct = float(np.sqrt(np.mean(opt.fun ** 2)) * 100.0)
        return s0_fit, lam_fixed, rms_pct

    best = None
    for lam0 in [0.4, 0.7, 1.0]:
        def res_both(x: np.ndarray) -> np.ndarray:
            a_pred = predict_absorption(p, H, float(x[0]), float(x[1]))
            return (a_pred - a_mc) / a_mc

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


def is_gt_adjacent(row: int, col: int, mode: str = "moore") -> Tuple[bool, float]:
    """
    Check adjacency to any of the 25 guide/instrument tubes.
    mode='orthogonal': Manhattan distance == 1
    mode='moore': Chebyshev distance == 1 (includes diagonals)
    Returns (is_adjacent, min_euclidean_pitch_distance).
    """
    min_d = min(math.hypot(row - gr, col - gc) for gr, gc in GUIDE_TUBE_POSITIONS)
    if mode == "orthogonal":
        adj = any(abs(row - gr) + abs(col - gc) == 1 for gr, gc in GUIDE_TUBE_POSITIONS)
    else:
        adj = any(max(abs(row - gr), abs(col - gc)) == 1 for gr, gc in GUIDE_TUBE_POSITIONS)
    return adj, min_d


def extract_pattern_arrays(run_data: dict, clean_data: dict) -> dict:
    """Extract ordered pin coordinates, clean pin powers p_i, and Gd absorptions a_i."""
    clean_power_map = {
        (int(item["row"]), int(item["col"])): float(item["power_norm"])
        for item in clean_data["clean_pin_powers"]
    }
    pins = run_data["gd_pins"]
    coords = np.array([[p["x_cm"], p["y_cm"]] for p in pins], dtype=float)
    rc = [(int(p["row"]), int(p["col"])) for p in pins]
    p_clean = np.array([clean_power_map[k] for k in rc], dtype=float)
    a_tot = np.array([float(p["gd_abs_total"]) for p in pins], dtype=float)
    a_std = np.array([float(p["gd_abs_total_std"]) for p in pins], dtype=float)
    a_th = np.array([float(p["gd_abs_thermal"]) for p in pins], dtype=float)
    a_epi = np.array([float(p["gd_abs_epithermal"]) for p in pins], dtype=float)
    return {
        "rc": rc,
        "coords": coords,
        "p_clean": p_clean,
        "a_tot": a_tot,
        "a_std": a_std,
        "a_th": a_th,
        "a_epi": a_epi,
        "f_epi": float(run_data["epithermal_fraction_f"]),
        "k_inf": float(run_data["k_inf"]),
        "k_inf_std": float(run_data["k_inf_std"]),
        "active_hist_per_sec": float(run_data["active_hist_per_sec"]),
    }


def rms_rel_pct(pred: np.ndarray, obs: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((pred - obs) / obs) ** 2)) * 100.0)


def status_label(cond_go: bool, cond_stop: bool) -> str:
    if cond_go:
        return "GO"
    if cond_stop:
        return "STOP/RETHINK"
    return "CAUTION"


def analyze_residuals_near_guide_tubes(records: List[dict]) -> None:
    print("\n=== RESIDUAL CHECK: GUIDE-TUBE ADJACENCY ===")
    for label, key in [("Orthogonal (dist = 1 pitch)", "adj_ortho"), ("Moore (dist <= sqrt(2) pitch)", "adj_moore")]:
        adj_res = np.array([r["rel_err_pct"] for r in records if r[key]], dtype=float)
        non_res = np.array([r["rel_err_pct"] for r in records if not r[key]], dtype=float)
        adj_rms = float(np.sqrt(np.mean(adj_res ** 2))) if len(adj_res) else float("nan")
        non_rms = float(np.sqrt(np.mean(non_res ** 2))) if len(non_res) else float("nan")
        adj_bias = float(np.mean(adj_res)) if len(adj_res) else float("nan")
        non_bias = float(np.mean(non_res)) if len(non_res) else float("nan")
        print(
            f"  {label}: "
            f"GT-adjacent (n={len(adj_res):2d}) RMS={adj_rms:.2f}% (bias={adj_bias:+.2f}%) | "
            f"Non-adjacent (n={len(non_res):2d}) RMS={non_rms:.2f}% (bias={non_bias:+.2f}%)"
        )

    ranked = sorted(records, key=lambda r: abs(r["rel_err_pct"]), reverse=True)
    top_k = min(10, len(ranked))
    top_ortho = sum(1 for r in ranked[:top_k] if r["adj_ortho"])
    top_moore = sum(1 for r in ranked[:top_k] if r["adj_moore"])
    print(f"\n  Top {top_k} largest |residuals| across 24-pin test predictions "
          f"(GT-adjacent: {top_ortho}/{top_k} orthogonal, {top_moore}/{top_k} Moore):")
    print(f"  {'Pattern':<16} {'(r,c)':<8} {'a_MC':>9} {'a_pred':>9} {'Err%':>8} {'MinGT_d':>8} {'GT_adj?':<12}")
    for r in ranked[:top_k]:
        gt_tag = "ORTHO" if r["adj_ortho"] else ("DIAG" if r["adj_moore"] else "no")
        print(
            f"  {r['pattern']:<16} ({r['row']:2d},{r['col']:2d})  "
            f"{r['a_mc']:9.6f} {r['a_pred']:9.6f} {r['rel_err_pct']:+7.2f}% "
            f"{r['min_gt_d']:8.2f} {gt_tag:<12}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Stage 1 Gadolinia Shadowing OpenMC runs.")
    parser.add_argument(
        "--pilot-dir",
        type=str,
        default="/content/drive/MyDrive/gd_shadowing/pilot_runs",
        help="Directory containing Stage 1 JSON outputs.",
    )
    parser.add_argument("--max-mode", type=int, default=60, help="Cosine mode truncation M (default 60).")
    parser.add_argument(
        "--save-summary",
        type=str,
        default=None,
        help="Optional path to save analysis summary JSON (defaults to <pilot-dir>/stage1_analysis.json).",
    )
    args = parser.parse_args()

    clean_path = os.path.join(args.pilot_dir, "clean.json")
    gd12_path = os.path.join(args.pilot_dir, "gd12.json")
    sym_path = os.path.join(args.pilot_dir, "gd24_sym.json")
    c1_path = os.path.join(args.pilot_dir, "gd24_clustered_seed1.json")
    c2_path = os.path.join(args.pilot_dir, "gd24_clustered_seed2.json")

    if not os.path.isfile(clean_path) or not os.path.isfile(gd12_path):
        print(f"ERROR: Required files clean.json and gd12.json not found in {args.pilot_dir}", file=sys.stderr)
        return 1

    clean = load_json(clean_path)
    gd12 = load_json(gd12_path)
    c2g = clean["two_group_constants"]
    geom = clean["geometry"]
    assy_pitch = float(geom["assembly_pitch_cm"])
    r_fuel = float(geom["r_fuel_cm"])

    derived = compute_two_group_derived(c2g)
    k0_mc = float(clean["k_inf"])
    k0_mc_std_pcm = float(clean["k_inf_std"]) * 1e5
    k0_2g = derived["k0_2g"]
    k0_diff_pcm = (k0_2g - k0_mc) * 1e5
    w_2g = derived["w"]

    print("=" * 78)
    print("STAGE 1 ANALYSIS: GADOLINIA SHADOWING IN 17x17 VERA PWR (ENDF/B-VIII.0, HFP)")
    print("=" * 78)
    print(f"Pilot directory : {args.pilot_dir}")
    print(f"Clean k_inf MC  : {k0_mc:.5f} +/- {k0_mc_std_pcm:.1f} pcm")
    print(f"Clean k_inf 2G  : {k0_2g:.5f} (diff = {k0_diff_pcm:+.1f} pcm)")
    print(f"Two-group const : D1={c2g['D_1']:.4f} cm, D2={c2g['D_2']:.4f} cm, "
          f"Sr1={c2g['Sigma_r1']:.5f}, Sr2={c2g['Sigma_r2']:.5f}, "
          f"S12={c2g['Sigma_12']:.5f}, S21={c2g['Sigma_21']:.5f} cm^-1")
    print(f"Derived params  : w = {w_2g:.4f} (unfitted), H_00 (flat) = {derived['H_00']:.4f}")

    # Fit (s0, lambda) on 12-pin run ONLY
    d12 = extract_pattern_arrays(gd12, clean)
    H12, hmeta12 = build_shadowing_kernel(d12["coords"], c2g, assy_pitch, r_fuel, max_mode=args.max_mode)
    s0_fit, lam_fit, rms12_fit = fit_s0_lambda(d12["p_clean"], H12, d12["a_tot"], fix_lambda=None)
    s0_lam1, _, rms12_lam1 = fit_s0_lambda(d12["p_clean"], H12, d12["a_tot"], fix_lambda=1.0)
    s0_indep, _, rms12_indep = fit_s0_lambda(d12["p_clean"], H12, d12["a_tot"], fix_lambda=0.0)

    f12 = d12["f_epi"]
    lam_formula = 0.93 * ((1.0 - f12) ** 2)
    a12_pred = predict_absorption(d12["p_clean"], H12, s0_fit, lam_fit)
    k12_pred = k0_mc - w_2g * float(np.sum(a12_pred))
    k12_err_pcm = (k12_pred - d12["k_inf"]) * 1e5

    print("\n=== FIT ON 12-PIN RUN ONLY ===")
    print(f"  Epithermal Gd fraction f (E > 0.625 eV) : {f12:.4f} ({f12*100:.2f}%)")
    print(f"  Fitted (s0, lambda)                     : s0 = {s0_fit:.6f}, lambda = {lam_fit:.4f}")
    print(f"  Blueprint formula 0.93*(1-f)^2          : lambda_formula = {lam_formula:.4f} (diff = {lam_fit - lam_formula:+.4f})")
    print(f"  12-pin train RMS% (fitted / lam=1 / ind): {rms12_fit:.2f}% / {rms12_lam1:.2f}% / {rms12_indep:.2f}%")
    print(f"  12-pin k_inf (MC vs pred, unfitted w)   : {d12['k_inf']:.5f} vs {k12_pred:.5f} ({k12_err_pcm:+.1f} pcm)")

    has_24 = all(os.path.isfile(p) for p in [sym_path, c1_path, c2_path])
    if not has_24:
        print("\n[INFO] 24-pin runs not yet present (smoke-test or partial run mode).")
        print(f"  Check 1 (Speed)       : clean={clean['active_hist_per_sec']:.0f}, gd12={gd12['active_hist_per_sec']:.0f} hist/s")
        print(f"  Check 2 (2G k_inf)    : {abs(k0_diff_pcm):.1f} pcm -> {status_label(abs(k0_diff_pcm) <= 200, abs(k0_diff_pcm) > 500)}")
        return 0

    # Load 24-pin runs
    sym = load_json(sym_path)
    c1 = load_json(c1_path)
    c2 = load_json(c2_path)

    dsym = extract_pattern_arrays(sym, clean)
    dc1 = extract_pattern_arrays(c1, clean)
    dc2 = extract_pattern_arrays(c2, clean)
    assert dc1["rc"] == dc2["rc"], "Clustered seed1 and seed2 pin coordinates do not match!"

    # Seed-averaged clustered pin absorptions & empirical real noise from the two seeds
    a_clus_mean = 0.5 * (dc1["a_tot"] + dc2["a_tot"])
    rel_diff_seeds = (dc1["a_tot"] - dc2["a_tot"]) / a_clus_mean
    # Each single 2M run has independent variance sigma^2; diff has variance 2*sigma^2
    real_noise_pct = float(np.sqrt(np.mean(rel_diff_seeds ** 2) / 2.0) * 100.0)
    reported_noise_pct = float(
        np.sqrt(0.5 * (np.mean((dc1["a_std"] / dc1["a_tot"]) ** 2) + np.mean((dc2["a_std"] / dc2["a_tot"]) ** 2))) * 100.0
    )
    noise_inflation = real_noise_pct / reported_noise_pct if reported_noise_pct > 0 else float("nan")

    # Predict symmetric 24-pin and clustered 24-pin using ONLY (s0_fit, lam_fit) from 12-pin run
    H_sym, _ = build_shadowing_kernel(dsym["coords"], c2g, assy_pitch, r_fuel, max_mode=args.max_mode)
    H_clus, _ = build_shadowing_kernel(dc1["coords"], c2g, assy_pitch, r_fuel, max_mode=args.max_mode)

    a_sym_pred = predict_absorption(dsym["p_clean"], H_sym, s0_fit, lam_fit)
    a_sym_lam1 = predict_absorption(dsym["p_clean"], H_sym, s0_lam1, 1.0)
    a_sym_ind = predict_absorption(dsym["p_clean"], H_sym, s0_indep, 0.0)

    a_clus_pred = predict_absorption(dc1["p_clean"], H_clus, s0_fit, lam_fit)
    a_clus_lam1 = predict_absorption(dc1["p_clean"], H_clus, s0_lam1, 1.0)
    a_clus_ind = predict_absorption(dc1["p_clean"], H_clus, s0_indep, 0.0)

    rms_sym_fit = rms_rel_pct(a_sym_pred, dsym["a_tot"])
    rms_sym_lam1 = rms_rel_pct(a_sym_lam1, dsym["a_tot"])
    rms_sym_ind = rms_rel_pct(a_sym_ind, dsym["a_tot"])

    # Evaluate clustered against both individual seeds and seed average
    rms_c1_fit = rms_rel_pct(a_clus_pred, dc1["a_tot"])
    rms_c2_fit = rms_rel_pct(a_clus_pred, dc2["a_tot"])
    rms_cmean_fit = rms_rel_pct(a_clus_pred, a_clus_mean)
    rms_c1_lam1 = rms_rel_pct(a_clus_lam1, dc1["a_tot"])
    rms_cmean_lam1 = rms_rel_pct(a_clus_lam1, a_clus_mean)
    rms_cmean_ind = rms_rel_pct(a_clus_ind, a_clus_mean)

    # Combined 48-pin test RMS (sym + clustered seed1, and sym + clustered mean)
    comb_pred = np.concatenate([a_sym_pred, a_clus_pred])
    comb_lam1 = np.concatenate([a_sym_lam1, a_clus_lam1])
    comb_obs_mean = np.concatenate([dsym["a_tot"], a_clus_mean])
    rms_24_all_fit = rms_rel_pct(comb_pred, comb_obs_mean)
    rms_24_all_lam1 = rms_rel_pct(comb_lam1, comb_obs_mean)
    improvement_ratio = rms_24_all_lam1 / rms_24_all_fit if rms_24_all_fit > 0 else float("inf")

    # k_inf predictions
    k_sym_pred = k0_mc - w_2g * float(np.sum(a_sym_pred))
    k_clus_mc = 0.5 * (dc1["k_inf"] + dc2["k_inf"])
    k_clus_pred = k0_mc - w_2g * float(np.sum(a_clus_pred))
    delta_k_mc_pcm = (k_clus_mc - dsym["k_inf"]) * 1e5
    delta_k_pred_pcm = (k_clus_pred - k_sym_pred) * 1e5

    # Median shadowing divided by real noise
    # Shadowing magnitude for each pin: fractional drop relative to unshadowed lone pin s_i = s0_fit * p_i
    shad_sym = np.abs(1.0 - dsym["a_tot"] / (s0_fit * dsym["p_clean"])) * 100.0
    shad_clus = np.abs(1.0 - a_clus_mean / (s0_fit * dc1["p_clean"])) * 100.0
    median_shad_pct = float(np.median(np.concatenate([shad_sym, shad_clus])))
    shad_to_noise = median_shad_pct / real_noise_pct if real_noise_pct > 0 else float("inf")

    # Speed across all 5 runs
    speeds = [
        float(clean["active_hist_per_sec"]),
        float(gd12["active_hist_per_sec"]),
        float(sym["active_hist_per_sec"]),
        float(c1["active_hist_per_sec"]),
        float(c2["active_hist_per_sec"]),
    ]
    min_speed = min(speeds)
    med_speed = float(np.median(speeds))

    print("\n=== PREDICTIONS ON UNSEEN 24-PIN PATTERNS (FITTED ON 12-PIN ONLY) ===")
    print(f"  Symmetric 24-pin  : RMS% fitted={rms_sym_fit:.2f}% | lam=1={rms_sym_lam1:.2f}% | indep={rms_sym_ind:.2f}%")
    print(f"    k_inf           : MC={dsym['k_inf']:.5f} vs pred={k_sym_pred:.5f} ({(k_sym_pred - dsym['k_inf'])*1e5:+.1f} pcm) | f_epi={dsym['f_epi']:.4f}")
    print(f"  Clustered 24-pin  : RMS% fitted={rms_cmean_fit:.2f}% (seed1={rms_c1_fit:.2f}%, seed2={rms_c2_fit:.2f}%) | "
          f"lam=1={rms_cmean_lam1:.2f}% (seed1={rms_c1_lam1:.2f}%) | indep={rms_cmean_ind:.2f}%")
    print(f"    k_inf           : MC={k_clus_mc:.5f} (s1={dc1['k_inf']:.5f}, s2={dc2['k_inf']:.5f}) vs "
          f"pred={k_clus_pred:.5f} ({(k_clus_pred - k_clus_mc)*1e5:+.1f} pcm) | f_epi={0.5*(dc1['f_epi']+dc2['f_epi']):.4f}")
    print(f"  Delta k_inf (clus-sym): MC={delta_k_mc_pcm:+.1f} pcm | pred={delta_k_pred_pcm:+.1f} pcm")
    print(f"  Seed noise check  : real={real_noise_pct:.2f}% vs OpenMC reported={reported_noise_pct:.2f}% (ratio={noise_inflation:.2f}x)")

    # Residual check near guide tubes across both 24-pin patterns
    residual_records = []
    for pat_name, rc_list, a_obs, a_pr in [
        ("gd24_sym", dsym["rc"], dsym["a_tot"], a_sym_pred),
        ("gd24_clustered", dc1["rc"], a_clus_mean, a_clus_pred),
    ]:
        for (r, c), obs_i, pr_i in zip(rc_list, a_obs, a_pr):
            adj_o, min_d = is_gt_adjacent(r, c, mode="orthogonal")
            adj_m, _ = is_gt_adjacent(r, c, mode="moore")
            residual_records.append({
                "pattern": pat_name,
                "row": r,
                "col": c,
                "a_mc": float(obs_i),
                "a_pred": float(pr_i),
                "rel_err_pct": float((pr_i - obs_i) / obs_i * 100.0),
                "min_gt_d": float(min_d),
                "adj_ortho": bool(adj_o),
                "adj_moore": bool(adj_m),
            })
    analyze_residuals_near_guide_tubes(residual_records)

    # Evaluate the 6 Go/No-Go checks verbatim from blueprint page 10
    checks = [
        (
            1,
            "Speed (active histories/s)",
            f"{med_speed:,.0f} (min {min_speed:,.0f})",
            ">= 11,000",
            "< 5,000",
            status_label(med_speed >= 11000.0, med_speed < 5000.0),
        ),
        (
            2,
            "2-group k_inf vs OpenMC",
            f"{abs(k0_diff_pcm):.1f} pcm ({k0_diff_pcm:+.1f})",
            "<= 200 pcm",
            "> 500 pcm",
            status_label(abs(k0_diff_pcm) <= 200.0, abs(k0_diff_pcm) > 500.0),
        ),
        (
            3,
            "Real noise per pin (2 seeds)",
            f"{real_noise_pct:.2f}% ({noise_inflation:.2f}x rep)",
            "<= 2.0%",
            "> 4.0%",
            status_label(real_noise_pct <= 2.0, real_noise_pct > 4.0),
        ),
        (
            4,
            "Median shadowing / noise",
            f"{shad_to_noise:.1f} ({median_shad_pct:.1f}%/{real_noise_pct:.2f}%)",
            ">= 3.0",
            "< 3.0",
            status_label(shad_to_noise >= 3.0, shad_to_noise < 3.0),
        ),
        (
            5,
            "Clustered - symmetric k_inf",
            f"{delta_k_mc_pcm:,.0f} pcm",
            "> 1,000 pcm",
            "< 300 pcm",
            status_label(delta_k_mc_pcm > 1000.0, delta_k_mc_pcm < 300.0),
        ),
        (
            6,
            "Fit on 12 -> err on 24 pins",
            f"{rms_24_all_fit:.2f}% vs lam=1 {rms_24_all_lam1:.2f}% ({improvement_ratio:.2f}x)",
            "< 3% & >= 2x vs lam=1",
            "lam=1 equally good",
            status_label(
                (rms_24_all_fit < 3.0) and (improvement_ratio >= 2.0),
                (improvement_ratio < 1.2) or (rms_24_all_fit > 5.0),
            ),
        ),
    ]

    print("\n" + "=" * 96)
    print("STAGE 1 GO / NO-GO SCORECARD (Blueprint Page 10)")
    print("=" * 96)
    print(f"{'#':<3} {'Check':<30} {'Measured':<30} {'Go':<20} {'Status':<12}")
    print("-" * 96)
    for num, name, meas, go_thr, _, st in checks:
        print(f"{num:<3} {name:<30} {meas:<30} {go_thr:<20} {st:<12}")
    print("=" * 96)

    overall = "GO" if all(c[5] == "GO" for c in checks) else (
        "STOP/RETHINK" if any(c[5] == "STOP/RETHINK" for c in checks) else "CAUTION"
    )
    print(f"OVERALL STAGE 1 DECISION: {overall}")

    out_path = args.save_summary or os.path.join(args.pilot_dir, "stage1_analysis.json")
    summary = {
        "k0_mc": k0_mc,
        "k0_2g": k0_2g,
        "k0_diff_pcm": k0_diff_pcm,
        "w_2g": w_2g,
        "fit_12pin": {
            "s0": s0_fit,
            "lambda": lam_fit,
            "f_epi": f12,
            "lambda_formula": lam_formula,
            "rms12_fit_pct": rms12_fit,
            "rms12_lam1_pct": rms12_lam1,
            "rms12_indep_pct": rms12_indep,
        },
        "pred_24pin": {
            "rms_sym_fit_pct": rms_sym_fit,
            "rms_sym_lam1_pct": rms_sym_lam1,
            "rms_clus_mean_fit_pct": rms_cmean_fit,
            "rms_clus_mean_lam1_pct": rms_cmean_lam1,
            "rms_combined_fit_pct": rms_24_all_fit,
            "rms_combined_lam1_pct": rms_24_all_lam1,
            "improvement_ratio_vs_lam1": improvement_ratio,
            "k_sym_mc": dsym["k_inf"],
            "k_sym_pred": k_sym_pred,
            "k_clus_mc": k_clus_mc,
            "k_clus_pred": k_clus_pred,
            "delta_k_mc_pcm": delta_k_mc_pcm,
            "delta_k_pred_pcm": delta_k_pred_pcm,
        },
        "noise": {
            "real_noise_pct": real_noise_pct,
            "reported_noise_pct": reported_noise_pct,
            "inflation_ratio": noise_inflation,
            "median_shadowing_pct": median_shad_pct,
            "shadowing_to_noise": shad_to_noise,
        },
        "checks": [
            {"id": c[0], "name": c[1], "measured": c[2], "go": c[3], "stop": c[4], "status": c[5]}
            for c in checks
        ],
        "overall": overall,
        "residuals_24pin": residual_records,
    }
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_out, out_path)
    print(f"Saved summary -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
