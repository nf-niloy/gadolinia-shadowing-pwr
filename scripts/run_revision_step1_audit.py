#!/usr/bin/env python3
"""
Revision Step 1: Zero-OpenMC Statistical, Baseline & Physics-Consistency Audit.

Executes all Q1 referee statistical, baseline, and physics-consistency audits
strictly from the locked Stage 3A/3B/3C compiled dataset and exact model
definitions (ZERO new OpenMC runs, ZERO data leakage):

  M1: Leave-One-Regime-Out (LORO) lambda(f_epi) scaling, bootstrap 95% CIs,
      Jacobian + layout-clustered parameter SEs & (s0, lambda) correlations,
      and strictly LORO 1-parameter affine OOD re-scoring.
  M2: Stronger baselines & matched 1-shot capacity:
      - Empirical free-decay-length kernels H_emp(L_eff) (3 variants)
      - Direct Pure GBDT + Kernel Features control (no multiplicative residual)
      - Matched 2-parameter log-linear 1-shot recalibration for Pure ML/GNN/GP
  M3: Layout-level paired cluster bootstrap (10,000 reps) 95% CIs & paired
      permutation p-values across 5-fold CV, Test A (All & Clustered), and
      All-11 OOD 1-shot; signed sum(a_i) bias & unfitted-w error cancellation;
      exact excess-variance reductions; Test A worst-pin max/p95/p99 errors.
  M5 & M7: Reactivity (Delta rho) accounting for 10k screening & 24-pin shifts;
      cosine-mode cutoff convergence (M in {20, 40, 60, 80, 100});
      disk vs surface-ring J_0 form-factor sensitivity;
      positivity & conditioning of (I + lambda S H) across 354 runs & 10k layouts;
      clean pin power p_i spread & exact 2x2 thermal vs epithermal worth split.
  M8: Chi-square, pin-bootstrap, and pair-clustered bootstrap 95% CIs on the
      1.160% MC noise floor, propagated into excess-variance reduction %.

Saves lightweight structured JSON to results/revision_step1_audit.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import j0, j1
from scipy.stats import chi2, spearmanr, t as student_t
from sklearn.ensemble import GradientBoostingRegressor
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from run_stage3b_benchmarks import (
    ASSY_PITCH_CM,
    FUEL_PINS,
    GUIDE_TUBE_POSITIONS,
    MC_K_NOISE_PCM,
    MC_NOISE_FLOOR_PCT,
    PIN_PITCH_CM,
    PIN_TO_IDX,
    REGIME_ORDER,
    R_FUEL_CM,
    SEEDS_3,
    HybridGBDTModel,
    HybridGNNModel,
    HybridRidgeModel,
    PureGBDTModel,
    PureGNNModel,
    PureGPModel,
    PureMLPModel,
    aggregate_seed_metrics,
    build_full_264_kernel,
    build_hybrid_local_features,
    compute_metrics,
    compute_two_group_derived,
    disk_form_factor,
    fit_1shot_multiplicative_scale,
    fit_physics_parameters,
    g_of_q,
    map_test_a_family,
    pin_rc_to_box_xy,
    predict_physics_absorption,
    prepare_run,
    reflective_pairwise_distances_cm,
)
from run_stage3c_ablation_screening import (
    build_264_lookup_tables,
    eval_batch_physics_and_hybrid_features,
    generate_10k_n16_candidates,
)

N_BOOT = 10000
BOOT_SEED = 20260501


# =============================================================================
# M1: Jacobian SEs, LORO lambda(f_epi) Scaling, Bootstrap CIs & LORO OOD
# =============================================================================
def fit_regime_with_uncertainty(run_objs: Sequence[dict]) -> dict:
    """Fit (s0, lambda) and compute both Gauss-Newton and layout-clustered SEs."""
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
    s2 = float(np.sum(res ** 2) / dof)

    jtj = J.T @ J
    jtj_inv = np.linalg.inv(jtj)
    cov_gn = s2 * jtj_inv
    se_s0_gn = float(math.sqrt(max(cov_gn[0, 0], 0.0)))
    se_lam_gn = float(math.sqrt(max(cov_gn[1, 1], 0.0)))
    corr_gn = float(cov_gn[0, 1] / max(se_s0_gn * se_lam_gn, 1e-18))

    # Layout-clustered Huber-White sandwich covariance (G / (G - 1) finite-sample adj)
    meat = np.zeros((2, 2), dtype=float)
    offset = 0
    for r in run_objs:
        m = r["n_pins"]
        J_g = J[offset:offset + m]
        r_g = res[offset:offset + m]
        u_g = J_g.T @ r_g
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

    return {
        "n_runs": n_runs,
        "n_pins": n_pins,
        "s0": s0_hat,
        "lambda": lam_hat,
        "pin_rms_pct": float(np.sqrt(np.mean(res ** 2)) * 100.0),
        "se_s0_gn": se_s0_gn,
        "se_lam_gn": se_lam_gn,
        "corr_s0_lam_gn": corr_gn,
        "se_s0_cluster": se_s0_cl,
        "se_lam_cluster": se_lam_cl,
        "corr_s0_lam_cluster": corr_cl,
    }


def fit_affine_ols(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    A = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), float(coef[1])


def analyze_loro_lambda_scaling(regime_fits: List[dict], subset_cids: Sequence[str], name: str, rng: np.random.Generator) -> dict:
    sub = [r for r in regime_fits if r["condition_id"] in subset_cids]
    cids = [r["condition_id"] for r in sub]
    x = np.array([(1.0 - r["f_epi"]) ** 2 for r in sub], dtype=float)
    y = np.array([r["lambda"] for r in sub], dtype=float)
    K = len(sub)

    # Full in-sample affine & origin
    a_full, b_full = fit_affine_ols(x, y)
    y_hat_aff = a_full + b_full * x
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_in_aff = float(1.0 - np.sum((y - y_hat_aff) ** 2) / ss_tot)
    rmse_in_aff = float(np.sqrt(np.mean((y - y_hat_aff) ** 2)))

    c_full = float(np.dot(x, y) / np.dot(x, x))
    y_hat_orig = c_full * x
    r2_in_orig = float(1.0 - np.sum((y - y_hat_orig) ** 2) / ss_tot)
    rmse_in_orig = float(np.sqrt(np.mean((y - y_hat_orig) ** 2)))

    # Analytical OLS standard errors & t-interval 95% CIs
    A = np.column_stack([np.ones(K), x])
    s2 = float(np.sum((y - y_hat_aff) ** 2) / max(K - 2, 1))
    cov_ols = s2 * np.linalg.inv(A.T @ A)
    se_a = float(math.sqrt(cov_ols[0, 0]))
    se_b = float(math.sqrt(cov_ols[1, 1]))
    t_crit = float(student_t.ppf(0.975, df=max(K - 2, 1)))

    # Exact Leave-One-Regime-Out (LORO)
    loro_preds_aff = np.zeros(K, dtype=float)
    loro_preds_orig = np.zeros(K, dtype=float)
    loro_rows = []
    loro_coefs_by_cid: Dict[str, Tuple[float, float]] = {}

    for i in range(K):
        mask = np.ones(K, dtype=bool)
        mask[i] = False
        ai, bi = fit_affine_ols(x[mask], y[mask])
        ci = float(np.dot(x[mask], y[mask]) / np.dot(x[mask], x[mask]))
        loro_preds_aff[i] = ai + bi * x[i]
        loro_preds_orig[i] = ci * x[i]
        loro_coefs_by_cid[cids[i]] = (ai, bi)
        loro_rows.append({
            "condition_id": cids[i],
            "f_epi": round(float(sub[i]["f_epi"]), 5),
            "x_one_minus_f_sq": round(float(x[i]), 5),
            "lambda_fit": round(float(y[i]), 5),
            "loro_intercept": round(ai, 5),
            "loro_slope": round(bi, 5),
            "lambda_pred_loro_affine": round(float(loro_preds_aff[i]), 5),
            "resid_loro_affine": round(float(y[i] - loro_preds_aff[i]), 5),
            "lambda_pred_loro_origin": round(float(loro_preds_orig[i]), 5),
            "resid_loro_origin": round(float(y[i] - loro_preds_orig[i]), 5),
        })

    r2_loro_aff = float(1.0 - np.sum((y - loro_preds_aff) ** 2) / ss_tot)
    rmse_loro_aff = float(np.sqrt(np.mean((y - loro_preds_aff) ** 2)))
    mae_loro_aff = float(np.mean(np.abs(y - loro_preds_aff)))

    r2_loro_orig = float(1.0 - np.sum((y - loro_preds_orig) ** 2) / ss_tot)
    rmse_loro_orig = float(np.sqrt(np.mean((y - loro_preds_orig) ** 2)))

    # Nonparametric pairs bootstrap (10,000 replicates) for affine intercept, slope, R^2
    boot_a, boot_b, boot_r2 = [], [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, K, size=K)
        xb, yb = x[idx], y[idx]
        if np.std(xb) < 1e-10 or np.std(yb) < 1e-10:
            continue
        ab, bb = fit_affine_ols(xb, yb)
        yhb = ab + bb * xb
        sst = float(np.sum((yb - np.mean(yb)) ** 2))
        boot_a.append(ab)
        boot_b.append(bb)
        boot_r2.append(1.0 - float(np.sum((yb - yhb) ** 2)) / sst)
    boot_a_arr = np.asarray(boot_a, dtype=float)
    boot_b_arr = np.asarray(boot_b, dtype=float)
    boot_r2_arr = np.asarray(boot_r2, dtype=float)

    return {
        "subset_name": name,
        "n_regimes": K,
        "regimes": cids,
        "in_sample_affine": {
            "intercept": round(a_full, 5),
            "slope": round(b_full, 5),
            "r2": round(r2_in_aff, 5),
            "rmse": round(rmse_in_aff, 5),
            "ols_se_intercept": round(se_a, 5),
            "ols_se_slope": round(se_b, 5),
            "ols_ci95_intercept": [round(a_full - t_crit * se_a, 5), round(a_full + t_crit * se_a, 5)],
            "ols_ci95_slope": [round(b_full - t_crit * se_b, 5), round(b_full + t_crit * se_b, 5)],
            "boot_n_valid": int(len(boot_a_arr)),
            "boot_ci95_intercept": [round(float(np.percentile(boot_a_arr, 2.5)), 5), round(float(np.percentile(boot_a_arr, 97.5)), 5)],
            "boot_ci95_slope": [round(float(np.percentile(boot_b_arr, 2.5)), 5), round(float(np.percentile(boot_b_arr, 97.5)), 5)],
            "boot_ci95_r2": [round(float(np.percentile(boot_r2_arr, 2.5)), 5), round(float(np.percentile(boot_r2_arr, 97.5)), 5)],
        },
        "in_sample_origin": {
            "prefactor_c": round(c_full, 5),
            "r2": round(r2_in_orig, 5),
            "rmse": round(rmse_in_orig, 5),
        },
        "loro_affine": {
            "r2": round(r2_loro_aff, 5),
            "rmse": round(rmse_loro_aff, 5),
            "mae": round(mae_loro_aff, 5),
        },
        "loro_origin": {
            "r2": round(r2_loro_orig, 5),
            "rmse": round(rmse_loro_orig, 5),
        },
        "per_regime_loro": loro_rows,
        "_loro_coefs_by_cid": loro_coefs_by_cid,
        "_full_coefs": (a_full, b_full),
    }


def run_m1_audit(
    ds: dict,
    all_runs: Sequence[dict],
    train_cv: Sequence[dict],
    fitted: dict,
    clean_metas: Dict[str, dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    regime_fits = []
    for cid, label, grp in REGIME_ORDER:
        if cid == "nominal_hfp":
            sub_runs = list(train_cv)
        else:
            sub_runs = [r for r in all_runs if r["condition_id"] == cid]
        sum_epi = sum(
            sum(float(p["abs_epithermal"]) for p in raw_by_id[r["run_id"]]["absorber_pins"])
            for r in sub_runs
        )
        sum_tot = sum(
            sum(float(p["abs_total"]) for p in raw_by_id[r["run_id"]]["absorber_pins"])
            for r in sub_runs
        )
        f_epi_wt = sum_epi / sum_tot
        fit = fit_regime_with_uncertainty(sub_runs)
        fit["condition_id"] = cid
        fit["label"] = label
        fit["group"] = grp
        fit["f_epi"] = f_epi_wt
        regime_fits.append(fit)

    fissile_11_cids = [cid for cid, _, _ in REGIME_ORDER[:-1]]  # Nominal + B01..B10
    gd_10_cids = [cid for cid, _, _ in REGIME_ORDER[:10]]       # Nominal + B01..B09

    loro_fissile11 = analyze_loro_lambda_scaling(regime_fits, fissile_11_cids, "11_fissile_regimes", rng)
    loro_gd10 = analyze_loro_lambda_scaling(regime_fits, gd_10_cids, "10_gd_regimes", rng)

    # B11 (non-fissile B4C) out-of-sample residual from both affine laws
    b11 = next(r for r in regime_fits if r["condition_id"] == "b4c2pct")
    x_b11 = (1.0 - b11["f_epi"]) ** 2
    a11, b11_s = loro_fissile11["_full_coefs"]
    a10, b10_s = loro_gd10["_full_coefs"]
    b11_oos = {
        "f_epi": round(b11["f_epi"], 5),
        "x_one_minus_f_sq": round(x_b11, 5),
        "lambda_fit": round(b11["lambda"], 5),
        "pred_from_11fissile": round(a11 + b11_s * x_b11, 5),
        "resid_from_11fissile": round(b11["lambda"] - (a11 + b11_s * x_b11), 5),
        "pred_from_10gd": round(a10 + b10_s * x_b11, 5),
        "resid_from_10gd": round(b11["lambda"] - (a10 + b10_s * x_b11), 5),
    }

    # Re-score Table 5 1-parameter affine-lambda OOD rows using STRICTLY LORO lambda
    # (Explicitly noting f_epi comes from the 1-shot target anchor run, NOT zero-shot!)
    s0_nom = fitted["s0_nom"]
    phi2_nom = clean_metas["A0_clean_nominal"]["bar_phi_2"]
    hr = fitted["M5a_Hybrid_Ridge"]
    hgb_seeds = fitted["M5b_Hybrid_GBDT"]

    def rescore_loro_ood(loro_obj: dict, label_tag: str) -> dict:
        coefs_map = loro_obj["_loro_coefs_by_cid"]
        full_a, full_b = loro_obj["_full_coefs"]
        per_reg: Dict[str, Any] = {}

        for cid, label, grp in REGIME_ORDER[1:]:
            reg_runs = [r for r in all_runs if r["condition_id"] == cid]
            anchor = [r for r in reg_runs if "n12_anchor_stage1" in r["run_id"]][0]
            held = [r for r in reg_runs if "n12_anchor_stage1" not in r["run_id"]]
            cref = anchor["clean_ref"]

            # Strictly LORO coefficients (never fitted on target regime cid!)
            if cid in coefs_map:
                a_k, b_k = coefs_map[cid]
            else:
                # Regime not in training pool (e.g., B10/B11 for 10-Gd, B11 for 11-Fissile) -> already strictly OOS
                a_k, b_k = full_a, full_b

            # Note: anchor["f_epi"] comes from the 1-shot target anchor run!
            lam_loro = a_k + b_k * ((1.0 - anchor["f_epi"]) ** 2)
            s0_1s_loro, _ = fit_physics_parameters([anchor], fix_lambda=lam_loro)
            phi2_ratio = clean_metas[cref]["bar_phi_2"] / phi2_nom
            s0_phi2 = s0_nom * phi2_ratio

            m_phys_1s = compute_metrics(
                held, [predict_physics_absorption(r["p_clean"], r["H"], s0_1s_loro, lam_loro) for r in held],
                k0_mc_by_clean, w_by_clean,
            )
            m_phys_phi2_anchorf = compute_metrics(
                held, [predict_physics_absorption(r["p_clean"], r["H"], s0_phi2, lam_loro) for r in held],
                k0_mc_by_clean, w_by_clean,
            )
            m_hr_1s = compute_metrics(
                held, hr.predict(held, s0_1s_loro, lam_loro), k0_mc_by_clean, w_by_clean,
            )
            m_hgb_1s = aggregate_seed_metrics([
                compute_metrics(held, m.predict(held, s0_1s_loro, lam_loro), k0_mc_by_clean, w_by_clean)
                for m in hgb_seeds
            ])

            per_reg[cid] = {
                "loro_intercept": round(a_k, 5),
                "loro_slope": round(b_k, 5),
                "anchor_f_epi": round(anchor["f_epi"], 5),
                "lam_loro": round(lam_loro, 5),
                "s0_1s_loro": round(s0_1s_loro, 6),
                "M1_Physics_1s_loro_aff": m_phys_1s,
                "M1_Physics_phi2_loro_aff_uses_anchor_fepi": m_phys_phi2_anchorf,
                "M5a_Hybrid_Ridge_1s_loro_aff": m_hr_1s,
                "M5b_Hybrid_GBDT_1s_loro_aff": m_hgb_1s,
            }

        groups = {
            "test_B_all9": [cid for cid, _, _ in REGIME_ORDER[1:10]],
            "test_B_host6": [cid for cid, _, _ in REGIME_ORDER[4:10]],
            "test_C_alt2": ["erbia6pct", "b4c2pct"],
            "all_11_ood": [cid for cid, _, _ in REGIME_ORDER[1:]],
        }
        gsumm = {}
        keys = [
            "M1_Physics_1s_loro_aff",
            "M1_Physics_phi2_loro_aff_uses_anchor_fepi",
            "M5a_Hybrid_Ridge_1s_loro_aff",
            "M5b_Hybrid_GBDT_1s_loro_aff",
        ]
        for gname, cids in groups.items():
            gsumm[gname] = {
                k: {
                    "mean_pin_rms_pct": round(float(np.mean([per_reg[c][k]["pin_rms_pct"] for c in cids])), 3),
                    "mean_k_rms_pcm": round(float(np.mean([per_reg[c][k]["k_rms_pcm"] for c in cids])), 1),
                }
                for k in keys
            }
        return {"protocol": label_tag, "note": "anchor_f_epi is measured from the 1-shot target anchor run (not zero-shot).", "group_summary": gsumm, "per_regime": per_reg}

    ood_loro_gd10 = rescore_loro_ood(loro_gd10, "LORO_10_Gd_affine")
    ood_loro_fissile11 = rescore_loro_ood(loro_fissile11, "LORO_11_fissile_affine")

    # Strip private helper keys before JSON serialization
    for obj in (loro_fissile11, loro_gd10):
        obj.pop("_loro_coefs_by_cid", None)
        obj.pop("_full_coefs", None)

    return {
        "regime_fits_with_se": [
            {
                k: (round(v, 6) if isinstance(v, float) and "s0" in k else (round(v, 5) if isinstance(v, float) else v))
                for k, v in rf.items()
            }
            for rf in regime_fits
        ],
        "loro_11_fissile": loro_fissile11,
        "loro_10_gd": loro_gd10,
        "b11_nonfissile_oos": b11_oos,
        "table5_loro_ood_rescore": {
            "gd10_loro": ood_loro_gd10,
            "fissile11_loro": ood_loro_fissile11,
        },
    }


# =============================================================================
# M2: Stronger Baselines & Matched 1-Shot Capacity
# =============================================================================
def build_empirical_kernel_matrix(d_refl: np.ndarray, L_eff: float, c0: float, alpha: float = 1.0) -> np.ndarray:
    """Empirical shadowing matrix H_emp = c0 + alpha * (1 - I) * exp(-d_refl / L_eff)."""
    N = d_refl.shape[0]
    K = np.exp(-d_refl / max(L_eff, 1e-4))
    np.fill_diagonal(K, 0.0)
    return c0 * np.ones((N, N), dtype=float) + alpha * K


def fit_empirical_kernel(run_objs: Sequence[dict], variant: str, H00_fixed: float = 1.6306) -> dict:
    """
    Fit empirical free-decay-length shadowing kernel strictly on run_objs:
      - 'exp_no_flat'  : 3 params (s0, lam, L_eff), c0 = 0
      - 'exp_free_flat': 4 params (s0, lam, L_eff, c0)
      - 'exp_fixed_H00': 4 params (s0, lam, L_eff, alpha) with c0 = H00_fixed (exact flat mode + exp off-diag)
    """
    ratios = np.concatenate([r["a_tot"] / r["p_clean"] for r in run_objs])
    s0_init = float(np.median(ratios)) * 1.15

    best = None
    if variant == "exp_no_flat":
        for L0 in (2.0, 4.5, 8.0):
            def res_fn(x: np.ndarray) -> np.ndarray:
                s0, lam, Le = float(x[0]), float(x[1]), float(x[2])
                parts = []
                for r in run_objs:
                    H_e = build_empirical_kernel_matrix(r["d_refl"], Le, c0=0.0, alpha=1.0)
                    ap = predict_physics_absorption(r["p_clean"], H_e, s0, lam)
                    parts.append((ap - r["a_tot"]) / r["a_tot"])
                return np.concatenate(parts)

            opt = least_squares(res_fn, x0=[s0_init, 10.0, L0], bounds=([1e-6, 0.0, 0.2], [1.0, 500.0, 50.0]))
            if best is None or float(opt.cost) < float(best.cost):
                best = opt
        assert best is not None
        return {"variant": variant, "n_params": 3, "s0": float(best.x[0]), "lam": float(best.x[1]), "L_eff_cm": float(best.x[2]), "c0": 0.0, "alpha": 1.0}

    elif variant == "exp_free_flat":
        # Note: lam * (c0 + exp(-d/L)) has scale degeneracy between lam and (c0, 1); fix alpha=1 so 4 params are identifiable!
        for L0 in (1.8, 3.5, 6.0):
            def res_fn(x: np.ndarray) -> np.ndarray:
                s0, lam, Le, c0 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
                parts = []
                for r in run_objs:
                    H_e = build_empirical_kernel_matrix(r["d_refl"], Le, c0=c0, alpha=1.0)
                    ap = predict_physics_absorption(r["p_clean"], H_e, s0, lam)
                    parts.append((ap - r["a_tot"]) / r["a_tot"])
                return np.concatenate(parts)

            opt = least_squares(res_fn, x0=[s0_init, 10.0, L0, 0.15], bounds=([1e-6, 0.0, 0.2, 0.0], [1.0, 500.0, 50.0, 20.0]))
            if best is None or float(opt.cost) < float(best.cost):
                best = opt
        assert best is not None
        return {"variant": variant, "n_params": 4, "s0": float(best.x[0]), "lam": float(best.x[1]), "L_eff_cm": float(best.x[2]), "c0": float(best.x[3]), "alpha": 1.0}

    elif variant == "exp_fixed_H00":
        for L0 in (1.8, 3.5, 6.0):
            def res_fn(x: np.ndarray) -> np.ndarray:
                s0, lam, Le, alpha = float(x[0]), float(x[1]), float(x[2]), float(x[3])
                parts = []
                for r in run_objs:
                    H_e = build_empirical_kernel_matrix(r["d_refl"], Le, c0=H00_fixed, alpha=alpha)
                    ap = predict_physics_absorption(r["p_clean"], H_e, s0, lam)
                    parts.append((ap - r["a_tot"]) / r["a_tot"])
                return np.concatenate(parts)

            opt = least_squares(res_fn, x0=[s0_init, 0.7, L0, 15.0], bounds=([1e-6, 0.0, 0.2, 0.0], [1.0, 5.0, 50.0, 500.0]))
            if best is None or float(opt.cost) < float(best.cost):
                best = opt
        assert best is not None
        return {"variant": variant, "n_params": 4, "s0": float(best.x[0]), "lam": float(best.x[1]), "L_eff_cm": float(best.x[2]), "c0": float(H00_fixed), "alpha": float(best.x[3])}

    raise ValueError(f"Unknown empirical kernel variant: {variant}")


def predict_empirical_kernel(run_objs: Sequence[dict], params: dict) -> List[np.ndarray]:
    out = []
    for r in run_objs:
        H_e = build_empirical_kernel_matrix(r["d_refl"], params["L_eff_cm"], c0=params["c0"], alpha=params["alpha"])
        out.append(predict_physics_absorption(r["p_clean"], H_e, params["s0"], params["lam"]))
    return out


class DirectGBDTKernelFeaturesModel:
    """
    Control model: Pure GBDT trained directly on ln(a_i) (or a_i) using the exact
    16 local/kernel-derived features PLUS a_phys (or ln a_phys), WITHOUT the
    multiplicative residual structure a_hat = a_phys * (1 + r_hat).
    """

    def __init__(self, target_mode: str = "log_a", hp_mode: str = "pure_gbdt", seed: int = 42):
        assert target_mode in ("log_a", "raw_a")
        assert hp_mode in ("pure_gbdt", "hybrid_gbdt")
        self.target_mode = target_mode
        self.hp_mode = hp_mode
        self.seed = seed
        self.model: Optional[GradientBoostingRegressor] = None

    def _build_X(self, r: dict, s0: float, lam: float) -> np.ndarray:
        a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
        x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
        # Include a_phys and log(a_phys) so the direct tree has full access to physics prediction
        return np.column_stack([x_tab, a_phys, np.log(np.maximum(a_phys, 1e-12))])

    def fit(self, train_runs: Sequence[dict], s0: float, lam: float) -> "DirectGBDTKernelFeaturesModel":
        X = np.vstack([self._build_X(r, s0, lam) for r in train_runs])
        a_all = np.concatenate([r["a_tot"] for r in train_runs])
        y = np.log(a_all) if self.target_mode == "log_a" else a_all

        if self.hp_mode == "pure_gbdt":
            self.model = GradientBoostingRegressor(
                n_estimators=220, max_depth=3, learning_rate=0.05,
                subsample=0.85, min_samples_leaf=5, random_state=self.seed,
            )
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=120, max_depth=2, learning_rate=0.04,
                subsample=0.8, min_samples_leaf=10, random_state=self.seed,
            )
        if self.target_mode == "raw_a":
            self.model.fit(X, y, sample_weight=1.0 / np.maximum(a_all ** 2, 1e-12))
        else:
            self.model.fit(X, y)
        return self

    def predict(self, eval_runs: Sequence[dict], s0: float, lam: float) -> List[np.ndarray]:
        assert self.model is not None
        out = []
        for r in eval_runs:
            X = self._build_X(r, s0, lam)
            y_hat = self.model.predict(X)
            if self.target_mode == "log_a":
                out.append(np.exp(np.clip(y_hat, -12.0, 2.0)))
            else:
                out.append(np.maximum(y_hat, 1e-6))
        return out


def fit_1shot_loglinear_2param(anchor_run: dict, pred_anchor: np.ndarray) -> Tuple[float, float]:
    """
    Matched 2-parameter log-linear 1-shot recalibration on a single 12-pin anchor:
        ln(a_hat) = alpha + beta * ln(a_raw)  <=>  a_hat = exp(alpha) * (a_raw ** beta)
    Minimizes exact relative squared error sum_i ((a_hat_i - a_i)/a_i)^2, initialized
    at closed-form OLS in log-space.
    """
    y_true = anchor_run["a_tot"]
    log_raw = np.log(np.maximum(np.asarray(pred_anchor, dtype=float), 1e-12))
    log_true = np.log(np.maximum(y_true, 1e-12))

    # Closed-form log-space OLS init (safeguard against near-constant predictions)
    if np.std(log_raw) < 1e-8:
        alpha0 = float(np.mean(log_true - log_raw))
        beta0 = 1.0
    else:
        A = np.column_stack([np.ones_like(log_raw), log_raw])
        coef, _, _, _ = np.linalg.lstsq(A, log_true, rcond=None)
        alpha0, beta0 = float(coef[0]), float(np.clip(coef[1], -2.0, 5.0))

    def res(x: np.ndarray) -> np.ndarray:
        a_hat = np.exp(np.clip(x[0] + x[1] * log_raw, -12.0, 2.0))
        return (a_hat - y_true) / y_true

    opt = least_squares(res, x0=[alpha0, beta0], bounds=([-25.0, -2.0], [25.0, 5.0]))
    return float(opt.x[0]), float(opt.x[1])


def apply_loglinear_2param(preds: Sequence[np.ndarray], alpha: float, beta: float) -> List[np.ndarray]:
    return [
        np.exp(np.clip(alpha + beta * np.log(np.maximum(np.asarray(p, dtype=float), 1e-12)), -12.0, 2.0))
        for p in preds
    ]


def run_m2_audit(
    ds: dict,
    all_runs: Sequence[dict],
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    fitted: dict,
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
    H00_nom: float,
) -> dict:
    folds = sorted({int(r["cv_fold"]) for r in train_cv})
    test_a_by_fam = {
        fam: [r for r in test_a if map_test_a_family(r["layout_family"]) == fam]
        for fam in ("Symmetric", "Random", "Clustered")
    }
    s0_nom, lam_nom = fitted["s0_nom"], fitted["lam_nom"]

    # --- 2A: Empirical free-decay-length kernels ---
    emp_results: Dict[str, Any] = {}
    for var in ("exp_no_flat", "exp_free_flat", "exp_fixed_H00"):
        oof = {}
        for f in folds:
            tr = [r for r in train_cv if int(r["cv_fold"]) != f]
            va = [r for r in train_cv if int(r["cv_fold"]) == f]
            p_f = fit_empirical_kernel(tr, var, H00_fixed=H00_nom)
            for r, pr in zip(va, predict_empirical_kernel(va, p_f)):
                oof[r["run_id"]] = pr
        cv_m = compute_metrics(train_cv, [oof[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)

        p_full = fit_empirical_kernel(train_cv, var, H00_fixed=H00_nom)
        ta_all = compute_metrics(test_a, predict_empirical_kernel(test_a, p_full), k0_mc_by_clean, w_by_clean)
        ta_fam = {
            fam: compute_metrics(sub, predict_empirical_kernel(sub, p_full), k0_mc_by_clean, w_by_clean)
            for fam, sub in test_a_by_fam.items()
        }
        emp_results[var] = {
            "full_train_params": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in p_full.items()},
            "cv": cv_m,
            "test_a_all": ta_all,
            "test_a_by_family": ta_fam,
        }

    # Stronger empirical variants allowing signed flat-mode constant c0 and full reflective image sum
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    pin_idxs = {
        r["run_id"]: np.array([PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in raw_by_id[r["run_id"]]["absorber_pins"]], dtype=int)
        for r in list(train_cv) + list(test_a)
    }
    xy_264 = np.array([pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)
    L_box = ASSY_PITCH_CM
    d_min_264 = reflective_pairwise_distances_cm(xy_264, L_box)
    img_dists = []
    for kx in (-1, 0, 1):
        for sx in (1, -1):
            xj = 2.0 * kx * L_box + sx * xy_264[:, 0]
            for ky in (-1, 0, 1):
                for sy in (1, -1):
                    yj = 2.0 * ky * L_box + sy * xy_264[:, 1]
                    d_im = np.hypot(xy_264[:, 0:1] - xj[None, :], xy_264[:, 1:2] - yj[None, :])
                    img_dists.append((d_im, kx == 0 and ky == 0 and sx == 1 and sy == 1))

    def build_min_signed(L_eff: float, c0: float) -> np.ndarray:
        K = np.exp(-d_min_264 / max(L_eff, 1e-4))
        np.fill_diagonal(K, 0.0)
        return c0 + K

    def build_img_signed(L_eff: float, c0: float) -> np.ndarray:
        K = np.zeros((264, 264), dtype=float)
        for d_im, is_self in img_dists:
            e = np.exp(-d_im / max(L_eff, 1e-4))
            if is_self:
                np.fill_diagonal(e, 0.0)
            K += e
        return c0 + K

    for var_name, build_fn in [
        ("exp_min_dist_signed_c0", build_min_signed),
        ("exp_refl_image_sum_signed_c0", build_img_signed),
    ]:
        def fit_emp264(runs: Sequence[dict]) -> np.ndarray:
            ratios = np.concatenate([r["a_tot"] / r["p_clean"] for r in runs])
            s0_i = float(np.median(ratios)) * 1.15
            best_opt = None
            for init in ([40.0, 2.0, -0.05], [40.0, 3.5, 0.02], [25.0, 1.5, -0.01]):
                def res(x: np.ndarray) -> np.ndarray:
                    s0_, lam_, Le_, c0_ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
                    H264 = build_fn(Le_, c0_)
                    return np.concatenate([
                        (predict_physics_absorption(r["p_clean"], H264[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], s0_, lam_) - r["a_tot"]) / r["a_tot"]
                        for r in runs
                    ])
                opt = least_squares(res, x0=[s0_i] + init, bounds=([1e-6, 0.0, 0.2, -5.0], [1.0, 500.0, 50.0, 5.0]))
                if best_opt is None or float(opt.cost) < float(best_opt.cost):
                    best_opt = opt
            assert best_opt is not None
            return best_opt.x

        oof = {}
        for f in folds:
            tr = [r for r in train_cv if int(r["cv_fold"]) != f]
            va = [r for r in train_cv if int(r["cv_fold"]) == f]
            xf = fit_emp264(tr)
            Hf = build_fn(float(xf[2]), float(xf[3]))
            for r in va:
                oof[r["run_id"]] = predict_physics_absorption(
                    r["p_clean"], Hf[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], float(xf[0]), float(xf[1])
                )
        cv_m = compute_metrics(train_cv, [oof[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
        xf = fit_emp264(train_cv)
        Hf = build_fn(float(xf[2]), float(xf[3]))
        ta_all = compute_metrics(
            test_a,
            [predict_physics_absorption(r["p_clean"], Hf[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], float(xf[0]), float(xf[1])) for r in test_a],
            k0_mc_by_clean, w_by_clean,
        )
        ta_fam = {
            fam: compute_metrics(
                sub,
                [predict_physics_absorption(r["p_clean"], Hf[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], float(xf[0]), float(xf[1])) for r in sub],
                k0_mc_by_clean, w_by_clean,
            )
            for fam, sub in test_a_by_fam.items()
        }
        emp_results[var_name] = {
            "full_train_params": {
                "variant": var_name, "n_params": 4,
                "s0": round(float(xf[0]), 6), "lam": round(float(xf[1]), 5),
                "L_eff_cm": round(float(xf[2]), 5), "c0": round(float(xf[3]), 5), "alpha": 1.0,
            },
            "cv": cv_m,
            "test_a_all": ta_all,
            "test_a_by_family": ta_fam,
        }

    # --- 2B: Pure GBDT + Kernel Features direct control (no multiplicative residual) ---
    fold_phys = {}
    for f in folds:
        tr = [r for r in train_cv if int(r["cv_fold"]) != f]
        fold_phys[f] = fit_physics_parameters(tr)

    ood_regimes = []
    for cid, label, grp in REGIME_ORDER[1:]:
        reg_runs = [r for r in all_runs if r["condition_id"] == cid]
        anch = [r for r in reg_runs if "n12_anchor_stage1" in r["run_id"]][0]
        held = [r for r in reg_runs if "n12_anchor_stage1" not in r["run_id"]]
        s0_1s, lam_1s = fit_physics_parameters([anch])
        ood_regimes.append({"cid": cid, "split": anch["split"], "anchor": anch, "held": held, "s0_1s": s0_1s, "lam_1s": lam_1s})

    direct_ctrl_results: Dict[str, Any] = {}
    for key, tmode, hpmode in [
        ("direct_gbdt_log_a_pureHP", "log_a", "pure_gbdt"),
        ("direct_gbdt_log_a_hybHP", "log_a", "hybrid_gbdt"),
        ("direct_gbdt_raw_a_pureHP", "raw_a", "pure_gbdt"),
    ]:
        oof_seeds = [{} for _ in SEEDS_3]
        for f in folds:
            tr = [r for r in train_cv if int(r["cv_fold"]) != f]
            va = [r for r in train_cv if int(r["cv_fold"]) == f]
            s0_f, lam_f = fold_phys[f]
            for si, seed in enumerate(SEEDS_3):
                m = DirectGBDTKernelFeaturesModel(target_mode=tmode, hp_mode=hpmode, seed=seed + f).fit(tr, s0_f, lam_f)
                for r, pr in zip(va, m.predict(va, s0_f, lam_f)):
                    oof_seeds[si][r["run_id"]] = pr
        cv_agg = aggregate_seed_metrics([
            compute_metrics(train_cv, [sm[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
            for sm in oof_seeds
        ])

        full_models = [
            DirectGBDTKernelFeaturesModel(target_mode=tmode, hp_mode=hpmode, seed=seed).fit(train_cv, s0_nom, lam_nom)
            for seed in SEEDS_3
        ]
        ta_all_agg = aggregate_seed_metrics([
            compute_metrics(test_a, m.predict(test_a, s0_nom, lam_nom), k0_mc_by_clean, w_by_clean)
            for m in full_models
        ])
        ta_fam_agg = {
            fam: aggregate_seed_metrics([
                compute_metrics(sub, m.predict(sub, s0_nom, lam_nom), k0_mc_by_clean, w_by_clean)
                for m in full_models
            ])
            for fam, sub in test_a_by_fam.items()
        }

        # 1-shot OOD: feed 1-shot (s0_1s, lam_1s) kernel features into FROZEN direct GBDT
        # AND also test adding a 1-shot scale or 2-param log-linear post-recalibration
        ood_frozen_pin, ood_scale_pin, ood_2p_pin = {}, {}, {}
        ood_frozen_k = {}
        for reg in ood_regimes:
            s_fr, s_sc, s_2p = [], [], []
            for m in full_models:
                ph = m.predict(reg["held"], reg["s0_1s"], reg["lam_1s"])
                pa = m.predict([reg["anchor"]], reg["s0_1s"], reg["lam_1s"])[0]
                s_fr.append(compute_metrics(reg["held"], ph, k0_mc_by_clean, w_by_clean))
                c = fit_1shot_multiplicative_scale(reg["anchor"], pa)
                s_sc.append(compute_metrics(reg["held"], [c * p for p in ph], k0_mc_by_clean, w_by_clean))
                al, be = fit_1shot_loglinear_2param(reg["anchor"], pa)
                s_2p.append(compute_metrics(reg["held"], apply_loglinear_2param(ph, al, be), k0_mc_by_clean, w_by_clean))
            agg_fr = aggregate_seed_metrics(s_fr)
            agg_sc = aggregate_seed_metrics(s_sc)
            agg_2p = aggregate_seed_metrics(s_2p)
            ood_frozen_pin[reg["cid"]] = agg_fr["pin_rms_pct"]
            ood_frozen_k[reg["cid"]] = agg_fr["k_rms_pcm"]
            ood_scale_pin[reg["cid"]] = agg_sc["pin_rms_pct"]
            ood_2p_pin[reg["cid"]] = agg_2p["pin_rms_pct"]

        tb_cids = [cid for cid, _, _ in REGIME_ORDER[1:10]]
        tc_cids = ["erbia6pct", "b4c2pct"]
        all_cids = [r["cid"] for r in ood_regimes]

        direct_ctrl_results[key] = {
            "target_mode": tmode,
            "hp_mode": hpmode,
            "cv": cv_agg,
            "test_a_all": ta_all_agg,
            "test_a_by_family": ta_fam_agg,
            "ood_1shot_frozen_direct": {
                "test_B_all9_pin_rms_pct": round(float(np.mean([ood_frozen_pin[c] for c in tb_cids])), 3),
                "test_C_alt2_pin_rms_pct": round(float(np.mean([ood_frozen_pin[c] for c in tc_cids])), 3),
                "all_11_ood_pin_rms_pct": round(float(np.mean([ood_frozen_pin[c] for c in all_cids])), 3),
                "all_11_ood_k_rms_pcm": round(float(np.mean([ood_frozen_k[c] for c in all_cids])), 1),
                "per_regime_pin_rms_pct": {c: round(v, 3) for c, v in ood_frozen_pin.items()},
            },
            "ood_1shot_plus_scale": {
                "test_B_all9_pin_rms_pct": round(float(np.mean([ood_scale_pin[c] for c in tb_cids])), 3),
                "test_C_alt2_pin_rms_pct": round(float(np.mean([ood_scale_pin[c] for c in tc_cids])), 3),
                "all_11_ood_pin_rms_pct": round(float(np.mean([ood_scale_pin[c] for c in all_cids])), 3),
            },
            "ood_1shot_plus_2param_loglin": {
                "test_B_all9_pin_rms_pct": round(float(np.mean([ood_2p_pin[c] for c in tb_cids])), 3),
                "test_C_alt2_pin_rms_pct": round(float(np.mean([ood_2p_pin[c] for c in tc_cids])), 3),
                "all_11_ood_pin_rms_pct": round(float(np.mean([ood_2p_pin[c] for c in all_cids])), 3),
            },
        }

    # --- 2C: Matched 2-parameter log-linear 1-shot recalibration for Pure ML/GNN/GP ---
    pure_models_spec = [
        ("M2a_Pure_GBDT", True),
        ("M2b_Pure_MLP", True),
        ("M3_Pure_GNN", True),
        ("M4_Pure_GP", False),
    ]
    matched_2p_per_regime: Dict[str, Any] = {}
    for reg in ood_regimes:
        cid = reg["cid"]
        anch, held = reg["anchor"], reg["held"]
        reg_entry: Dict[str, Any] = {}
        for mname, is_seeded in pure_models_spec:
            models = fitted[mname] if is_seeded else [fitted[mname]]
            m_1p_list, m_2p_list = [], []
            betas = []
            for m in models:
                ph = m.predict(held)
                pa = m.predict([anch])[0]
                c = fit_1shot_multiplicative_scale(anch, pa)
                m_1p_list.append(compute_metrics(held, [c * p for p in ph], k0_mc_by_clean, w_by_clean))
                al, be = fit_1shot_loglinear_2param(anch, pa)
                betas.append(be)
                m_2p_list.append(compute_metrics(held, apply_loglinear_2param(ph, al, be), k0_mc_by_clean, w_by_clean))
            agg_1p = aggregate_seed_metrics(m_1p_list) if is_seeded else m_1p_list[0]
            agg_2p = aggregate_seed_metrics(m_2p_list) if is_seeded else m_2p_list[0]
            reg_entry[mname] = {
                "scale_1param": agg_1p,
                "loglinear_2param": agg_2p,
                "mean_beta": round(float(np.mean(betas)), 4),
            }
        matched_2p_per_regime[cid] = reg_entry

    tb_cids = [cid for cid, _, _ in REGIME_ORDER[1:10]]
    tc_cids = ["erbia6pct", "b4c2pct"]
    all_cids = [r["cid"] for r in ood_regimes]
    matched_2p_summary: Dict[str, Any] = {}
    for mname, _ in pure_models_spec:
        matched_2p_summary[mname] = {}
        for gname, cids in [("test_B_all9", tb_cids), ("test_C_alt2", tc_cids), ("all_11_ood", all_cids)]:
            matched_2p_summary[mname][gname] = {
                "scale_1p_pin_rms_pct": round(float(np.mean([matched_2p_per_regime[c][mname]["scale_1param"]["pin_rms_pct"] for c in cids])), 3),
                "scale_1p_k_rms_pcm": round(float(np.mean([matched_2p_per_regime[c][mname]["scale_1param"]["k_rms_pcm"] for c in cids])), 1),
                "loglin_2p_pin_rms_pct": round(float(np.mean([matched_2p_per_regime[c][mname]["loglinear_2param"]["pin_rms_pct"] for c in cids])), 3),
                "loglin_2p_k_rms_pcm": round(float(np.mean([matched_2p_per_regime[c][mname]["loglinear_2param"]["k_rms_pcm"] for c in cids])), 1),
            }

    return {
        "empirical_free_decay_kernels": emp_results,
        "direct_gbdt_kernel_features_control": direct_ctrl_results,
        "matched_2param_1shot_pure_ml": {
            "group_summary": matched_2p_summary,
            "per_regime": matched_2p_per_regime,
        },
    }


# =============================================================================
# M3: Layout-Level Paired Cluster Bootstrap, Signed Bias & Worst-Pin Errors
# =============================================================================
def paired_cluster_bootstrap_rms(
    rel_sq_a_by_layout: Sequence[np.ndarray],
    rel_sq_b_by_layout: Sequence[np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    strata_indices: Optional[Sequence[np.ndarray]] = None,
) -> dict:
    """
    Layout-level paired cluster bootstrap (and paired sign-flip permutation test)
    for Delta = RMS(A) - RMS(B) in percentage points.
    If strata_indices is provided (e.g. 11 regimes of 9 layouts each), evaluates
    macro-averaged regime RMS with stratified resampling within each regime.
    """
    L = len(rel_sq_a_by_layout)
    assert L == len(rel_sq_b_by_layout)
    sum_a = np.array([float(np.sum(x)) for x in rel_sq_a_by_layout], dtype=float)
    sum_b = np.array([float(np.sum(x)) for x in rel_sq_b_by_layout], dtype=float)
    cnts = np.array([len(x) for x in rel_sq_a_by_layout], dtype=float)

    if strata_indices is None:
        rms_a = math.sqrt(float(np.sum(sum_a) / np.sum(cnts)))
        rms_b = math.sqrt(float(np.sum(sum_b) / np.sum(cnts)))
        diff_obs = rms_a - rms_b

        idx = rng.integers(0, L, size=(n_boot, L))
        sa_b = np.sum(sum_a[idx], axis=1)
        sb_b = np.sum(sum_b[idx], axis=1)
        cn_b = np.sum(cnts[idx], axis=1)
        diffs_boot = np.sqrt(sa_b / cn_b) - np.sqrt(sb_b / cn_b)

        # Paired sign-flip permutation test (randomly swap model A and B per layout)
        swaps = rng.integers(0, 2, size=(n_boot, L)).astype(bool)
        sa_p = np.where(swaps, sum_b[None, :], sum_a[None, :])
        sb_p = np.where(swaps, sum_a[None, :], sum_b[None, :])
        tot_n = float(np.sum(cnts))
        diffs_perm = np.sqrt(np.sum(sa_p, axis=1) / tot_n) - np.sqrt(np.sum(sb_p, axis=1) / tot_n)
    else:
        # Stratified macro-average across regimes (exact Table 5 metric)
        reg_rms_a = [math.sqrt(float(np.sum(sum_a[s]) / np.sum(cnts[s]))) for s in strata_indices]
        reg_rms_b = [math.sqrt(float(np.sum(sum_b[s]) / np.sum(cnts[s]))) for s in strata_indices]
        rms_a = float(np.mean(reg_rms_a))
        rms_b = float(np.mean(reg_rms_b))
        diff_obs = rms_a - rms_b

        boot_a = np.zeros(n_boot, dtype=float)
        boot_b = np.zeros(n_boot, dtype=float)
        perm_a = np.zeros(n_boot, dtype=float)
        perm_b = np.zeros(n_boot, dtype=float)
        n_strata = len(strata_indices)
        for s in strata_indices:
            m = len(s)
            sa_s, sb_s, cn_s = sum_a[s], sum_b[s], cnts[s]
            idx = rng.integers(0, m, size=(n_boot, m))
            boot_a += np.sqrt(np.sum(sa_s[idx], axis=1) / np.sum(cn_s[idx], axis=1)) / n_strata
            boot_b += np.sqrt(np.sum(sb_s[idx], axis=1) / np.sum(cn_s[idx], axis=1)) / n_strata

            sw = rng.integers(0, 2, size=(n_boot, m)).astype(bool)
            pa = np.where(sw, sb_s[None, :], sa_s[None, :])
            pb = np.where(sw, sa_s[None, :], sb_s[None, :])
            tot_s = float(np.sum(cn_s))
            perm_a += np.sqrt(np.sum(pa, axis=1) / tot_s) / n_strata
            perm_b += np.sqrt(np.sum(pb, axis=1) / tot_s) / n_strata

        diffs_boot = boot_a - boot_b
        diffs_perm = perm_a - perm_b

    ci_lo, ci_hi = float(np.percentile(diffs_boot, 2.5)), float(np.percentile(diffs_boot, 97.5))
    p_perm = float((np.sum(np.abs(diffs_perm) >= abs(diff_obs) - 1e-12) + 1.0) / (n_boot + 1.0))

    # Layout-level win fraction (how many layouts have lower per-layout RMS for A vs B)
    lay_rms_a = np.sqrt(sum_a / cnts)
    lay_rms_b = np.sqrt(sum_b / cnts)
    a_wins = int(np.sum(lay_rms_a < lay_rms_b))

    return {
        "n_layouts": L,
        "n_pins": int(np.sum(cnts)),
        "rms_a_pct": round(rms_a, 4),
        "rms_b_pct": round(rms_b, 4),
        "diff_a_minus_b_pp": round(diff_obs, 4),
        "ci95_pp": [round(ci_lo, 4), round(ci_hi, 4)],
        "boot_se_pp": round(float(np.std(diffs_boot, ddof=1)), 4),
        "perm_p_two_sided": float(f"{p_perm:.4e}"),
        "layout_wins_a_better": a_wins,
        "layout_win_rate_pct": round(a_wins / L * 100.0, 1),
    }


def run_m3_audit(
    all_runs: Sequence[dict],
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    fitted: dict,
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    rng = np.random.default_rng(BOOT_SEED + 300)
    folds = sorted({int(r["cv_fold"]) for r in train_cv})
    s0_nom, lam_nom = fitted["s0_nom"], fitted["lam_nom"]

    # Collect per-layout OOF predictions on 5-fold CV for M1, M5a, M5b, M5c
    cv_preds: Dict[str, Dict[str, np.ndarray]] = {
        "M1_Physics": {}, "M5a_Hybrid_Ridge": {}, "M5b_Hybrid_GBDT": {}, "M5c_Hybrid_GNN": {}
    }
    for f in folds:
        tr = [r for r in train_cv if int(r["cv_fold"]) != f]
        va = [r for r in train_cv if int(r["cv_fold"]) == f]
        s0_f, lam_f = fit_physics_parameters(tr)

        for r in va:
            cv_preds["M1_Physics"][r["run_id"]] = predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f)

        hr = HybridRidgeModel().fit(tr, s0_f, lam_f)
        for r, pr in zip(va, hr.predict(va, s0_f, lam_f)):
            cv_preds["M5a_Hybrid_Ridge"][r["run_id"]] = pr

        hgb_f = [HybridGBDTModel(seed=s + f).fit(tr, s0_f, lam_f).predict(va, s0_f, lam_f) for s in SEEDS_3]
        hgnn_f = [HybridGNNModel(seed=s + f).fit(tr, s0_f, lam_f).predict(va, s0_f, lam_f) for s in SEEDS_3]
        for idx_r, r in enumerate(va):
            cv_preds["M5b_Hybrid_GBDT"][r["run_id"]] = np.mean([hgb_f[si][idx_r] for si in range(len(SEEDS_3))], axis=0)
            cv_preds["M5c_Hybrid_GNN"][r["run_id"]] = np.mean([hgnn_f[si][idx_r] for si in range(len(SEEDS_3))], axis=0)

    # Collect per-layout Test A predictions for ALL 8 models (ensemble mean across 3 seeds + per-seed for max check)
    ta_preds_ens: Dict[str, List[np.ndarray]] = {
        "M1_Physics": [predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in test_a],
        "M2a_Pure_GBDT": [np.mean([m.predict([r])[0] for m in fitted["M2a_Pure_GBDT"]], axis=0) for r in test_a],
        "M2b_Pure_MLP": [np.mean([m.predict([r])[0] for m in fitted["M2b_Pure_MLP"]], axis=0) for r in test_a],
        "M3_Pure_GNN": [np.mean([m.predict([r])[0] for m in fitted["M3_Pure_GNN"]], axis=0) for r in test_a],
        "M4_Pure_GP": fitted["M4_Pure_GP"].predict(test_a),
        "M5a_Hybrid_Ridge": fitted["M5a_Hybrid_Ridge"].predict(test_a, s0_nom, lam_nom),
        "M5b_Hybrid_GBDT": [np.mean([m.predict([r], s0_nom, lam_nom)[0] for m in fitted["M5b_Hybrid_GBDT"]], axis=0) for r in test_a],
        "M5c_Hybrid_GNN": [np.mean([m.predict([r], s0_nom, lam_nom)[0] for m in fitted["M5c_Hybrid_GNN"]], axis=0) for r in test_a],
    }
    ta_preds_per_seed: Dict[str, List[List[np.ndarray]]] = {
        "M1_Physics": [ta_preds_ens["M1_Physics"]],
        "M2a_Pure_GBDT": [m.predict(test_a) for m in fitted["M2a_Pure_GBDT"]],
        "M2b_Pure_MLP": [m.predict(test_a) for m in fitted["M2b_Pure_MLP"]],
        "M3_Pure_GNN": [m.predict(test_a) for m in fitted["M3_Pure_GNN"]],
        "M4_Pure_GP": [ta_preds_ens["M4_Pure_GP"]],
        "M5a_Hybrid_Ridge": [ta_preds_ens["M5a_Hybrid_Ridge"]],
        "M5b_Hybrid_GBDT": [m.predict(test_a, s0_nom, lam_nom) for m in fitted["M5b_Hybrid_GBDT"]],
        "M5c_Hybrid_GNN": [m.predict(test_a, s0_nom, lam_nom) for m in fitted["M5c_Hybrid_GNN"]],
    }

    # Collect per-layout All-11 OOD 1-shot predictions (99 held-out layouts, 11 strata of 9)
    ood_runs_flat: List[dict] = []
    ood_strata: List[np.ndarray] = []
    ood_preds: Dict[str, List[np.ndarray]] = {
        "M1_Physics": [], "M5a_Hybrid_Ridge": [], "M5b_Hybrid_GBDT": [], "M5c_Hybrid_GNN": []
    }
    cursor = 0
    for cid, _, _ in REGIME_ORDER[1:]:
        reg_runs = [r for r in all_runs if r["condition_id"] == cid]
        anch = [r for r in reg_runs if "n12_anchor_stage1" in r["run_id"]][0]
        held = [r for r in reg_runs if "n12_anchor_stage1" not in r["run_id"]]
        s0_1s, lam_1s = fit_physics_parameters([anch])

        ood_runs_flat.extend(held)
        ood_strata.append(np.arange(cursor, cursor + len(held)))
        cursor += len(held)

        ood_preds["M1_Physics"].extend([predict_physics_absorption(r["p_clean"], r["H"], s0_1s, lam_1s) for r in held])
        ood_preds["M5a_Hybrid_Ridge"].extend(fitted["M5a_Hybrid_Ridge"].predict(held, s0_1s, lam_1s))
        hgb_ps = [m.predict(held, s0_1s, lam_1s) for m in fitted["M5b_Hybrid_GBDT"]]
        hgnn_ps = [m.predict(held, s0_1s, lam_1s) for m in fitted["M5c_Hybrid_GNN"]]
        for i in range(len(held)):
            ood_preds["M5b_Hybrid_GBDT"].append(np.mean([hgb_ps[s][i] for s in range(len(SEEDS_3))], axis=0))
            ood_preds["M5c_Hybrid_GNN"].append(np.mean([hgnn_ps[s][i] for s in range(len(SEEDS_3))], axis=0))

    def rel_sq_list(runs: Sequence[dict], preds: Sequence[np.ndarray]) -> List[np.ndarray]:
        return [(((p - r["a_tot"]) / r["a_tot"] * 100.0) ** 2) for r, p in zip(runs, preds)]

    comparisons = [
        ("Hybrid_GBDT_minus_Physics", "M5b_Hybrid_GBDT", "M1_Physics"),
        ("Hybrid_Ridge_minus_Physics", "M5a_Hybrid_Ridge", "M1_Physics"),
        ("Hybrid_GBDT_minus_Hybrid_GNN", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"),
        ("Hybrid_GBDT_minus_Hybrid_Ridge", "M5b_Hybrid_GBDT", "M5a_Hybrid_Ridge"),
    ]

    clus_mask = [i for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == "Clustered"]
    test_a_clus = [test_a[i] for i in clus_mask]

    boot_splits: Dict[str, Any] = {
        "cv_5fold_200layouts": {},
        "test_a_all_36layouts": {},
        "test_a_clustered_12layouts": {},
        "ood_all11_1shot_macro_stratified_99layouts": {},
        "ood_all11_1shot_pooled_99layouts": {},
    }

    for cname, ma, mb in comparisons:
        # 5-fold CV
        ra_cv = rel_sq_list(train_cv, [cv_preds[ma][r["run_id"]] for r in train_cv])
        rb_cv = rel_sq_list(train_cv, [cv_preds[mb][r["run_id"]] for r in train_cv])
        boot_splits["cv_5fold_200layouts"][cname] = paired_cluster_bootstrap_rms(ra_cv, rb_cv, rng)

        # Test A All
        ra_ta = rel_sq_list(test_a, ta_preds_ens[ma])
        rb_ta = rel_sq_list(test_a, ta_preds_ens[mb])
        boot_splits["test_a_all_36layouts"][cname] = paired_cluster_bootstrap_rms(ra_ta, rb_ta, rng)

        # Test A Clustered
        ra_cl = rel_sq_list(test_a_clus, [ta_preds_ens[ma][i] for i in clus_mask])
        rb_cl = rel_sq_list(test_a_clus, [ta_preds_ens[mb][i] for i in clus_mask])
        boot_splits["test_a_clustered_12layouts"][cname] = paired_cluster_bootstrap_rms(ra_cl, rb_cl, rng)

        # All-11 OOD 1-shot (stratified macro-mean & pooled)
        ra_ood = rel_sq_list(ood_runs_flat, ood_preds[ma])
        rb_ood = rel_sq_list(ood_runs_flat, ood_preds[mb])
        boot_splits["ood_all11_1shot_macro_stratified_99layouts"][cname] = paired_cluster_bootstrap_rms(
            ra_ood, rb_ood, rng, strata_indices=ood_strata,
        )
        boot_splits["ood_all11_1shot_pooled_99layouts"][cname] = paired_cluster_bootstrap_rms(
            ra_ood, rb_ood, rng, strata_indices=None,
        )

    # Signed sum(a_i) bias, unfitted-w cancellation & worst-pin error (m7, m8) on Test A
    k0_nom = k0_mc_by_clean["A0_clean_nominal"]
    w_nom = w_by_clean["A0_clean_nominal"]
    exact_a_k_errs = np.array([
        (k0_nom - w_nom * float(np.sum(r["a_tot"])) - r["k_inf"]) * 1e5
        for r in test_a
    ], dtype=float)
    exact_a_k_diag = {
        "n_layouts": len(test_a),
        "k_w_only_bias_pcm": round(float(np.mean(exact_a_k_errs)), 2),
        "k_w_only_rms_pcm": round(float(np.sqrt(np.mean(exact_a_k_errs ** 2))), 2),
        "k_w_only_by_family_bias_pcm": {
            fam: round(float(np.mean([
                exact_a_k_errs[i] for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == fam
            ])), 2)
            for fam in ("Symmetric", "Random", "Clustered")
        },
        "k_w_only_by_family_rms_pcm": {
            fam: round(float(np.sqrt(np.mean([
                exact_a_k_errs[i] ** 2 for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == fam
            ]))), 2)
            for fam in ("Symmetric", "Random", "Clustered")
        },
    }

    test_a_bias_and_worst: Dict[str, Any] = {}
    for mname, seed_preds_list in ta_preds_per_seed.items():
        # Per-seed stats averaged (matching Table 3 protocol) + ensemble stats
        mean_sum_a_bias, mean_sum_a_rel_bias_pct, mean_k_from_a_bias_pcm = [], [], []
        mean_k_total_bias_pcm, mean_k_total_rms_pcm, mean_pin_bias_pct = [], [], []
        max_abs_list, p95_abs_list, p99_abs_list = [], [], []
        worst_info = None

        for preds in seed_preds_list:
            sum_true = np.array([float(np.sum(r["a_tot"])) for r in test_a], dtype=float)
            sum_pred = np.array([float(np.sum(p)) for p in preds], dtype=float)
            d_sum = sum_pred - sum_true
            mean_sum_a_bias.append(float(np.mean(d_sum)))
            mean_sum_a_rel_bias_pct.append(float(np.mean(d_sum / sum_true) * 100.0))
            mean_k_from_a_bias_pcm.append(float(-w_nom * np.mean(d_sum) * 1e5))

            k_err = np.array([
                (k0_nom - w_nom * float(np.sum(p)) - r["k_inf"]) * 1e5
                for r, p in zip(test_a, preds)
            ], dtype=float)
            mean_k_total_bias_pcm.append(float(np.mean(k_err)))
            mean_k_total_rms_pcm.append(float(np.sqrt(np.mean(k_err ** 2))))

            rel_all = np.concatenate([(p - r["a_tot"]) / r["a_tot"] * 100.0 for r, p in zip(test_a, preds)])
            mean_pin_bias_pct.append(float(np.mean(rel_all)))
            abs_rel = np.abs(rel_all)
            max_abs_list.append(float(np.max(abs_rel)))
            p95_abs_list.append(float(np.percentile(abs_rel, 95)))
            p99_abs_list.append(float(np.percentile(abs_rel, 99)))

        # Worst pin on ensemble prediction
        ens_rel_by_run = [(p - r["a_tot"]) / r["a_tot"] * 100.0 for r, p in zip(test_a, ta_preds_ens[mname])]
        best_abs = -1.0
        for r, rel_v in zip(test_a, ens_rel_by_run):
            idx_w = int(np.argmax(np.abs(rel_v)))
            if abs(float(rel_v[idx_w])) > best_abs:
                best_abs = abs(float(rel_v[idx_w]))
                worst_info = {
                    "run_id": r["run_id"],
                    "layout_family": r["layout_family"],
                    "n_pins": r["n_pins"],
                    "signed_err_pct": round(float(rel_v[idx_w]), 3),
                    "abs_err_pct": round(best_abs, 3),
                }

        test_a_bias_and_worst[mname] = {
            "mean_pin_bias_pct": round(float(np.mean(mean_pin_bias_pct)), 4),
            "mean_sum_a_bias": round(float(np.mean(mean_sum_a_bias)), 6),
            "mean_sum_a_rel_bias_pct": round(float(np.mean(mean_sum_a_rel_bias_pct)), 4),
            "k_bias_from_sum_a_err_pcm": round(float(np.mean(mean_k_from_a_bias_pcm)), 2),
            "k_total_bias_pcm": round(float(np.mean(mean_k_total_bias_pcm)), 2),
            "k_total_rms_pcm": round(float(np.mean(mean_k_total_rms_pcm)), 2),
            "pin_max_abs_pct_seed_mean": round(float(np.mean(max_abs_list)), 3),
            "pin_max_abs_pct_seed_max": round(float(np.max(max_abs_list)), 3),
            "pin_p95_abs_pct": round(float(np.mean(p95_abs_list)), 3),
            "pin_p99_abs_pct": round(float(np.mean(p99_abs_list)), 3),
            "worst_pin_ensemble": worst_info,
        }

    # Exact excess-variance reductions using exact Stage 3A noise floor 1.1602%
    sigma_mc = 1.1602
    cv_phys = math.sqrt(float(np.mean(np.concatenate(rel_sq_list(train_cv, [cv_preds["M1_Physics"][r["run_id"]] for r in train_cv])))))
    cv_ridge = math.sqrt(float(np.mean(np.concatenate(rel_sq_list(train_cv, [cv_preds["M5a_Hybrid_Ridge"][r["run_id"]] for r in train_cv])))))
    cv_gbdt_ens = math.sqrt(float(np.mean(np.concatenate(rel_sq_list(train_cv, [cv_preds["M5b_Hybrid_GBDT"][r["run_id"]] for r in train_cv])))))
    ta_phys = math.sqrt(float(np.mean(np.concatenate(rel_sq_list(test_a, ta_preds_ens["M1_Physics"])))))
    ta_ridge = math.sqrt(float(np.mean(np.concatenate(rel_sq_list(test_a, ta_preds_ens["M5a_Hybrid_Ridge"])))))
    ta_gbdt_ens = math.sqrt(float(np.mean(np.concatenate(rel_sq_list(test_a, ta_preds_ens["M5b_Hybrid_GBDT"])))))

    def evr(rms_m: float, rms_base: float, sig: float) -> float:
        return float(100.0 * (1.0 - (rms_m ** 2 - sig ** 2) / (rms_base ** 2 - sig ** 2)))

    excess_var_point = {
        "sigma_mc_pct": sigma_mc,
        "cv_rms_exact_pct": {"M1_Physics": round(cv_phys, 4), "M5a_Hybrid_Ridge": round(cv_ridge, 4), "M5b_Hybrid_GBDT_ens": round(cv_gbdt_ens, 4)},
        "cv_evr_pct": {
            "M5a_Hybrid_Ridge": round(evr(cv_ridge, cv_phys, sigma_mc), 2),
            "M5b_Hybrid_GBDT_ens": round(evr(cv_gbdt_ens, cv_phys, sigma_mc), 2),
            "M5b_Hybrid_GBDT_table3_162": round(evr(1.62, 1.92, sigma_mc), 2),
            "M5a_Hybrid_Ridge_table3_160": round(evr(1.60, 1.92, sigma_mc), 2),
        },
        "test_a_rms_exact_pct": {"M1_Physics": round(ta_phys, 4), "M5a_Hybrid_Ridge": round(ta_ridge, 4), "M5b_Hybrid_GBDT_ens": round(ta_gbdt_ens, 4)},
        "test_a_evr_pct": {
            "M5a_Hybrid_Ridge": round(evr(ta_ridge, ta_phys, sigma_mc), 2),
            "M5b_Hybrid_GBDT_ens": round(evr(ta_gbdt_ens, ta_phys, sigma_mc), 2),
            "M5b_Hybrid_GBDT_table3_196": round(evr(1.96, 2.18, sigma_mc), 2),
        },
    }

    return {
        "paired_cluster_bootstrap": boot_splits,
        "test_a_unfitted_w_exact_a_baseline": exact_a_k_diag,
        "test_a_signed_bias_and_worst_pin": test_a_bias_and_worst,
        "excess_variance_reduction_point": excess_var_point,
    }


# =============================================================================
# M5 & M7: Reactivity Accounting & Physics-Model Consistency Checks
# =============================================================================
def build_264_kernel_custom(
    c2g: dict,
    max_mode: int = 60,
    form_factor: str = "disk",
) -> Tuple[np.ndarray, dict]:
    """Build 264x264 kernel with selectable cosine-mode cutoff and disk vs ring form factor."""
    derived = compute_two_group_derived(c2g)
    k0_2g = derived["k0_2g"]
    L = float(ASSY_PITCH_CM)
    A = L * L
    bar_phi_2 = derived["Phi2_total_2g"] / A

    coords = np.array([pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)
    xs, ys = coords[:, 0], coords[:, 1]
    N = len(FUEL_PINS)

    m_vals = np.arange(0, max_mode + 1)
    eps = np.where(m_vals == 0, 1.0, 2.0)
    cx = np.sqrt(eps[:, None] / L) * np.cos(np.outer(m_vals * math.pi / L, xs))
    cy = np.sqrt(eps[:, None] / L) * np.cos(np.outer(m_vals * math.pi / L, ys))

    mm, nn = np.meshgrid(m_vals, m_vals, indexing="ij")
    q_grid = np.sqrt((mm * math.pi / L) ** 2 + (nn * math.pi / L) ** 2)

    def ff(q_val: np.ndarray | float) -> np.ndarray | float:
        if form_factor == "disk":
            return disk_form_factor(q_val, R_FUEL_CM)
        elif form_factor == "ring":
            return j0(np.asarray(q_val, dtype=float) * R_FUEL_CM)
        raise ValueError(form_factor)

    W = np.zeros_like(q_grid, dtype=float)
    nz = (mm > 0) | (nn > 0)
    q_nz = q_grid[nz]
    W[nz] = g_of_q(q_nz, c2g, k0_2g) * (np.asarray(ff(q_nz), dtype=float) ** 2) / bar_phi_2
    W[0, 0] = derived["G_00"] / bar_phi_2

    psi = (cx[:, None, :] * cy[None, :, :]).reshape(-1, N)
    H_full = (psi * W.reshape(-1)[:, None]).T @ psi

    # Free-space self term c_self
    d1, d2 = float(c2g["D_1"]), float(c2g["D_2"])
    sr1, sr2 = float(c2g["Sigma_r1"]), float(c2g["Sigma_r2"])
    s12, s21 = float(c2g["Sigma_12"]), float(c2g["Sigma_21"])

    def integrand(q: float) -> float:
        q2 = q * q
        g_nf = (d1 * q2 + sr1) / ((d1 * q2 + sr1) * (d2 * q2 + sr2) - s12 * s21)
        f = float(ff(q))
        return g_nf * (f * f) * q

    if form_factor == "disk":
        val, _ = quad(integrand, 0.0, np.inf, limit=200, epsabs=1e-10, epsrel=1e-9)
    else:
        # Oscillatory tail J_0^2(q r_f) * q / q^2 ~ 1/(pi r_f q^2); integrate piecewise to q=400 + analytic tail
        edges = [0.0, 5.0, 15.0, 35.0, 75.0, 150.0, 300.0, 600.0]
        val = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            v, _ = quad(integrand, a, b, limit=400, epsabs=1e-10, epsrel=1e-8)
            val += v
        # Analytic tail for q > q_max: average J_0^2(q r) ~ 1/(pi q r), g_nf ~ 1/(D_2 q^2) -> int_{q_max}^inf dq / (pi r D_2 q^2) = 1 / (pi r D_2 q_max)
        val += 1.0 / (math.pi * R_FUEL_CM * d2 * edges[-1])

    c_self = val / (2.0 * math.pi * bar_phi_2)
    H_full = H_full - c_self * np.eye(N)
    return H_full, {"c_self": float(c_self), "max_mode": max_mode, "form_factor": form_factor}


def run_m5_m7_audit(
    ds: dict,
    all_runs: Sequence[dict],
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    fitted: dict,
    kernels_by_clean: Dict[str, np.ndarray],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    s0_nom, lam_nom = fitted["s0_nom"], fitted["lam_nom"]
    k0_nom = k0_mc_by_clean["A0_clean_nominal"]
    w_nom = w_by_clean["A0_clean_nominal"]
    c2g_nom = ds["clean_runs"]["A0_clean_nominal"]["two_group_constants"]

    # --- 1. 10,000-layout screening envelope in BOTH Delta k_inf AND true reactivity Delta rho ---
    lookup = build_264_lookup_tables(ds["clean_runs"]["A0_clean_nominal"], kernels_by_clean["A0_clean_nominal"])
    layouts_idx, categories = generate_10k_n16_candidates(lookup, seed=20260430)
    cat_arr = np.array(categories)
    M, N = layouts_idx.shape

    ap_10k, X_hyb_10k = eval_batch_physics_and_hybrid_features(layouts_idx, lookup, s0_nom, lam_nom)
    r_hats = [np.clip(m.model.predict(X_hyb_10k), -0.35, 0.35).reshape(M, N) for m in fitted["M5b_Hybrid_GBDT"]]
    a_hyb_10k = ap_10k * (1.0 + np.mean(r_hats, axis=0))

    worth_hyb = np.sum(a_hyb_10k, axis=1)
    dk_pcm = w_nom * worth_hyb * 1e5
    k_pred = k0_nom - w_nom * worth_hyb
    # True reactivity worth magnitude: |Delta rho| = (1/k_inf - 1/k_0) * 1e5 pcm (positive worth magnitude)
    drho_pcm = (1.0 / k_pred - 1.0 / k0_nom) * 1e5

    oct_mask = cat_arr == "octant_symmetric"
    unc_mask = ~oct_mask

    def env_stats(mask: np.ndarray) -> dict:
        dk_s = dk_pcm[mask]
        dr_s = drho_pcm[mask]
        k_s = k_pred[mask]
        return {
            "n_layouts": int(np.sum(mask)),
            "k_inf_min": round(float(np.min(k_s)), 5),
            "k_inf_max": round(float(np.max(k_s)), 5),
            "delta_kinf_min_pcm": round(float(np.min(dk_s)), 1),
            "delta_kinf_median_pcm": round(float(np.median(dk_s)), 1),
            "delta_kinf_max_pcm": round(float(np.max(dk_s)), 1),
            "delta_kinf_spread_pcm": round(float(np.max(dk_s) - np.min(dk_s)), 1),
            "delta_rho_min_pcm": round(float(np.min(dr_s)), 1),
            "delta_rho_median_pcm": round(float(np.median(dr_s)), 1),
            "delta_rho_max_pcm": round(float(np.max(dr_s)), 1),
            "delta_rho_spread_pcm": round(float(np.max(dr_s) - np.min(dr_s)), 1),
        }

    # Verify exact source of 24-pin symmetric-vs-clustered shift in Block A (and Stage 1)
    n24_sym = [r for r in test_a if r["n_pins"] == 24 and map_test_a_family(r["layout_family"]) == "Symmetric"]
    n24_clus = [r for r in test_a if r["n_pins"] == 24 and map_test_a_family(r["layout_family"]) == "Clustered"]
    n24_rows = {
        "symmetric_runs": [
            {"run_id": r["run_id"], "k_inf": round(r["k_inf"], 5), "sum_a": round(float(np.sum(r["a_tot"])), 5),
             "delta_kinf_from_k0_pcm": round((k0_nom - r["k_inf"]) * 1e5, 1),
             "delta_rho_from_k0_pcm": round((1.0 / r["k_inf"] - 1.0 / k0_nom) * 1e5, 1)}
            for r in n24_sym
        ],
        "clustered_runs": [
            {"run_id": r["run_id"], "k_inf": round(r["k_inf"], 5), "sum_a": round(float(np.sum(r["a_tot"])), 5),
             "delta_kinf_from_k0_pcm": round((k0_nom - r["k_inf"]) * 1e5, 1),
             "delta_rho_from_k0_pcm": round((1.0 / r["k_inf"] - 1.0 / k0_nom) * 1e5, 1)}
            for r in n24_clus
        ],
    }
    k_sym_min = min(r["k_inf"] for r in n24_sym)
    k_sym_mean = float(np.mean([r["k_inf"] for r in n24_sym]))
    k_clus_max = max(r["k_inf"] for r in n24_clus)
    k_clus_mean = float(np.mean([r["k_inf"] for r in n24_clus]))
    # Stage 1 exact pair (also in Block A: A4_n24_sym_01_stage1 vs A4_n24_clus_01_stage1)
    s1_sym = next((r for r in n24_sym if "stage1" in r["run_id"]), n24_sym[0])
    s1_clus = next((r for r in n24_clus if "stage1" in r["run_id"]), n24_clus[0])
    n24_shifts = {
        "stage1_pair": {
            "sym_run_id": s1_sym["run_id"], "clus_run_id": s1_clus["run_id"],
            "k_sym": round(s1_sym["k_inf"], 5), "k_clus": round(s1_clus["k_inf"], 5),
            "delta_kinf_clus_minus_sym_pcm": round((s1_clus["k_inf"] - s1_sym["k_inf"]) * 1e5, 1),
            "delta_rho_clus_minus_sym_pcm": round((1.0 / s1_sym["k_inf"] - 1.0 / s1_clus["k_inf"]) * 1e5, 1),
        },
        "blockA_n24_mean_clus_minus_sym": {
            "k_sym_mean": round(k_sym_mean, 5), "k_clus_mean": round(k_clus_mean, 5),
            "delta_kinf_pcm": round((k_clus_mean - k_sym_mean) * 1e5, 1),
            "delta_rho_pcm": round((1.0 / k_sym_mean - 1.0 / k_clus_mean) * 1e5, 1),
        },
        "blockA_n24_max_envelope_clus_minus_sym": {
            "k_sym_min": round(k_sym_min, 5), "k_clus_max": round(k_clus_max, 5),
            "delta_kinf_pcm": round((k_clus_max - k_sym_min) * 1e5, 1),
            "delta_rho_pcm": round((1.0 / k_sym_min - 1.0 / k_clus_max) * 1e5, 1),
        },
        "runs": n24_rows,
    }

    # --- 2. Cosine-mode cutoff convergence (M in {20, 40, 60, 80, 100}) ---
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    pin_idxs_by_id = {
        rid: np.array([PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in raw["absorber_pins"]], dtype=int)
        for rid, raw in raw_by_id.items()
    }

    def eval_custom_H_on_blockA(H_264: np.ndarray) -> dict:
        tr_sub = [dict(r, H=H_264[np.ix_(pin_idxs_by_id[r["run_id"]], pin_idxs_by_id[r["run_id"]])]) for r in train_cv]
        ta_sub = [dict(r, H=H_264[np.ix_(pin_idxs_by_id[r["run_id"]], pin_idxs_by_id[r["run_id"]])]) for r in test_a]
        s0_c, lam_c = fit_physics_parameters(tr_sub)

        folds = sorted({int(r["cv_fold"]) for r in tr_sub})
        oof = {}
        for f in folds:
            tr_f = [r for r in tr_sub if int(r["cv_fold"]) != f]
            va_f = [r for r in tr_sub if int(r["cv_fold"]) == f]
            s0_f, lam_f = fit_physics_parameters(tr_f)
            for r in va_f:
                oof[r["run_id"]] = predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f)
        cv_m = compute_metrics(tr_sub, [oof[r["run_id"]] for r in tr_sub], k0_mc_by_clean, w_by_clean)
        ta_m = compute_metrics(ta_sub, [predict_physics_absorption(r["p_clean"], r["H"], s0_c, lam_c) for r in ta_sub], k0_mc_by_clean, w_by_clean)
        ta_fam = {
            fam: compute_metrics(
                [r for r in ta_sub if map_test_a_family(r["layout_family"]) == fam],
                [predict_physics_absorption(r["p_clean"], r["H"], s0_c, lam_c) for r in ta_sub if map_test_a_family(r["layout_family"]) == fam],
                k0_mc_by_clean, w_by_clean,
            )["pin_rms_pct"]
            for fam in ("Symmetric", "Random", "Clustered")
        }
        return {
            "s0": round(s0_c, 6),
            "lambda": round(lam_c, 5),
            "cv_pin_rms_pct": round(cv_m["pin_rms_pct"], 4),
            "test_a_all_pin_rms_pct": round(ta_m["pin_rms_pct"], 4),
            "test_a_sym_pct": round(ta_fam["Symmetric"], 4),
            "test_a_rand_pct": round(ta_fam["Random"], 4),
            "test_a_clus_pct": round(ta_fam["Clustered"], 4),
            "test_a_k_rms_pcm": round(ta_m["k_rms_pcm"], 2),
        }

    H_by_mode = {}
    meta_by_mode = {}
    for M_cut in (20, 40, 60, 80, 100):
        H_m, meta_m = build_264_kernel_custom(c2g_nom, max_mode=M_cut, form_factor="disk")
        H_by_mode[M_cut] = H_m
        meta_by_mode[M_cut] = meta_m

    mode_convergence = []
    H_ref_100 = H_by_mode[100]
    H_ref_80 = H_by_mode[80]
    for M_cut in (20, 40, 60, 80, 100):
        H_m = H_by_mode[M_cut]
        diff80 = np.abs(H_m - H_ref_80)
        diff100 = np.abs(H_m - H_ref_100)
        off_mask = ~np.eye(H_m.shape[0], dtype=bool)
        ev = eval_custom_H_on_blockA(H_m)
        mode_convergence.append({
            "max_mode": M_cut,
            "c_self": round(meta_by_mode[M_cut]["c_self"], 5),
            "max_abs_diff_vs_M80": float(f"{np.max(diff80):.4e}"),
            "max_offdiag_diff_vs_M80": float(f"{np.max(diff80[off_mask]):.4e}"),
            "max_abs_diff_vs_M100": float(f"{np.max(diff100):.4e}"),
            **ev,
        })

    # --- 3. Form-factor sensitivity: Uniform disk vs Surface-ring J_0(q r_f) ---
    H_ring_60, meta_ring_60 = build_264_kernel_custom(c2g_nom, max_mode=60, form_factor="ring")
    H_ring_100, meta_ring_100 = build_264_kernel_custom(c2g_nom, max_mode=100, form_factor="ring")
    form_factor_sens = {
        "disk_M60": {"c_self": round(meta_by_mode[60]["c_self"], 5), **eval_custom_H_on_blockA(H_by_mode[60])},
        "ring_J0_M60": {
            "c_self": round(meta_ring_60["c_self"], 5),
            "max_offdiag_diff_vs_disk": float(f"{np.max(np.abs((H_ring_60 - H_by_mode[60])[~np.eye(264, dtype=bool)])):.4e}"),
            **eval_custom_H_on_blockA(H_ring_60),
        },
        "ring_J0_M100": {
            "c_self": round(meta_ring_100["c_self"], 5),
            "max_offdiag_diff_vs_disk": float(f"{np.max(np.abs((H_ring_100 - H_by_mode[100])[~np.eye(264, dtype=bool)])):.4e}"),
            **eval_custom_H_on_blockA(H_ring_100),
        },
    }

    # --- 4. Positivity & conditioning across all 354 poisoned runs & 10,000 screened N=16 layouts ---
    # Fit regime-specific (s0, lam) for each of the 12 regimes so every Block B run uses its regime params
    reg_params = {"nominal_hfp": (s0_nom, lam_nom)}
    for cid, _, _ in REGIME_ORDER[1:]:
        sub = [r for r in all_runs if r["condition_id"] == cid]
        reg_params[cid] = fit_physics_parameters(sub)

    min_eig_354 = float("inf")
    max_cond_354 = 0.0
    min_a_354 = float("inf")
    worst_eig_run = None
    worst_cond_run = None
    for r in all_runs:
        s0_r, lam_r = reg_params[r["condition_id"]]
        s = s0_r * r["p_clean"]
        sqrt_s = np.sqrt(s)
        # Similarity transform: I + lam * S^{1/2} H S^{1/2} is symmetric with exact same eigenvalues as I + lam * S H
        M_sym = np.eye(r["n_pins"]) + lam_r * (sqrt_s[:, None] * r["H"] * sqrt_s[None, :])
        M_sym = 0.5 * (M_sym + M_sym.T)
        eigs = np.linalg.eigvalsh(M_sym)
        lam_min = float(eigs[0])
        A_mat = np.eye(r["n_pins"]) + lam_r * (s[:, None] * r["H"])
        cond_val = float(np.linalg.cond(A_mat))
        a_p = predict_physics_absorption(r["p_clean"], r["H"], s0_r, lam_r)
        if lam_min < min_eig_354:
            min_eig_354 = lam_min
            worst_eig_run = r["run_id"]
        if cond_val > max_cond_354:
            max_cond_354 = cond_val
            worst_cond_run = r["run_id"]
        min_a_354 = min(min_a_354, float(np.min(a_p)))

    # All 10,000 screened N=16 layouts
    p_10k = lookup["p_clean_264"][layouts_idx]
    H_10k = lookup["H_nom"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
    s_10k = s0_nom * p_10k
    sq_10k = np.sqrt(s_10k)
    M_sym_10k = np.eye(N)[None, :, :] + lam_nom * (sq_10k[:, :, None] * H_10k * sq_10k[:, None, :])
    M_sym_10k = 0.5 * (M_sym_10k + np.swapaxes(M_sym_10k, 1, 2))
    eigs_10k = np.linalg.eigvalsh(M_sym_10k)
    min_eig_10k = float(np.min(eigs_10k[:, 0]))
    max_eig_10k = float(np.max(eigs_10k[:, -1]))
    max_cond_sym_10k = float(np.max(eigs_10k[:, -1] / eigs_10k[:, 0]))

    positivity_cond = {
        "all_354_poisoned_runs": {
            "n_runs": len(all_runs),
            "min_eigenvalue_sym_similarity": round(min_eig_354, 5),
            "worst_eig_run_id": worst_eig_run,
            "max_cond_number_2norm": round(max_cond_354, 4),
            "worst_cond_run_id": worst_cond_run,
            "min_predicted_a_i": round(min_a_354, 6),
            "all_strictly_positive": bool(min_eig_354 > 0.0 and min_a_354 > 0.0),
        },
        "all_10000_screened_n16_layouts": {
            "n_layouts": M,
            "min_eigenvalue_sym_similarity": round(min_eig_10k, 5),
            "max_eigenvalue_sym_similarity": round(max_eig_10k, 5),
            "max_cond_number_sym": round(max_cond_sym_10k, 4),
            "min_predicted_a_phys": round(float(np.min(ap_10k)), 6),
            "min_predicted_a_hybrid_gbdt": round(float(np.min(a_hyb_10k)), 6),
            "all_strictly_positive": bool(min_eig_10k > 0.0 and float(np.min(ap_10k)) > 0.0 and float(np.min(a_hyb_10k)) > 0.0),
        },
    }

    # --- 5. Clean pin power p_i spread (m2) & Exact 2x2 thermal vs fast/epithermal worth split ---
    p_spread_by_clean = {}
    worth_split_by_clean = {}
    for cid, cr in ds["clean_runs"].items():
        pvals = np.array([float(row[2]) for row in cr["clean_pin_powers"]], dtype=float)
        p_spread_by_clean[cid] = {
            "n_pins": int(len(pvals)),
            "min": round(float(np.min(pvals)), 5),
            "max": round(float(np.max(pvals)), 5),
            "range": round(float(np.max(pvals) - np.min(pvals)), 5),
            "mean": round(float(np.mean(pvals)), 5),
            "std": round(float(np.std(pvals, ddof=1)), 5),
            "cv_pct": round(float(np.std(pvals, ddof=1) / np.mean(pvals) * 100.0), 3),
        }
        d2g = compute_two_group_derived(cr["two_group_constants"])
        w2 = float(d2g["w"])       # thermal sink worth
        w1 = float(d2g["k0_2g"])   # exact fast/epithermal sink worth from 2x2 flat-mode system!
        worth_split_by_clean[cid] = {
            "w1_epithermal_fast": round(w1, 5),
            "w2_thermal": round(w2, 5),
            "ratio_w1_over_w2": round(w1 / w2, 5),
            "epithermal_worth_deficit_pct": round((1.0 - w1 / w2) * 100.0, 2),
        }

    # Test 1-worth (k0 - w2 * sum a_tot) vs 2-worth (k0 - w1 * sum a_epi - w2 * sum a_th) using exact MC a_th, a_epi
    worth_test_by_regime = {}
    raw_runs = ds["runs"]
    for cid, label, _ in REGIME_ORDER:
        if cid == "nominal_hfp":
            sub_raws = [r for r in raw_runs if r["split"] == "train_cv"]
        else:
            sub_raws = [r for r in raw_runs if r["condition"]["condition_id"] == cid]
        e1_list, e2_list = [], []
        for r in sub_raws:
            cref = r["clean_ref"]
            k0 = k0_mc_by_clean[cref]
            w1 = worth_split_by_clean[cref]["w1_epithermal_fast"]
            w2 = worth_split_by_clean[cref]["w2_thermal"]
            a_th_sum = sum(float(p["abs_thermal"]) for p in r["absorber_pins"])
            a_ep_sum = sum(float(p["abs_epithermal"]) for p in r["absorber_pins"])
            a_tot_sum = sum(float(p["abs_total"]) for p in r["absorber_pins"])
            e1_list.append((k0 - w2 * a_tot_sum - float(r["k_inf"])) * 1e5)
            e2_list.append((k0 - w1 * a_ep_sum - w2 * a_th_sum - float(r["k_inf"])) * 1e5)
        e1, e2 = np.asarray(e1_list), np.asarray(e2_list)
        worth_test_by_regime[cid] = {
            "w2_only_bias_pcm": round(float(np.mean(e1)), 1),
            "w2_only_rms_pcm": round(float(np.sqrt(np.mean(e1 ** 2))), 1),
            "two_group_w1_w2_bias_pcm": round(float(np.mean(e2)), 1),
            "two_group_w1_w2_rms_pcm": round(float(np.sqrt(np.mean(e2 ** 2))), 1),
        }

    # Also on Test A (36 runs)
    ta_raws = [r for r in raw_runs if r["split"] == "test_extrap_A"]
    w1_nom = worth_split_by_clean["A0_clean_nominal"]["w1_epithermal_fast"]
    w2_nom = worth_split_by_clean["A0_clean_nominal"]["w2_thermal"]
    ta_e1 = np.array([(k0_nom - w2_nom * sum(float(p["abs_total"]) for p in r["absorber_pins"]) - float(r["k_inf"])) * 1e5 for r in ta_raws])
    ta_e2 = np.array([(k0_nom - w1_nom * sum(float(p["abs_epithermal"]) for p in r["absorber_pins"]) - w2_nom * sum(float(p["abs_thermal"]) for p in r["absorber_pins"]) - float(r["k_inf"])) * 1e5 for r in ta_raws])
    worth_test_by_regime["test_a_36runs"] = {
        "w2_only_bias_pcm": round(float(np.mean(ta_e1)), 1),
        "w2_only_rms_pcm": round(float(np.sqrt(np.mean(ta_e1 ** 2))), 1),
        "two_group_w1_w2_bias_pcm": round(float(np.mean(ta_e2)), 1),
        "two_group_w1_w2_rms_pcm": round(float(np.sqrt(np.mean(ta_e2 ** 2))), 1),
    }

    return {
        "screening_10k_reactivity_accounting": {
            "all_10000": env_stats(np.ones(M, dtype=bool)),
            "octant_symmetric_2628": env_stats(oct_mask),
            "unconstrained_7372": env_stats(unc_mask),
        },
        "n24_sym_vs_clustered_shift_verification": n24_shifts,
        "mode_cutoff_convergence": mode_convergence,
        "form_factor_sensitivity": form_factor_sens,
        "positivity_and_conditioning": positivity_cond,
        "clean_pin_power_spread": p_spread_by_clean,
        "two_group_thermal_vs_epithermal_worth_split": {
            "by_clean_lattice": worth_split_by_clean,
            "exact_mc_absorption_kinf_check": worth_test_by_regime,
        },
    }


# =============================================================================
# M8: Noise Floor CIs & Propagated Excess-Variance Reduction CIs
# =============================================================================
def run_m8_audit(ds: dict, m3_res: dict) -> dict:
    rng = np.random.default_rng(BOOT_SEED + 800)
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    dups = sorted(
        [r for r in ds["runs"] if r["split"] == "noise_dup"],
        key=lambda r: (int(r["n_pins"]), r["run_id"]),
    )

    pair_rel_sq: List[np.ndarray] = []
    pair_rep_var: List[np.ndarray] = []
    pair_dk_sq_pcm: List[float] = []
    for dup in dups:
        orig = raw_by_id[dup["duplicate_of"]]
        a1 = np.array([float(p["abs_total"]) for p in orig["absorber_pins"]], dtype=float)
        s1 = np.array([float(p["abs_total_std"]) for p in orig["absorber_pins"]], dtype=float)
        a2 = np.array([float(p["abs_total"]) for p in dup["absorber_pins"]], dtype=float)
        s2 = np.array([float(p["abs_total_std"]) for p in dup["absorber_pins"]], dtype=float)
        rel_diff = (a1 - a2) / (0.5 * (a1 + a2))
        pair_rel_sq.append((rel_diff ** 2) / 2.0)  # single-run variance estimate per pin
        pair_rep_var.append(0.5 * ((s1 / a1) ** 2 + (s2 / a2) ** 2))
        dk_pcm = (float(orig["k_inf"]) - float(dup["k_inf"])) * 1e5
        pair_dk_sq_pcm.append((dk_pcm ** 2) / 2.0)

    all_pin_var = np.concatenate(pair_rel_sq)
    all_rep_var = np.concatenate(pair_rep_var)
    n_pins = len(all_pin_var)
    n_pairs = len(pair_rel_sq)

    sigma_pin_pct = float(math.sqrt(np.mean(all_pin_var)) * 100.0)
    rep_pin_pct = float(math.sqrt(np.mean(all_rep_var)) * 100.0)
    infl_point = sigma_pin_pct / rep_pin_pct
    sigma_k_pcm = float(math.sqrt(np.mean(pair_dk_sq_pcm)))

    # 1. Exact Chi-square 95% CI (assuming df = 87 independent pin differences; df = 8 for k_inf)
    chi_pin_lo = float(sigma_pin_pct * math.sqrt(n_pins / chi2.ppf(0.975, df=n_pins)))
    chi_pin_hi = float(sigma_pin_pct * math.sqrt(n_pins / chi2.ppf(0.025, df=n_pins)))
    chi_k_lo = float(sigma_k_pcm * math.sqrt(n_pairs / chi2.ppf(0.975, df=n_pairs)))
    chi_k_hi = float(sigma_k_pcm * math.sqrt(n_pairs / chi2.ppf(0.025, df=n_pairs)))

    # 2. Pin-level bootstrap (10,000 replicates)
    idx_pin = rng.integers(0, n_pins, size=(N_BOOT, n_pins))
    pin_boot_sig = np.sqrt(np.mean(all_pin_var[idx_pin], axis=1)) * 100.0
    pin_boot_rep = np.sqrt(np.mean(all_rep_var[idx_pin], axis=1)) * 100.0
    pin_boot_infl = pin_boot_sig / pin_boot_rep

    # 3. Pair-clustered bootstrap over the 8 duplicate pairs (10,000 replicates)
    pair_sums = np.array([float(np.sum(v)) for v in pair_rel_sq], dtype=float)
    pair_rep_sums = np.array([float(np.sum(v)) for v in pair_rep_var], dtype=float)
    pair_cnts = np.array([len(v) for v in pair_rel_sq], dtype=float)
    dk_sq_arr = np.asarray(pair_dk_sq_pcm, dtype=float)

    idx_pair = rng.integers(0, n_pairs, size=(N_BOOT, n_pairs))
    cl_boot_sig = np.sqrt(np.sum(pair_sums[idx_pair], axis=1) / np.sum(pair_cnts[idx_pair], axis=1)) * 100.0
    cl_boot_rep = np.sqrt(np.sum(pair_rep_sums[idx_pair], axis=1) / np.sum(pair_cnts[idx_pair], axis=1)) * 100.0
    cl_boot_infl = cl_boot_sig / cl_boot_rep
    cl_boot_k = np.sqrt(np.mean(dk_sq_arr[idx_pair], axis=1))

    # Propagate noise-floor uncertainty into Excess Variance Reduction (EVR%)
    def evr_interval(rms_hyb: float, rms_phys: float, sig_lo: float, sig_hi: float) -> dict:
        def f(s: float) -> float:
            return float(100.0 * (1.0 - (rms_hyb ** 2 - s ** 2) / (rms_phys ** 2 - s ** 2)))
        # EVR is monotonically increasing in s (since rms_hyb < rms_phys)
        v_pt = f(sigma_pin_pct)
        v_lo, v_hi = f(sig_lo), f(sig_hi)
        return {
            "point_pct": round(v_pt, 2),
            "ci95_pct": [round(min(v_lo, v_hi), 2), round(max(v_lo, v_hi), 2)],
        }

    ev_pt = m3_res["excess_variance_reduction_point"]
    cv_phys = ev_pt["cv_rms_exact_pct"]["M1_Physics"]
    cv_ridge = ev_pt["cv_rms_exact_pct"]["M5a_Hybrid_Ridge"]
    cv_gbdt = ev_pt["cv_rms_exact_pct"]["M5b_Hybrid_GBDT_ens"]
    ta_phys = ev_pt["test_a_rms_exact_pct"]["M1_Physics"]
    ta_ridge = ev_pt["test_a_rms_exact_pct"]["M5a_Hybrid_Ridge"]
    ta_gbdt = ev_pt["test_a_rms_exact_pct"]["M5b_Hybrid_GBDT_ens"]

    ci_methods = {
        "chi_square_df87": (chi_pin_lo, chi_pin_hi),
        "pin_bootstrap": (float(np.percentile(pin_boot_sig, 2.5)), float(np.percentile(pin_boot_sig, 97.5))),
        "pair_cluster_bootstrap": (float(np.percentile(cl_boot_sig, 2.5)), float(np.percentile(cl_boot_sig, 97.5))),
    }
    evr_prop = {}
    for mkey, (slo, shi) in ci_methods.items():
        evr_prop[mkey] = {
            "noise_ci95_pct": [round(slo, 4), round(shi, 4)],
            "cv_hybrid_ridge_exact": evr_interval(cv_ridge, cv_phys, slo, shi),
            "cv_hybrid_gbdt_exact": evr_interval(cv_gbdt, cv_phys, slo, shi),
            "cv_hybrid_gbdt_table3_162_vs_192": evr_interval(1.62, 1.92, slo, shi),
            "test_a_hybrid_ridge_exact": evr_interval(ta_ridge, ta_phys, slo, shi),
            "test_a_hybrid_gbdt_exact": evr_interval(ta_gbdt, ta_phys, slo, shi),
        }

    return {
        "n_pairs": n_pairs,
        "n_paired_pins": n_pins,
        "pin_noise_floor_pct": {
            "point": round(sigma_pin_pct, 4),
            "reported_point": round(rep_pin_pct, 4),
            "chi_square_df87_ci95": [round(chi_pin_lo, 4), round(chi_pin_hi, 4)],
            "pin_bootstrap_ci95": [round(float(np.percentile(pin_boot_sig, 2.5)), 4), round(float(np.percentile(pin_boot_sig, 97.5)), 4)],
            "pair_cluster_bootstrap_ci95": [round(float(np.percentile(cl_boot_sig, 2.5)), 4), round(float(np.percentile(cl_boot_sig, 97.5)), 4)],
        },
        "pin_inflation_ratio": {
            "point": round(infl_point, 4),
            "pin_bootstrap_ci95": [round(float(np.percentile(pin_boot_infl, 2.5)), 4), round(float(np.percentile(pin_boot_infl, 97.5)), 4)],
            "pair_cluster_bootstrap_ci95": [round(float(np.percentile(cl_boot_infl, 2.5)), 4), round(float(np.percentile(cl_boot_infl, 97.5)), 4)],
        },
        "k_inf_noise_floor_pcm": {
            "point": round(sigma_k_pcm, 2),
            "chi_square_df8_ci95": [round(chi_k_lo, 2), round(chi_k_hi, 2)],
            "pair_cluster_bootstrap_ci95": [round(float(np.percentile(cl_boot_k, 2.5)), 2), round(float(np.percentile(cl_boot_k, 97.5)), 2)],
        },
        "propagated_excess_variance_reduction": evr_prop,
    }


# =============================================================================
# Concise Console Reporter & Main
# =============================================================================
def print_report(out: dict) -> None:
    print("\n" + "=" * 100)
    print("REVISION STEP 1: ZERO-OPENMC STATISTICAL, BASELINE & PHYSICS-CONSISTENCY AUDIT")
    print("=" * 100)

    # M1
    m1 = out["M1_loro_lambda_and_uncertainty"]
    print("\n[M1] 12-Regime Parameter Uncertainties (Gauss-Newton & Layout-Clustered SEs)")
    print(f"{'Regime':14s} | {'s0 +/- SE_GN (SE_cl)':28s} | {'lam +/- SE_GN (SE_cl)':26s} | {'corr_GN':7s} | {'RMS%':5s}")
    print("-" * 92)
    for r in m1["regime_fits_with_se"]:
        print(
            f"{r['condition_id']:14s} | {r['s0']:.6f} +/- {r['se_s0_gn']:.6f} ({r['se_s0_cluster']:.6f}) | "
            f"{r['lambda']:.4f} +/- {r['se_lam_gn']:.4f} ({r['se_lam_cluster']:.4f}) | {r['corr_s0_lam_gn']:+7.3f} | {r['pin_rms_pct']:5.2f}"
        )

    print("\n[M1] LORO Affine lambda(f_epi) Scaling & Bootstrap 95% CIs")
    for k in ("loro_11_fissile", "loro_10_gd"):
        d = m1[k]
        ins = d["in_sample_affine"]
        lo = d["loro_affine"]
        print(
            f"  {d['subset_name']:18s}: a={ins['intercept']:.4f} (boot CI {ins['boot_ci95_intercept']}), "
            f"b={ins['slope']:.4f} (boot CI {ins['boot_ci95_slope']}) | "
            f"in-sample R2={ins['r2']:.4f} (RMSE={ins['rmse']:.4f}) | "
            f"LORO R2={lo['r2']:.4f} (RMSE={lo['rmse']:.4f}) [origin LORO R2={d['loro_origin']['r2']:.4f}]"
        )
    print("  Table 5 Strictly-LORO 1-param Affine OOD Rescore (note: f_epi from 1-shot target anchor!):")
    for tag in ("gd10_loro", "fissile11_loro"):
        gs = m1["table5_loro_ood_rescore"][tag]["group_summary"]
        for mkey in ("M1_Physics_1s_loro_aff", "M5b_Hybrid_GBDT_1s_loro_aff"):
            print(
                f"    [{tag:14s}] {mkey:28s}: TestB={gs['test_B_all9'][mkey]['mean_pin_rms_pct']:.2f}% "
                f"({gs['test_B_all9'][mkey]['mean_k_rms_pcm']:.1f} pcm) | "
                f"TestC={gs['test_C_alt2'][mkey]['mean_pin_rms_pct']:.2f}% | "
                f"All11={gs['all_11_ood'][mkey]['mean_pin_rms_pct']:.2f}% ({gs['all_11_ood'][mkey]['mean_k_rms_pcm']:.1f} pcm)"
            )

    # M2
    m2 = out["M2_stronger_baselines_and_matched_1shot"]
    print("\n[M2A] Empirical Free-Decay-Length Kernels vs Exact 2G Green's Kernel (CV=1.92%, TestA=2.18%, Clus=2.89%)")
    for v, d in m2["empirical_free_decay_kernels"].items():
        p = d["full_train_params"]
        print(
            f"  {v:15s} (p={p['n_params']}, L_eff={p['L_eff_cm']:.3f} cm, c0={p['c0']:.3f}): "
            f"CV={d['cv']['pin_rms_pct']:.2f}% | TestA={d['test_a_all']['pin_rms_pct']:.2f}% "
            f"(Sym={d['test_a_by_family']['Symmetric']['pin_rms_pct']:.2f}%, "
            f"Rand={d['test_a_by_family']['Random']['pin_rms_pct']:.2f}%, "
            f"Clus={d['test_a_by_family']['Clustered']['pin_rms_pct']:.2f}%, k={d['test_a_all']['k_rms_pcm']:.1f} pcm)"
        )

    print("\n[M2B] Direct Pure GBDT + Kernel Features Control (No Multiplicative Residual)")
    for k, d in m2["direct_gbdt_kernel_features_control"].items():
        o = d["ood_1shot_frozen_direct"]
        o2 = d["ood_1shot_plus_2param_loglin"]
        print(
            f"  {k:25s}: CV={d['cv']['pin_rms_pct']:.2f}% | TestA={d['test_a_all']['pin_rms_pct']:.2f}% "
            f"(Clus={d['test_a_by_family']['Clustered']['pin_rms_pct']:.2f}%) | "
            f"OOD11 frozen={o['all_11_ood_pin_rms_pct']:.2f}% (TestB={o['test_B_all9_pin_rms_pct']:.2f}%, TestC={o['test_C_alt2_pin_rms_pct']:.2f}%) | "
            f"+2p loglin={o2['all_11_ood_pin_rms_pct']:.2f}% (TestC={o2['test_C_alt2_pin_rms_pct']:.2f}%)"
        )

    print("\n[M2C] Matched 2-Param Log-Linear 1-Shot Recalibration for Pure ML/GNN/GP (vs 1-Param Scale)")
    for mname, gd in m2["matched_2param_1shot_pure_ml"]["group_summary"].items():
        tb, tc, a11 = gd["test_B_all9"], gd["test_C_alt2"], gd["all_11_ood"]
        print(
            f"  {mname:15s}: TestB {tb['scale_1p_pin_rms_pct']:.2f}% -> {tb['loglin_2p_pin_rms_pct']:.2f}% | "
            f"TestC {tc['scale_1p_pin_rms_pct']:.2f}% -> {tc['loglin_2p_pin_rms_pct']:.2f}% | "
            f"All11 {a11['scale_1p_pin_rms_pct']:.2f}% ({a11['scale_1p_k_rms_pcm']:.0f} pcm) -> "
            f"{a11['loglin_2p_pin_rms_pct']:.2f}% ({a11['loglin_2p_k_rms_pcm']:.0f} pcm)"
        )

    # M3
    m3 = out["M3_cluster_bootstrap_and_bias"]
    print("\n[M3] Layout-Level Paired Cluster Bootstrap (10,000 reps) 95% CIs & Permutation p-values")
    for sname in ("cv_5fold_200layouts", "test_a_all_36layouts", "test_a_clustered_12layouts", "ood_all11_1shot_macro_stratified_99layouts"):
        print(f"  -- {sname} --")
        for cname in ("Hybrid_GBDT_minus_Physics", "Hybrid_Ridge_minus_Physics", "Hybrid_GBDT_minus_Hybrid_GNN"):
            r = m3["paired_cluster_bootstrap"][sname][cname]
            print(
                f"     {cname:30s}: {r['rms_a_pct']:.3f}% - {r['rms_b_pct']:.3f}% = {r['diff_a_minus_b_pp']:+.3f} pp "
                f"95% CI [{r['ci95_pp'][0]:+.3f}, {r['ci95_pp'][1]:+.3f}], p={r['perm_p_two_sided']:.2e}, wins={r['layout_wins_a_better']}/{r['n_layouts']}"
            )

    exw = m3["test_a_unfitted_w_exact_a_baseline"]
    print(f"\n[M3] Test A Signed sum(a_i) Bias, Unfitted-w Cancellation (exact-a k bias={exw['k_w_only_bias_pcm']:+.1f} pcm, RMS={exw['k_w_only_rms_pcm']:.1f} pcm) & Worst-Pin Error")
    print(f"{'Model':18s} | {'PinBias%':8s} | {'sum(a)Bias%':11s} | {'k_from_a':9s} | {'k_totBias':9s} | {'k_totRMS':8s} | {'MaxPin%':8s} | {'P95%':6s}")
    print("-" * 96)
    for mname, d in m3["test_a_signed_bias_and_worst_pin"].items():
        print(
            f"{mname:18s} | {d['mean_pin_bias_pct']:+7.3f}% | {d['mean_sum_a_rel_bias_pct']:+10.3f}% | "
            f"{d['k_bias_from_sum_a_err_pcm']:+8.1f}  | {d['k_total_bias_pcm']:+8.1f}  | {d['k_total_rms_pcm']:8.1f} | "
            f"{d['pin_max_abs_pct_seed_mean']:7.2f}% | {d['pin_p95_abs_pct']:5.2f}%"
        )

    # M5 & M7
    m57 = out["M5_M7_reactivity_and_physics_consistency"]
    print("\n[M5] 10,000-Layout N=16 Envelope: Delta k_inf vs True Reactivity Delta rho = (1/k_inf - 1/k_0)*1e5")
    for k, d in m57["screening_10k_reactivity_accounting"].items():
        print(
            f"  {k:22s}: dK [{d['delta_kinf_min_pcm']:,.1f}, {d['delta_kinf_max_pcm']:,.1f}] (spread {d['delta_kinf_spread_pcm']:,.1f}) | "
            f"dRho [{d['delta_rho_min_pcm']:,.1f}, {d['delta_rho_max_pcm']:,.1f}] (spread {d['delta_rho_spread_pcm']:,.1f} pcm)"
        )
    s24 = m57["n24_sym_vs_clustered_shift_verification"]
    print(
        f"  N=24 Stage1 pair ({s24['stage1_pair']['sym_run_id']} vs {s24['stage1_pair']['clus_run_id']}): "
        f"dK={s24['stage1_pair']['delta_kinf_clus_minus_sym_pcm']:+.1f} pcm, dRho={s24['stage1_pair']['delta_rho_clus_minus_sym_pcm']:+.1f} pcm | "
        f"BlockA mean dK={s24['blockA_n24_mean_clus_minus_sym']['delta_kinf_pcm']:+.1f} pcm, dRho={s24['blockA_n24_mean_clus_minus_sym']['delta_rho_pcm']:+.1f} pcm"
    )

    print("\n[M7] Mode-Cutoff Convergence & Form-Factor Sensitivity (Disk vs Ring J0)")
    for row in m57["mode_cutoff_convergence"]:
        print(
            f"  M={row['max_mode']:3d} (disk): max|dH vs M80|={row['max_abs_diff_vs_M80']:.2e}, "
            f"s0={row['s0']:.6f}, lam={row['lambda']:.5f}, CV={row['cv_pin_rms_pct']:.3f}%, TestA={row['test_a_all_pin_rms_pct']:.3f}% (Clus={row['test_a_clus_pct']:.3f}%)"
        )
    for fk, fd in m57["form_factor_sensitivity"].items():
        print(
            f"  {fk:12s}: c_self={fd['c_self']:.4f}, s0={fd['s0']:.6f}, lam={fd['lambda']:.5f}, "
            f"CV={fd['cv_pin_rms_pct']:.3f}%, TestA={fd['test_a_all_pin_rms_pct']:.3f}% (Clus={fd['test_a_clus_pct']:.3f}%)"
        )
    pc = m57["positivity_and_conditioning"]
    print(
        f"  Positivity/Cond: 354 runs min_eig={pc['all_354_poisoned_runs']['min_eigenvalue_sym_similarity']:.4f}, "
        f"max_cond={pc['all_354_poisoned_runs']['max_cond_number_2norm']:.2f}, min_a={pc['all_354_poisoned_runs']['min_predicted_a_i']:.5f} | "
        f"10k N=16 min_eig={pc['all_10000_screened_n16_layouts']['min_eigenvalue_sym_similarity']:.4f}, "
        f"max_cond={pc['all_10000_screened_n16_layouts']['max_cond_number_sym']:.2f}, min_a_hyb={pc['all_10000_screened_n16_layouts']['min_predicted_a_hybrid_gbdt']:.5f}"
    )
    pn = m57["clean_pin_power_spread"]["A0_clean_nominal"]
    ws = m57["two_group_thermal_vs_epithermal_worth_split"]["by_clean_lattice"]["A0_clean_nominal"]
    wt = m57["two_group_thermal_vs_epithermal_worth_split"]["exact_mc_absorption_kinf_check"]["test_a_36runs"]
    print(
        f"  Clean p_i (Nominal, 264 pins): min={pn['min']:.4f}, max={pn['max']:.4f}, std={pn['std']:.4f} (CV={pn['cv_pct']:.2f}%) | "
        f"2G Worth Split: w1_epi={ws['w1_epithermal_fast']:.4f} vs w2_th={ws['w2_thermal']:.4f} (ratio={ws['ratio_w1_over_w2']:.4f}); "
        f"TestA exact-a k bias: w2-only={wt['w2_only_bias_pcm']:+.1f} pcm (RMS {wt['w2_only_rms_pcm']:.1f}) -> 2G (w1,w2)={wt['two_group_w1_w2_bias_pcm']:+.1f} pcm (RMS {wt['two_group_w1_w2_rms_pcm']:.1f})"
    )

    # M8
    m8 = out["M8_noise_floor_ci_and_evr"]
    nf = m8["pin_noise_floor_pct"]
    print("\n[M8] Noise Floor 95% CIs & Propagated Excess-Variance Reduction (EVR%)")
    print(
        f"  Pin noise = {nf['point']:.4f}% | Chi2(df=87) CI {nf['chi_square_df87_ci95']} | "
        f"Pin-boot CI {nf['pin_bootstrap_ci95']} | Pair-cluster CI {nf['pair_cluster_bootstrap_ci95']}"
    )
    print(
        f"  Inflation = {m8['pin_inflation_ratio']['point']:.4f}x | Pin-boot CI {m8['pin_inflation_ratio']['pin_bootstrap_ci95']} | "
        f"Pair-cluster CI {m8['pin_inflation_ratio']['pair_cluster_bootstrap_ci95']} | "
        f"k_inf noise = {m8['k_inf_noise_floor_pcm']['point']:.2f} pcm (Chi2 CI {m8['k_inf_noise_floor_pcm']['chi_square_df8_ci95']}, Pair CI {m8['k_inf_noise_floor_pcm']['pair_cluster_bootstrap_ci95']})"
    )
    for k, d in m8["propagated_excess_variance_reduction"].items():
        print(
            f"  EVR [{k:22s}]: CV Ridge={d['cv_hybrid_ridge_exact']['point_pct']:.1f}% {d['cv_hybrid_ridge_exact']['ci95_pct']} | "
            f"CV GBDT={d['cv_hybrid_gbdt_exact']['point_pct']:.1f}% {d['cv_hybrid_gbdt_exact']['ci95_pct']} | "
            f"TestA GBDT={d['test_a_hybrid_gbdt_exact']['point_pct']:.1f}% {d['test_a_hybrid_gbdt_exact']['ci95_pct']}"
        )
    print("=" * 100)


def main() -> int:
    parser = argparse.ArgumentParser(description="Revision Step 1: Zero-OpenMC Referee Audit.")
    parser.add_argument("--compiled", type=str, default="/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json")
    parser.add_argument("--out", type=str, default="/content/drive/MyDrive/gd_shadowing/results/revision_step1_audit.json")
    args = parser.parse_args()

    t_total = time.perf_counter()
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    print(f"Loading compiled dataset: {args.compiled}")
    with open(args.compiled, "r", encoding="utf-8") as f:
        ds = json.load(f)

    kernels_by_clean: Dict[str, np.ndarray] = {}
    clean_metas: Dict[str, dict] = {}
    k0_mc_by_clean: Dict[str, float] = {}
    w_by_clean: Dict[str, float] = {}
    for cid, cr in ds["clean_runs"].items():
        c2g = cr["two_group_constants"]
        H_full, meta = build_full_264_kernel(c2g)
        meta["H_00"] = float(c2g["Sigma_r1"]) / float(c2g["Sigma_12"])
        kernels_by_clean[cid] = H_full
        clean_metas[cid] = meta
        k0_mc_by_clean[cid] = float(cr["k_inf"])
        w_by_clean[cid] = float(meta["w_2g"])

    all_runs = [prepare_run(r, kernels_by_clean) for r in ds["runs"]]
    train_cv = [r for r in all_runs if r["split"] == "train_cv"]
    test_a = [r for r in all_runs if r["split"] == "test_extrap_A"]
    print(f"Prepared {len(all_runs)} runs (train_cv={len(train_cv)}, test_a={len(test_a)})")

    print("Fitting locked full-train_cv Stage 3B models (strictly zero leakage)...")
    t0 = time.perf_counter()
    s0_nom, lam_nom = fit_physics_parameters(train_cv)
    fitted = {
        "s0_nom": s0_nom,
        "lam_nom": lam_nom,
        "M4_Pure_GP": PureGPModel(seed=42).fit(train_cv),
        "M5a_Hybrid_Ridge": HybridRidgeModel().fit(train_cv, s0_nom, lam_nom),
        "M2a_Pure_GBDT": [PureGBDTModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M2b_Pure_MLP": [PureMLPModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M3_Pure_GNN": [PureGNNModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M5b_Hybrid_GBDT": [HybridGBDTModel(seed=s).fit(train_cv, s0_nom, lam_nom) for s in SEEDS_3],
        "M5c_Hybrid_GNN": [HybridGNNModel(seed=s).fit(train_cv, s0_nom, lam_nom) for s in SEEDS_3],
    }
    print(f"  Full-train models fit in {time.perf_counter() - t0:.1f} s (s0={s0_nom:.6f}, lam={lam_nom:.5f})")

    print("Running M1 (LORO lambda scaling, Jacobian/cluster SEs, LORO OOD rescore)...")
    t0 = time.perf_counter()
    m1_res = run_m1_audit(ds, all_runs, train_cv, fitted, clean_metas, k0_mc_by_clean, w_by_clean)
    print(f"  M1 complete in {time.perf_counter() - t0:.1f} s")

    print("Running M2 (Empirical free-decay kernels, Direct GBDT+kernel control, Matched 2-param 1-shot)...")
    t0 = time.perf_counter()
    m2_res = run_m2_audit(ds, all_runs, train_cv, test_a, fitted, k0_mc_by_clean, w_by_clean, clean_metas["A0_clean_nominal"]["H_00"])
    print(f"  M2 complete in {time.perf_counter() - t0:.1f} s")

    print("Running M3 (Layout-level paired cluster bootstrap 10,000 reps, signed bias & worst-pin errors)...")
    t0 = time.perf_counter()
    m3_res = run_m3_audit(all_runs, train_cv, test_a, fitted, k0_mc_by_clean, w_by_clean)
    print(f"  M3 complete in {time.perf_counter() - t0:.1f} s")

    print("Running M5 & M7 (Reactivity Delta rho, mode cutoff, disk vs ring, positivity/conditioning, 2G worth split)...")
    t0 = time.perf_counter()
    m57_res = run_m5_m7_audit(ds, all_runs, train_cv, test_a, fitted, kernels_by_clean, k0_mc_by_clean, w_by_clean)
    print(f"  M5 & M7 complete in {time.perf_counter() - t0:.1f} s")

    print("Running M8 (Noise floor 95% CIs & propagated excess-variance reduction)...")
    t0 = time.perf_counter()
    m8_res = run_m8_audit(ds, m3_res)
    print(f"  M8 complete in {time.perf_counter() - t0:.1f} s")

    out = {
        "schema_version": "revision_step1_audit_v1",
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "seeds": SEEDS_3,
        "M1_loro_lambda_and_uncertainty": m1_res,
        "M2_stronger_baselines_and_matched_1shot": m2_res,
        "M3_cluster_bootstrap_and_bias": m3_res,
        "M5_M7_reactivity_and_physics_consistency": m57_res,
        "M8_noise_floor_ci_and_evr": m8_res,
        "total_wall_time_s": round(time.perf_counter() - t_total, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print_report(out)
    print(f"\nSaved audit JSON: {args.out}")
    print(f"Total runtime   : {out['total_wall_time_s']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
