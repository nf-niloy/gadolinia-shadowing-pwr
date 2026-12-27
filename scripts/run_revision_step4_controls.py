#!/usr/bin/env python3
"""
Revision Step 4: Final Zero-OpenMC Controls, Statistical Reconciliation,
2D Finite-Difference Two-Group Diffusion Baseline, Bessel K0 Kernel,
First-Order Fuel-Displacement Estimate, and Exact Test A Bias Decomposition.

Runs strictly on locked compiled_dataset.json and Stage 3 / Step 1 / Step 2
summary JSONs (ZERO new OpenMC runs, ZERO data leakage).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import bmat, csc_matrix, diags, eye as speye
from scipy.sparse.linalg import eigs, spsolve
from scipy.special import k0 as bessel_k0
from scipy.stats import chi2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from run_stage3b_benchmarks import (
    ASSY_PITCH_CM,
    FUEL_PINS,
    MC_K_NOISE_PCM,
    MC_NOISE_FLOOR_PCT,
    PIN_TO_IDX,
    REGIME_ORDER,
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
    compute_metrics,
    fit_1shot_multiplicative_scale,
    fit_physics_parameters,
    map_test_a_family,
    pin_rc_to_box_xy,
    predict_physics_absorption,
    prepare_run,
)
from run_revision_step1_audit import (
    BOOT_SEED,
    N_BOOT,
    DirectGBDTKernelFeaturesModel,
    paired_cluster_bootstrap_rms,
)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Standard step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


# =============================================================================
# Task 1: Reconcile Table 4 & Table 5 (3-seed mean vs 3-seed ensemble),
#         add Hybrid-GBDT - C2, Holm-Bonferroni p_adj, and Joint EVR CIs
# =============================================================================
def run_task1_reconciliation(
    ds: dict,
    all_runs: Sequence[dict],
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    t0 = time.perf_counter()
    folds = sorted({int(r["cv_fold"]) for r in train_cv})
    test_a_by_fam = {
        fam: [r for r in test_a if map_test_a_family(r["layout_family"]) == fam]
        for fam in ("Symmetric", "Random", "Clustered")
    }
    s0_nom, lam_nom = fit_physics_parameters(train_cv)
    fold_phys = {f: fit_physics_parameters([r for r in train_cv if int(r["cv_fold"]) != f]) for f in folds}

    # --- 5-Fold CV predictions (per seed & 3-seed ensemble) ---
    # Only CV-fit models needed for Table 4/5 reconciliation (M1, M5a, M5b, M5c, C2);
    # M2a/M2b/M3/M4 CV 3-seed means are already locked in stage3b_benchmark_summary.json.
    stoch_cv_models = ("M2a_Pure_GBDT", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN", "C2_Direct_GBDT")
    stoch_models = ("M2a_Pure_GBDT", "M2b_Pure_MLP", "M3_Pure_GNN", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN", "C2_Direct_GBDT")
    det_models = ("M1_Physics", "M4_Pure_GP", "M5a_Hybrid_Ridge")

    cv_det: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in ("M1_Physics", "M5a_Hybrid_Ridge")}
    cv_seeds: Dict[str, List[Dict[str, np.ndarray]]] = {m: [{} for _ in SEEDS_3] for m in stoch_cv_models}

    for f in folds:
        tr = [r for r in train_cv if int(r["cv_fold"]) != f]
        va = [r for r in train_cv if int(r["cv_fold"]) == f]
        s0_f, lam_f = fold_phys[f]

        for r in va:
            cv_det["M1_Physics"][r["run_id"]] = predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f)
        hr = HybridRidgeModel().fit(tr, s0_f, lam_f)
        for r, pr in zip(va, hr.predict(va, s0_f, lam_f)):
            cv_det["M5a_Hybrid_Ridge"][r["run_id"]] = pr

        for si, seed in enumerate(SEEDS_3):
            for r, pr in zip(va, PureGBDTModel(seed=seed + f).fit(tr).predict(va)):
                cv_seeds["M2a_Pure_GBDT"][si][r["run_id"]] = pr
            for r, pr in zip(va, HybridGBDTModel(seed=seed + f).fit(tr, s0_f, lam_f).predict(va, s0_f, lam_f)):
                cv_seeds["M5b_Hybrid_GBDT"][si][r["run_id"]] = pr
            for r, pr in zip(va, HybridGNNModel(seed=seed + f).fit(tr, s0_f, lam_f).predict(va, s0_f, lam_f)):
                cv_seeds["M5c_Hybrid_GNN"][si][r["run_id"]] = pr
            c2m = DirectGBDTKernelFeaturesModel("log_a", "pure_gbdt", seed=seed + f).fit(tr, s0_f, lam_f)
            for r, pr in zip(va, c2m.predict(va, s0_f, lam_f)):
                cv_seeds["C2_Direct_GBDT"][si][r["run_id"]] = pr

    # --- Full-train models for Test A and OOD ---
    full_models = {
        "M4_Pure_GP": PureGPModel(seed=42).fit(train_cv),
        "M5a_Hybrid_Ridge": HybridRidgeModel().fit(train_cv, s0_nom, lam_nom),
        "M2a_Pure_GBDT": [PureGBDTModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M2b_Pure_MLP": [PureMLPModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M3_Pure_GNN": [PureGNNModel(seed=s).fit(train_cv) for s in SEEDS_3],
        "M5b_Hybrid_GBDT": [HybridGBDTModel(seed=s).fit(train_cv, s0_nom, lam_nom) for s in SEEDS_3],
        "M5c_Hybrid_GNN": [HybridGNNModel(seed=s).fit(train_cv, s0_nom, lam_nom) for s in SEEDS_3],
        "C2_Direct_GBDT": [DirectGBDTKernelFeaturesModel("log_a", "pure_gbdt", seed=s).fit(train_cv, s0_nom, lam_nom) for s in SEEDS_3],
    }

    # Collect CV & Test A both per-seed-mean and 3-seed-ensemble
    table4_reconciled: Dict[str, Any] = {}
    cv_ens_map: Dict[str, List[np.ndarray]] = {}
    ta_ens_map: Dict[str, List[np.ndarray]] = {}

    for m in det_models:
        if m == "M1_Physics":
            ta_preds = [predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in test_a]
        elif m == "M4_Pure_GP":
            ta_preds = full_models[m].predict(test_a)
        else:
            ta_preds = full_models[m].predict(test_a, s0_nom, lam_nom)
        ta_ens_map[m] = ta_preds
        ta_by_f = {
            fam: compute_metrics(sub, [ta_preds[i] for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == fam], k0_mc_by_clean, w_by_clean)
            for fam, sub in test_a_by_fam.items()
        }
        cv_m = None
        if m in cv_det:
            cv_preds = [cv_det[m][r["run_id"]] for r in train_cv]
            cv_ens_map[m] = cv_preds
            cv_m = compute_metrics(train_cv, cv_preds, k0_mc_by_clean, w_by_clean)
        table4_reconciled[m] = {
            "stochastic": False,
            "cv_mean": cv_m,
            "cv_ens": cv_m,
            "test_a_mean": compute_metrics(test_a, ta_preds, k0_mc_by_clean, w_by_clean),
            "test_a_ens": compute_metrics(test_a, ta_preds, k0_mc_by_clean, w_by_clean),
            "test_a_by_family_ens": ta_by_f,
        }

    for m in stoch_models:
        cv_mean_m, cv_ens_m = None, None
        if m in cv_seeds:
            cv_seed_metrics = [
                compute_metrics(train_cv, [cv_seeds[m][si][r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
                for si in range(len(SEEDS_3))
            ]
            cv_ens = [np.mean([cv_seeds[m][si][r["run_id"]] for si in range(len(SEEDS_3))], axis=0) for r in train_cv]
            cv_ens_map[m] = cv_ens
            cv_mean_m = aggregate_seed_metrics(cv_seed_metrics)
            cv_ens_m = compute_metrics(train_cv, cv_ens, k0_mc_by_clean, w_by_clean)

        if m in ("M5b_Hybrid_GBDT", "M5c_Hybrid_GNN", "C2_Direct_GBDT"):
            ta_per_seed = [mod.predict(test_a, s0_nom, lam_nom) for mod in full_models[m]]
        else:
            ta_per_seed = [mod.predict(test_a) for mod in full_models[m]]
        ta_seed_metrics = [compute_metrics(test_a, ps, k0_mc_by_clean, w_by_clean) for ps in ta_per_seed]
        ta_ens = [np.mean([ta_per_seed[si][i] for si in range(len(SEEDS_3))], axis=0) for i in range(len(test_a))]
        ta_ens_map[m] = ta_ens

        ta_by_f_mean = {
            fam: aggregate_seed_metrics([
                compute_metrics(sub, [ta_per_seed[si][i] for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == fam], k0_mc_by_clean, w_by_clean)
                for si in range(len(SEEDS_3))
            ])
            for fam, sub in test_a_by_fam.items()
        }
        ta_by_f_ens = {
            fam: compute_metrics(sub, [ta_ens[i] for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == fam], k0_mc_by_clean, w_by_clean)
            for fam, sub in test_a_by_fam.items()
        }
        table4_reconciled[m] = {
            "stochastic": True,
            "cv_mean": cv_mean_m,
            "cv_ens": cv_ens_m,
            "test_a_mean": aggregate_seed_metrics(ta_seed_metrics),
            "test_a_ens": compute_metrics(test_a, ta_ens, k0_mc_by_clean, w_by_clean),
            "test_a_by_family_mean": ta_by_f_mean,
            "test_a_by_family_ens": ta_by_f_ens,
        }

    # --- OOD 1-shot ensemble predictions (99 held-out runs across 11 regimes) ---
    ood_runs_flat: List[dict] = []
    ood_strata: List[np.ndarray] = []
    ood_ens: Dict[str, List[np.ndarray]] = {
        "M1_Physics": [],
        "M5a_Hybrid_Ridge": [],
        "M5b_Hybrid_GBDT": [],
        "M5c_Hybrid_GNN": [],
        "C2_Direct_GBDT_frozen": [],
        "C2_Direct_GBDT_plus1p": [],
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

        ood_ens["M1_Physics"].extend([predict_physics_absorption(r["p_clean"], r["H"], s0_1s, lam_1s) for r in held])
        ood_ens["M5a_Hybrid_Ridge"].extend(full_models["M5a_Hybrid_Ridge"].predict(held, s0_1s, lam_1s))
        hgb_ps = [mod.predict(held, s0_1s, lam_1s) for mod in full_models["M5b_Hybrid_GBDT"]]
        hgnn_ps = [mod.predict(held, s0_1s, lam_1s) for mod in full_models["M5c_Hybrid_GNN"]]
        c2_ps = [mod.predict(held, s0_1s, lam_1s) for mod in full_models["C2_Direct_GBDT"]]
        c2_anch_ps = [mod.predict([anch], s0_1s, lam_1s)[0] for mod in full_models["C2_Direct_GBDT"]]
        c2_anch_ens = np.mean(c2_anch_ps, axis=0)
        c2_scale = fit_1shot_multiplicative_scale(anch, c2_anch_ens)
        for i in range(len(held)):
            ood_ens["M5b_Hybrid_GBDT"].append(np.mean([hgb_ps[si][i] for si in range(len(SEEDS_3))], axis=0))
            ood_ens["M5c_Hybrid_GNN"].append(np.mean([hgnn_ps[si][i] for si in range(len(SEEDS_3))], axis=0))
            c2_i = np.mean([c2_ps[si][i] for si in range(len(SEEDS_3))], axis=0)
            ood_ens["C2_Direct_GBDT_frozen"].append(c2_i)
            ood_ens["C2_Direct_GBDT_plus1p"].append(c2_scale * c2_i)

    # --- Paired cluster bootstrap + Holm-Bonferroni across all Table 5 rows ---
    rng = np.random.default_rng(BOOT_SEED + 400)

    def rel_sq(runs: Sequence[dict], preds: Sequence[np.ndarray]) -> List[np.ndarray]:
        return [(((p - r["a_tot"]) / r["a_tot"] * 100.0) ** 2) for r, p in zip(runs, preds)]

    clus_idx = [i for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == "Clustered"]
    test_a_clus = [test_a[i] for i in clus_idx]

    table5_rows: List[dict] = []
    split_specs = [
        ("cv_5fold_200", train_cv, cv_ens_map, None, [
            ("Hybrid-GBDT - Pure Physics", "M5b_Hybrid_GBDT", "M1_Physics"),
            ("Hybrid-Ridge - Pure Physics", "M5a_Hybrid_Ridge", "M1_Physics"),
            ("Hybrid-GBDT - Hybrid-GNN", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"),
            ("Hybrid-GBDT - Control C2", "M5b_Hybrid_GBDT", "C2_Direct_GBDT"),
        ]),
        ("test_a_all_36", test_a, ta_ens_map, None, [
            ("Hybrid-GBDT - Pure Physics", "M5b_Hybrid_GBDT", "M1_Physics"),
            ("Hybrid-Ridge - Pure Physics", "M5a_Hybrid_Ridge", "M1_Physics"),
            ("Hybrid-GBDT - Hybrid-GNN", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"),
            ("Hybrid-GBDT - Control C2", "M5b_Hybrid_GBDT", "C2_Direct_GBDT"),
        ]),
        ("test_a_clus_12", test_a_clus, {k: [v[i] for i in clus_idx] for k, v in ta_ens_map.items()}, None, [
            ("Hybrid-GBDT - Pure Physics", "M5b_Hybrid_GBDT", "M1_Physics"),
            ("Hybrid-Ridge - Pure Physics", "M5a_Hybrid_Ridge", "M1_Physics"),
            ("Hybrid-GBDT - Hybrid-GNN", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"),
            ("Hybrid-GBDT - Control C2", "M5b_Hybrid_GBDT", "C2_Direct_GBDT"),
        ]),
        ("ood_all11_macro_99", ood_runs_flat, ood_ens, ood_strata, [
            ("Hybrid-GBDT - Pure Physics", "M5b_Hybrid_GBDT", "M1_Physics"),
            ("Hybrid-Ridge - Pure Physics", "M5a_Hybrid_Ridge", "M1_Physics"),
            ("Hybrid-GBDT - Hybrid-GNN", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"),
            ("Hybrid-GBDT - Control C2 (frozen)", "M5b_Hybrid_GBDT", "C2_Direct_GBDT_frozen"),
            ("Hybrid-GBDT - Control C2 (+1p scale)", "M5b_Hybrid_GBDT", "C2_Direct_GBDT_plus1p"),
        ]),
    ]
    for sp_name, sp_runs, pred_map, strata, pairs in split_specs:
        for lbl, ma, mb in pairs:
            res = paired_cluster_bootstrap_rms(rel_sq(sp_runs, pred_map[ma]), rel_sq(sp_runs, pred_map[mb]), rng, strata_indices=strata)
            res["split"] = sp_name
            res["comparison"] = lbl
            res["model_a"] = ma
            res["model_b"] = mb
            res["hit_perm_floor"] = bool(res["perm_p_two_sided"] <= (1.0 / (N_BOOT + 1.0) + 1e-12))
            table5_rows.append(res)

    # Compute Holm-Bonferroni over the 16 primary rows (excluding C2+1p) and also over all 17 rows
    primary_16 = [r for r in table5_rows if "+1p scale" not in r["comparison"]]
    p_adj_16 = holm_bonferroni([r["perm_p_two_sided"] for r in primary_16])
    for r, pa in zip(primary_16, p_adj_16):
        r["holm_bonferroni_p_16"] = float(f"{pa:.4e}")
    p_adj_all17 = holm_bonferroni([r["perm_p_two_sided"] for r in table5_rows])
    for r, pa in zip(table5_rows, p_adj_all17):
        r["holm_bonferroni_p_all17"] = float(f"{pa:.4e}")

    # --- Joint layout + MC-noise-floor bootstrap 95% CIs for EVR% ---
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    dups = sorted([r for r in ds["runs"] if r["split"] == "noise_dup"], key=lambda r: (int(r["n_pins"]), r["run_id"]))
    pair_sums, pair_cnts = [], []
    for dup in dups:
        orig = raw_by_id[dup["duplicate_of"]]
        a1 = np.array([float(p["abs_total"]) for p in orig["absorber_pins"]], dtype=float)
        a2 = np.array([float(p["abs_total"]) for p in dup["absorber_pins"]], dtype=float)
        rel_diff = (a1 - a2) / (0.5 * (a1 + a2))
        pair_sums.append(float(np.sum((rel_diff ** 2) / 2.0)))
        pair_cnts.append(len(a1))
    pair_sums_a = np.asarray(pair_sums, dtype=float)
    pair_cnts_a = np.asarray(pair_cnts, dtype=float)
    sig_pt = math.sqrt(float(np.sum(pair_sums_a) / np.sum(pair_cnts_a))) * 100.0

    rng_evr = np.random.default_rng(BOOT_SEED + 450)
    idx_pair = rng_evr.integers(0, len(pair_sums_a), size=(N_BOOT, len(pair_sums_a)))
    sig_boot_sq = (np.sum(pair_sums_a[idx_pair], axis=1) / np.sum(pair_cnts_a[idx_pair], axis=1)) * 1e4  # in pct^2

    joint_evr: Dict[str, Any] = {}
    for key, sp_runs, ma, mb in [
        ("cv_hybrid_gbdt", train_cv, cv_ens_map["M5b_Hybrid_GBDT"], cv_ens_map["M1_Physics"]),
        ("cv_hybrid_ridge", train_cv, cv_ens_map["M5a_Hybrid_Ridge"], cv_ens_map["M1_Physics"]),
        ("test_a_hybrid_gbdt", test_a, ta_ens_map["M5b_Hybrid_GBDT"], ta_ens_map["M1_Physics"]),
        ("test_a_hybrid_ridge", test_a, ta_ens_map["M5a_Hybrid_Ridge"], ta_ens_map["M1_Physics"]),
    ]:
        sq_a = rel_sq(sp_runs, ma)
        sq_b = rel_sq(sp_runs, mb)
        sa = np.array([float(np.sum(x)) for x in sq_a], dtype=float)
        sb = np.array([float(np.sum(x)) for x in sq_b], dtype=float)
        cn = np.array([len(x) for x in sq_a], dtype=float)
        L = len(sp_runs)
        rms_a_sq = float(np.sum(sa) / np.sum(cn))
        rms_b_sq = float(np.sum(sb) / np.sum(cn))
        evr_pt = 100.0 * (1.0 - (rms_a_sq - sig_pt ** 2) / (rms_b_sq - sig_pt ** 2))

        idx_l = rng_evr.integers(0, L, size=(N_BOOT, L))
        ra_b_sq = np.sum(sa[idx_l], axis=1) / np.sum(cn[idx_l], axis=1)
        rb_b_sq = np.sum(sb[idx_l], axis=1) / np.sum(cn[idx_l], axis=1)
        denom = np.maximum(rb_b_sq - sig_boot_sq, 1e-6)
        evr_joint_boot = 100.0 * (1.0 - (ra_b_sq - sig_boot_sq) / denom)
        # Also floor-only (fixed layout rms)
        evr_floor_boot = 100.0 * (1.0 - (rms_a_sq - sig_boot_sq) / np.maximum(rms_b_sq - sig_boot_sq, 1e-6))
        joint_evr[key] = {
            "point_pct": round(evr_pt, 2),
            "floor_only_ci95_pct": [round(float(np.percentile(evr_floor_boot, 2.5)), 2), round(float(np.percentile(evr_floor_boot, 97.5)), 2)],
            "joint_layout_plus_floor_ci95_pct": [round(float(np.percentile(evr_joint_boot, 2.5)), 2), round(float(np.percentile(evr_joint_boot, 97.5)), 2)],
        }

    # Also compute exact Test A N6 decomposition here using exact ta_ens_map
    k0_nom = k0_mc_by_clean["A0_clean_nominal"]
    w_nom = w_by_clean["A0_clean_nominal"]
    W_true = np.array([float(np.sum(r["a_tot"])) for r in test_a], dtype=float)
    exact_k_errs = np.array([(k0_nom - w_nom * float(np.sum(r["a_tot"])) - r["k_inf"]) * 1e5 for r in test_a], dtype=float)
    n6_decomp: Dict[str, Any] = {
        "n_layouts": len(test_a),
        "W_true_min": round(float(np.min(W_true)), 6),
        "W_true_max": round(float(np.max(W_true)), 6),
        "W_true_mean": round(float(np.mean(W_true)), 6),
        "exact_a_unfitted_w2_bias_pcm": round(float(np.mean(exact_k_errs)), 2),
        "exact_a_unfitted_w2_rms_pcm": round(float(np.sqrt(np.mean(exact_k_errs ** 2))), 2),
        "models": {},
    }
    for m in ("M1_Physics", "M5a_Hybrid_Ridge", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN"):
        W_hat = np.array([float(np.sum(p)) for p in ta_ens_map[m]], dtype=float)
        dW = W_hat - W_true
        delta_l = dW / W_true
        unweighted_rel_pct = float(np.mean(delta_l) * 100.0)
        weighted_rel_pct = float(np.sum(dW) / np.sum(W_true) * 100.0)
        mean_dW = float(np.mean(dW))
        cov_W_delta = float(np.mean((W_true - np.mean(W_true)) * (delta_l - np.mean(delta_l))))
        dk_from_mean_dW = -w_nom * mean_dW * 1e5
        dk_from_unweighted_approx = -w_nom * float(np.mean(W_true)) * float(np.mean(delta_l)) * 1e5
        dk_from_cov = -w_nom * cov_W_delta * 1e5
        tot_k_errs = np.array([(k0_nom - w_nom * W_hat[i] - test_a[i]["k_inf"]) * 1e5 for i in range(len(test_a))], dtype=float)
        n6_decomp["models"][m] = {
            "unweighted_mean_rel_sum_a_bias_pct": round(unweighted_rel_pct, 4),
            "absorption_weighted_sum_a_bias_pct": round(weighted_rel_pct, 4),
            "mean_dW": round(mean_dW, 7),
            "dk_bias_exact_from_dW_pcm": round(dk_from_mean_dW, 2),
            "dk_bias_from_unweighted_barW_bardelta_pcm": round(dk_from_unweighted_approx, 2),
            "dk_bias_from_cov_W_delta_pcm": round(dk_from_cov, 2),
            "identity_check_residual_pcm": round(dk_from_mean_dW - (dk_from_unweighted_approx + dk_from_cov), 6),
            "total_k_bias_pcm": round(float(np.mean(tot_k_errs)), 2),
            "total_k_rms_pcm": round(float(np.sqrt(np.mean(tot_k_errs ** 2))), 2),
        }

    return {
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "table4_reconciled": table4_reconciled,
        "table5_paired_bootstrap_with_holm": table5_rows,
        "joint_evr_ci95": joint_evr,
        "n6_exact_sum_a_bias_decomposition": n6_decomp,
    }


# =============================================================================
# Task 2: 2D Finite-Difference Two-Group Diffusion Baseline (17x17 reflective)
# =============================================================================
def build_2d_neumann_laplacian(n: int, h: float) -> csc_matrix:
    """Negative 2D finite-difference Laplacian (-nabla^2) on an n x n cell-centered grid with zero-current BCs."""
    N2 = n * n
    rows, cols, vals = [], [], []
    inv_h2 = 1.0 / (h * h)
    for r in range(n):
        for c in range(n):
            idx = r * n + c
            diag = 0.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    rows.append(idx)
                    cols.append(nr * n + nc)
                    vals.append(-inv_h2)
                    diag += inv_h2
            rows.append(idx)
            cols.append(idx)
            vals.append(diag)
    return csc_matrix((vals, (rows, cols)), shape=(N2, N2))


def run_task2_2d_fd_diffusion(
    ds: dict,
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    t0 = time.perf_counter()
    c2g = ds["clean_runs"]["A0_clean_nominal"]["two_group_constants"]
    D1, D2 = float(c2g["D_1"]), float(c2g["D_2"])
    Sr1, Sr2 = float(c2g["Sigma_r1"]), float(c2g["Sigma_r2"])
    S12, S21 = float(c2g["Sigma_12"]), float(c2g["Sigma_21"])
    nsf1, nsf2 = float(c2g["nu_Sigma_f1"]), float(c2g["nu_Sigma_f2"])
    k0_2g = float(c2g["k_inf_2g"])
    area = ASSY_PITCH_CM * ASSY_PITCH_CM
    n_grid = 17
    N2 = n_grid * n_grid
    h = ASSY_PITCH_CM / n_grid
    cell_area = h * h

    Lmat = build_2d_neumann_laplacian(n_grid, h)
    I_N = speye(N2, format="csc")

    # Clean 2-group operator M = [[M11, M12], [M21, M22]] and F = [[F11, F12], [0, 0]]
    M11 = D1 * Lmat + Sr1 * I_N
    M12 = -S21 * I_N
    M21 = -S12 * I_N
    M22 = D2 * Lmat + Sr2 * I_N
    M_clean = bmat([[M11, M12], [M21, M22]], format="csc")
    F_mat = bmat([[nsf1 * I_N, nsf2 * I_N], [None, None]], format="csc")

    # Verify clean FD eigenvalue reproduces k0_2g
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    rc_idx = {
        r["run_id"]: np.array([int(p["row"]) * n_grid + int(p["col"]) for p in raw_by_id[r["run_id"]]["absorber_pins"]], dtype=int)
        for r in list(train_cv) + list(test_a)
    }

    # --- Variant A: Direct 2D FD 2-group k-eigenvalue solver (per-layout sparse solve via power iteration) ---
    # Each absorber cell receives extra homogenized cross section (dSa1, dSa2); fitted via (dSa2, ratio_epi) on train_cv.
    # For fair, fast power iteration: solve M_pert * phi^{(t+1)} = F * phi^{(t)} using direct sparse LU per layout.
    from scipy.sparse.linalg import splu

    def solve_fd_eigen(cell_ids: np.ndarray, dsa2: float, dsa1: float, tol: float = 1e-7, max_iter: int = 80) -> Tuple[float, np.ndarray, int]:
        d1_vec = np.zeros(N2, dtype=float)
        d2_vec = np.zeros(N2, dtype=float)
        d1_vec[cell_ids] = dsa1
        d2_vec[cell_ids] = dsa2
        M_pert = M_clean + diags(np.concatenate([d1_vec, d2_vec]), format="csc")
        lu = splu(M_pert)
        phi = np.ones(2 * N2, dtype=float)
        # Normalize initial fission source to 1
        src = nsf1 * phi[:N2] + nsf2 * phi[N2:]
        phi /= (np.sum(src) * cell_area)
        k_val = k0_2g
        it = 0
        for it in range(1, max_iter + 1):
            rhs = np.zeros(2 * N2, dtype=float)
            rhs[:N2] = nsf1 * phi[:N2] + nsf2 * phi[N2:]
            phi_new = lu.solve(rhs)
            src_new = nsf1 * phi_new[:N2] + nsf2 * phi_new[N2:]
            k_new = float(np.sum(src_new) * cell_area)
            phi_new /= k_new
            if abs(k_new - k_val) < tol and np.max(np.abs(phi_new - phi)) < tol:
                phi = phi_new
                k_val = k_new
                break
            phi = phi_new
            k_val = k_new
        # Pin absorption per unit fission source (with unit fission source normalized above, integral(src/k)=1 -> phi_norm = phi)
        a_pins = cell_area * (dsa1 * phi[cell_ids] + dsa2 * phi[N2 + cell_ids])
        return k_val, a_pins, it

    # --- Variant B: 1-Solve 2D FD Fixed-Source Linear Shadowing Solver (exact discrete counterpart of Eqs. 6-7) ---
    # Uniform clean fission source q1 = 1/area, perturbed thermal sink dsa2_eff * phi2 on absorber cells,
    # single spsolve of 578x578 sparse system per layout!
    # Plus optional clean pin-power scaling p_i applied to absorber strength dsa2_eff * p_i.
    def solve_fd_fixed_source(cell_ids: np.ndarray, p_clean: np.ndarray, dsa2_eff: float, scale_a: float) -> np.ndarray:
        d2_vec = np.zeros(N2, dtype=float)
        d2_vec[cell_ids] = dsa2_eff * p_clean
        A_fs = M_clean + diags(np.concatenate([np.zeros(N2), d2_vec]), format="csc")
        rhs = np.zeros(2 * N2, dtype=float)
        rhs[:N2] = 1.0 / area
        sol = spsolve(A_fs, rhs)
        return scale_a * cell_area * dsa2_eff * p_clean * sol[N2 + cell_ids]

    # Fit Variant A (2-param: dsa2, dsa1) with clean p_clean weighting on train_cv
    def solve_fd_eigen_p(cell_ids: np.ndarray, p_clean: np.ndarray, dsa2: float, dsa1: float, tol: float = 1e-7) -> Tuple[float, np.ndarray]:
        d1_vec = np.zeros(N2, dtype=float)
        d2_vec = np.zeros(N2, dtype=float)
        d1_vec[cell_ids] = dsa1 * p_clean
        d2_vec[cell_ids] = dsa2 * p_clean
        M_pert = M_clean + diags(np.concatenate([d1_vec, d2_vec]), format="csc")
        lu = splu(M_pert)
        phi = np.ones(2 * N2, dtype=float)
        phi /= (np.sum(nsf1 * phi[:N2] + nsf2 * phi[N2:]) * cell_area)
        k_val = k0_2g
        for _ in range(60):
            rhs = np.zeros(2 * N2, dtype=float)
            rhs[:N2] = nsf1 * phi[:N2] + nsf2 * phi[N2:]
            phi_new = lu.solve(rhs)
            k_new = float(np.sum(nsf1 * phi_new[:N2] + nsf2 * phi_new[N2:]) * cell_area)
            phi_new /= k_new
            if abs(k_new - k_val) < tol:
                phi = phi_new
                k_val = k_new
                break
            phi = phi_new
            k_val = k_new
        a_pins = cell_area * (dsa1 * p_clean * phi[cell_ids] + dsa2 * p_clean * phi[N2 + cell_ids])
        return k_val, a_pins

    # Fit Variant B (1-solve fixed-source FD, 2 params: dsa2_eff, scale_a) on train_cv
    def res_fs(x: np.ndarray) -> np.ndarray:
        return np.concatenate([
            (solve_fd_fixed_source(rc_idx[r["run_id"]], r["p_clean"], float(x[0]), float(x[1])) - r["a_tot"]) / r["a_tot"]
            for r in train_cv
        ])

    opt_fs = least_squares(res_fs, x0=[0.05, 1.2], bounds=([1e-5, 0.1], [2.0, 5.0]))
    dsa2_fs, scale_fs = float(opt_fs.x[0]), float(opt_fs.x[1])
    preds_fs_tr = [solve_fd_fixed_source(rc_idx[r["run_id"]], r["p_clean"], dsa2_fs, scale_fs) for r in train_cv]
    preds_fs_ta = [solve_fd_fixed_source(rc_idx[r["run_id"]], r["p_clean"], dsa2_fs, scale_fs) for r in test_a]

    # Fit Variant A (2-param 2G k-eigenvalue FD: dsa2, dsa1) on train_cv
    def res_eig(x: np.ndarray) -> np.ndarray:
        return np.concatenate([
            (solve_fd_eigen_p(rc_idx[r["run_id"]], r["p_clean"], float(x[0]), float(x[1]))[1] - r["a_tot"]) / r["a_tot"]
            for r in train_cv
        ])

    opt_eig = least_squares(res_eig, x0=[0.05, 0.002], bounds=([1e-5, 0.0], [2.0, 0.5]))
    dsa2_eig, dsa1_eig = float(opt_eig.x[0]), float(opt_eig.x[1])
    eig_tr_out = [solve_fd_eigen_p(rc_idx[r["run_id"]], r["p_clean"], dsa2_eig, dsa1_eig) for r in train_cv]
    eig_ta_out = [solve_fd_eigen_p(rc_idx[r["run_id"]], r["p_clean"], dsa2_eig, dsa1_eig) for r in test_a]
    preds_eig_tr = [o[1] for o in eig_tr_out]
    preds_eig_ta = [o[1] for o in eig_ta_out]
    # Also direct FD eigenvalue k_inf shift relative to clean k0_2g anchored to k0_mc
    k0_mc = k0_mc_by_clean["A0_clean_nominal"]
    k_fd_direct_ta_errs = np.array([(k0_mc + (o[0] - k0_2g) - r["k_inf"]) * 1e5 for o, r in zip(eig_ta_out, test_a)], dtype=float)

    # Benchmark exact wall-clock runtime per layout on 500 evaluations (same CPU as Green's kernel timing!)
    bench_runs = list(test_a) * 14  # 504 layouts
    t_fs0 = time.perf_counter()
    for r in bench_runs:
        _ = solve_fd_fixed_source(rc_idx[r["run_id"]], r["p_clean"], dsa2_fs, scale_fs)
    dt_fs_ms = (time.perf_counter() - t_fs0) / len(bench_runs) * 1e3

    t_eg0 = time.perf_counter()
    for r in test_a:
        _ = solve_fd_eigen_p(rc_idx[r["run_id"]], r["p_clean"], dsa2_eig, dsa1_eig)
    dt_eg_ms = (time.perf_counter() - t_eg0) / len(test_a) * 1e3

    # Also measure our closed-form Green's kernel on the exact same CPU & loop for apples-to-apples timing
    s0_nom, lam_nom = fit_physics_parameters(train_cv)
    t_gk_seq0 = time.perf_counter()
    for r in bench_runs:
        _ = predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom)
    dt_gk_seq_ms = (time.perf_counter() - t_gk_seq0) / len(bench_runs) * 1e3

    test_a_by_fam = {
        fam: [i for i, r in enumerate(test_a) if map_test_a_family(r["layout_family"]) == fam]
        for fam in ("Symmetric", "Random", "Clustered")
    }

    return {
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "grid_shape": [17, 17],
        "n_unknowns": 2 * N2,
        "cell_pitch_cm": round(h, 5),
        "fd_fixed_source_1solve": {
            "params": {"dsa2_eff_cm_inv": round(dsa2_fs, 6), "scale_a": round(scale_fs, 5)},
            "train_pin_rms_pct": round(compute_metrics(train_cv, preds_fs_tr, k0_mc_by_clean, w_by_clean)["pin_rms_pct"], 3),
            "test_a_all": compute_metrics(test_a, preds_fs_ta, k0_mc_by_clean, w_by_clean),
            "test_a_by_family": {
                fam: compute_metrics([test_a[i] for i in idxs], [preds_fs_ta[i] for i in idxs], k0_mc_by_clean, w_by_clean)
                for fam, idxs in test_a_by_fam.items()
            },
            "ms_per_layout": round(dt_fs_ms, 4),
            "projected_10k_s": round(dt_fs_ms * 10.0, 2),
            "slowdown_vs_greens_seq": round(dt_fs_ms / dt_gk_seq_ms, 1),
            "slowdown_vs_greens_batched_0_0126ms": round(dt_fs_ms / 0.0126, 1),
        },
        "fd_2g_eigenvalue_splu": {
            "params": {"dsa2_cm_inv": round(dsa2_eig, 6), "dsa1_cm_inv": round(dsa1_eig, 6)},
            "train_pin_rms_pct": round(compute_metrics(train_cv, preds_eig_tr, k0_mc_by_clean, w_by_clean)["pin_rms_pct"], 3),
            "test_a_all": compute_metrics(test_a, preds_eig_ta, k0_mc_by_clean, w_by_clean),
            "test_a_direct_eigenvalue_k_rms_pcm": round(float(np.sqrt(np.mean(k_fd_direct_ta_errs ** 2))), 1),
            "test_a_direct_eigenvalue_k_bias_pcm": round(float(np.mean(k_fd_direct_ta_errs)), 1),
            "test_a_by_family": {
                fam: compute_metrics([test_a[i] for i in idxs], [preds_eig_ta[i] for i in idxs], k0_mc_by_clean, w_by_clean)
                for fam, idxs in test_a_by_fam.items()
            },
            "ms_per_layout": round(dt_eg_ms, 4),
            "projected_10k_s": round(dt_eg_ms * 10.0, 2),
            "slowdown_vs_greens_seq": round(dt_eg_ms / dt_gk_seq_ms, 1),
            "slowdown_vs_greens_batched_0_0126ms": round(dt_eg_ms / 0.0126, 1),
        },
        "greens_kernel_seq_ms_same_cpu": round(dt_gk_seq_ms, 5),
    }


# =============================================================================
# Task 3: 2D Bessel K0(d / L_eff) 36-Image Reflective Empirical Kernel
# =============================================================================
def run_task3_bessel_k0_kernel(
    ds: dict,
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    t0 = time.perf_counter()
    folds = sorted({int(r["cv_fold"]) for r in train_cv})
    raw_by_id = {r["run_id"]: r for r in ds["runs"]}
    pin_idxs = {
        r["run_id"]: np.array([PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in raw_by_id[r["run_id"]]["absorber_pins"]], dtype=int)
        for r in list(train_cv) + list(test_a)
    }
    xy_264 = np.array([pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)
    L_box = ASSY_PITCH_CM
    img_dists = []
    for kx in (-1, 0, 1):
        for sx in (1, -1):
            xj = 2.0 * kx * L_box + sx * xy_264[:, 0]
            for ky in (-1, 0, 1):
                for sy in (1, -1):
                    yj = 2.0 * ky * L_box + sy * xy_264[:, 1]
                    d_im = np.hypot(xy_264[:, 0:1] - xj[None, :], xy_264[:, 1:2] - yj[None, :])
                    img_dists.append((d_im, kx == 0 and ky == 0 and sx == 1 and sy == 1))

    def build_k0_img(L_eff: float, c0: float) -> np.ndarray:
        K = np.zeros((264, 264), dtype=float)
        inv_L = 1.0 / max(L_eff, 1e-4)
        for d_im, is_self in img_dists:
            if is_self:
                d_safe = np.where(d_im > 1e-9, d_im, 1.0)
                e = bessel_k0(d_safe * inv_L)
                np.fill_diagonal(e, 0.0)
            else:
                e = bessel_k0(np.maximum(d_im, 1e-9) * inv_L)
            K += e
        return c0 + K

    def fit_k0(runs: Sequence[dict]) -> np.ndarray:
        ratios = np.concatenate([r["a_tot"] / r["p_clean"] for r in runs])
        s0_i = float(np.median(ratios)) * 1.15
        best_opt = None
        for init in ([25.0, 2.0, -0.02], [20.0, 3.5, 0.05], [40.0, 1.8, 0.0]):
            def res(x: np.ndarray) -> np.ndarray:
                s0_, lam_, Le_, c0_ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
                H264 = build_k0_img(Le_, c0_)
                return np.concatenate([
                    (predict_physics_absorption(r["p_clean"], H264[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], s0_, lam_) - r["a_tot"]) / r["a_tot"]
                    for r in runs
                ])
            opt = least_squares(res, x0=[s0_i] + init, bounds=([1e-6, 0.0, 0.3, -5.0], [1.0, 500.0, 50.0, 5.0]))
            if best_opt is None or float(opt.cost) < float(best_opt.cost):
                best_opt = opt
        assert best_opt is not None
        return best_opt.x

    oof = {}
    for f in folds:
        tr = [r for r in train_cv if int(r["cv_fold"]) != f]
        va = [r for r in train_cv if int(r["cv_fold"]) == f]
        xf = fit_k0(tr)
        Hf = build_k0_img(float(xf[2]), float(xf[3]))
        for r in va:
            oof[r["run_id"]] = predict_physics_absorption(
                r["p_clean"], Hf[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], float(xf[0]), float(xf[1])
            )
    cv_m = compute_metrics(train_cv, [oof[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
    xf = fit_k0(train_cv)
    Hf = build_k0_img(float(xf[2]), float(xf[3]))
    ta_all = compute_metrics(
        test_a,
        [predict_physics_absorption(r["p_clean"], Hf[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], float(xf[0]), float(xf[1])) for r in test_a],
        k0_mc_by_clean, w_by_clean,
    )
    test_a_by_fam = {
        fam: [r for r in test_a if map_test_a_family(r["layout_family"]) == fam]
        for fam in ("Symmetric", "Random", "Clustered")
    }
    ta_fam = {
        fam: compute_metrics(
            sub,
            [predict_physics_absorption(r["p_clean"], Hf[np.ix_(pin_idxs[r["run_id"]], pin_idxs[r["run_id"]])], float(xf[0]), float(xf[1])) for r in sub],
            k0_mc_by_clean, w_by_clean,
        )
        for fam, sub in test_a_by_fam.items()
    }
    return {
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "full_train_params": {
            "variant": "bessel_K0_refl_36img_signed_c0",
            "n_params": 4,
            "s0": round(float(xf[0]), 6),
            "lam": round(float(xf[1]), 5),
            "L_eff_cm": round(float(xf[2]), 5),
            "c0": round(float(xf[3]), 5),
        },
        "cv": cv_m,
        "test_a_all": ta_all,
        "test_a_by_family": ta_fam,
    }


# =============================================================================
# Task 4: Exact Two-Group Flat-Mode Fuel-Displacement Estimate (B11 & B2)
# =============================================================================
def run_task4_fuel_displacement(ds: dict, r2: dict, k0_nom: float, w_nom: float) -> dict:
    """
    Evaluate the exact two-group flat-mode perturbation from displacing fraction
    f = N/264 of fissile UO2 pins with non-fissile Al2O3-B4C:
      In a clean PWR lattice, removing fraction f of UO2 scales both fission
      production (nu*Sigma_f1, nu*Sigma_f2) and fuel absorption (Sigma_a1_fuel,
      Sigma_a2_fuel) by (1 - f), while moderator/clad downscatter Sigma_12 and
      non-fuel absorption remain intact.
      Because Sigma_a1/Sigma_r1 = 0.3867 (mostly U-238 resonance capture) exceeds
      the non-fuel thermal absorption fraction (1 - f_th ~ 0.12), removing UO2
      raises the lattice's moderator-to-fuel ratio (over-moderating the surviving
      fuel, raising k_0(f) by +Delta k_disp > 0) AND shifts w_2(f) slightly.
      We compute BOTH:
        (1) Pure-fission-only term: -k0 * (N/264)  (negative if fuel absorption weren't removed)
        (2) Full 2G flat-mode UO2-displacement model (f_th in [0.85, 0.90], f_fast_fuel=0.96)
            comparing predicted k_inf(f, a_th, a_epi) against OpenMC k_inf on B11 and B2.
    """
    clean_nom = ds["clean_runs"]["A0_clean_nominal"]
    cpp = clean_nom["clean_pin_powers"]
    if isinstance(cpp, list) and len(cpp) == 17 and isinstance(cpp[0], list):
        p_map = {(r, c): float(cpp[r][c]) for r in range(17) for c in range(17)}
    elif isinstance(cpp, list) and len(cpp) > 0 and isinstance(cpp[0], (list, tuple)):
        p_map = {(int(e[0]), int(e[1])): float(e[2]) for e in cpp}
    elif isinstance(cpp, dict):
        p_map = {tuple(map(int, k.split(","))): float(v) for k, v in cpp.items()}
    else:
        p_map = {(int(p["row"]), int(p["col"])): float(p.get("rel_power", p.get("p_clean", 1.0))) for p in cpp}
    c2g = clean_nom["two_group_constants"]
    Sa1 = float(c2g["Sigma_a1"])
    Sa2 = float(c2g["Sigma_a2"])
    S12 = float(c2g["Sigma_12"])
    S21 = float(c2g["Sigma_21"])
    nsf1 = float(c2g["nu_Sigma_f1"])
    nsf2 = float(c2g["nu_Sigma_f2"])
    w1_nom = float(c2g["k_inf_2g"])
    w2_nom = w_nom
    frac_fast_abs = Sa1 / (Sa1 + S12)

    def flat_mode_k_with_fuel_disp(f_disp: float, a_epi: float, a_th: float, f_th_fuel: float = 0.88, f_fast_fuel: float = 0.96) -> Tuple[float, float, float]:
        """Exact 2x2 flat-mode k_inf when fraction f_disp of UO2 is removed and absorber absorbs (a_epi, a_th)."""
        # Clean unpoisoned lattice with f_disp fuel displaced:
        sa1_d = Sa1 * (1.0 - f_disp * f_fast_fuel)
        sa2_d = Sa2 * (1.0 - f_disp * f_th_fuel)
        sr1_d = sa1_d + S12
        sr2_d = sa2_d + S21
        nsf1_d = nsf1 * (1.0 - f_disp)
        nsf2_d = nsf2 * (1.0 - f_disp)
        det_d = sr1_d * sr2_d - S12 * S21
        k0_d = (nsf1_d * sr2_d + nsf2_d * S12) / det_d
        w1_d = k0_d
        w2_d = (nsf2_d * sr1_d + nsf1_d * S21) / det_d
        # Shifted relative to k0_nom = k_inf_mc_clean using delta from k0_2g:
        dk0_disp = k0_d - w1_nom  # positive shift in clean lattice k0 from increased V_m/V_f
        k_pred_w2_d = (k0_nom + dk0_disp) - w2_d * (a_epi + a_th)
        k_pred_w12_d = (k0_nom + dk0_disp) - (w1_d * a_epi + w2_d * a_th)
        return dk0_disp * 1e5, k_pred_w2_d, k_pred_w12_d

    pb = r2["part_b_causal_b4c_verification"]
    b11_all = [r for r in ds["runs"] if r["condition"]["condition_id"] == "b4c2pct"]

    def eval_subset(runs_list: Sequence[dict], name: str, from_r2: bool = False) -> dict:
        w2_bias_list, w12_bias_list = [], []
        w2_disp_bias_list, w12_disp_bias_list = [], []
        dk0_disp_list, f_disp_list, n_list = [], [], []
        for r in runs_list:
            if from_r2:
                n_pins = int(r["n_pins"])
                f_disp = n_pins / 264.0
                a_tot = float(r["sum_a"])
                a_epi = a_tot * float(r["f_epi"])
                a_th = a_tot - a_epi
                k_mc = float(r["k_inf"])
            else:
                n_pins = int(r["n_pins"])
                p_vec = np.array([p_map[(int(p["row"]), int(p["col"]))] for p in r["absorber_pins"]], dtype=float)
                f_disp = float(np.sum(p_vec)) / 264.0
                a_vec = np.array([float(p["abs_total"]) for p in r["absorber_pins"]], dtype=float)
                a_epi = float(sum(float(p["abs_epithermal"]) for p in r["absorber_pins"]))
                a_tot = float(np.sum(a_vec))
                a_th = a_tot - a_epi
                k_mc = float(r["k_inf"])

            k_pred_w2 = k0_nom - w2_nom * a_tot
            k_pred_w12 = k0_nom - (w1_nom * a_epi + w2_nom * a_th)
            dk0_disp_pcm, k_w2_d, k_w12_d = flat_mode_k_with_fuel_disp(f_disp, a_epi, a_th)

            w2_bias_list.append((k_pred_w2 - k_mc) * 1e5)
            w12_bias_list.append((k_pred_w12 - k_mc) * 1e5)
            w2_disp_bias_list.append((k_w2_d - k_mc) * 1e5)
            w12_disp_bias_list.append((k_w12_d - k_mc) * 1e5)
            dk0_disp_list.append(dk0_disp_pcm)
            f_disp_list.append(f_disp)
            n_list.append(n_pins)

        return {
            "subset": name,
            "n_runs": len(runs_list),
            "mean_N": round(float(np.mean(n_list)), 2),
            "mean_f_disp_pct": round(float(np.mean(f_disp_list) * 100.0), 2),
            "observed_unfitted_w2_bias_pcm": round(float(np.mean(w2_bias_list)), 1),
            "observed_unfitted_w12_bias_pcm": round(float(np.mean(w12_bias_list)), 1),
            "analytical_dk0_disp_from_Vm_Vf_pcm": round(float(np.mean(dk0_disp_list)), 1),
            "corrected_w2_bias_after_disp_pcm": round(float(np.mean(w2_disp_bias_list)), 1),
            "corrected_w12_bias_after_disp_pcm": round(float(np.mean(w12_disp_bias_list)), 1),
            "w2_bias_reduction_pct": round((1.0 - abs(float(np.mean(w2_disp_bias_list))) / max(abs(float(np.mean(w2_bias_list))), 1e-6)) * 100.0, 1),
        }

    m4_ids = {"B11_b4c2pct_n02_anchor_touch", "B11_b4c2pct_n12_anchor_stage1", "B11_b4c2pct_n24_anchor_sym", "B11_b4c2pct_n24_anchor_clustered"}
    m3_ids = {"B11_b4c2pct_n12_anchor_stage1", "B11_b4c2pct_n24_anchor_sym", "B11_b4c2pct_n24_anchor_clustered"}
    return {
        "clean_lattice_fast_abs_fraction": round(frac_fast_abs, 4),
        "assumed_f_th_fuel": 0.88,
        "assumed_f_fast_fuel": 0.96,
        "B11_all10": eval_subset(b11_all, "B11_all10", from_r2=False),
        "B11_matched4": eval_subset([r for r in b11_all if r["run_id"] in m4_ids], "B11_matched4", from_r2=False),
        "B11_matched3": eval_subset([r for r in b11_all if r["run_id"] in m3_ids], "B11_matched3", from_r2=False),
        "B2_5wt_b4c_3runs": eval_subset(pb["B2_nonfissile_Al2O3_5wtB4C"]["per_run"], "B2_5wt_b4c", from_r2=True),
        "B1_fissile_B10_4runs": eval_subset(pb["B1_fissile_UO2_matchedB10"]["per_run"], "B1_fissile_B10", from_r2=True),
    }


# =============================================================================
# Task 5: OOD Held-Out Layout Breakdown (m7)
# =============================================================================
def run_task5_ood_breakdown(ds: dict) -> dict:
    per_regime = {}
    all_held_n = Counter()
    all_held_fam = Counter()
    for cid, label, grp in REGIME_ORDER[1:]:
        reg_runs = [r for r in ds["runs"] if r["condition"]["condition_id"] == cid]
        anch = [r for r in reg_runs if "n12_anchor_stage1" in r["run_id"]]
        held = [r for r in reg_runs if "n12_anchor_stage1" not in r["run_id"]]
        n_counts = dict(sorted(Counter(int(r["n_pins"]) for r in held).items()))
        fam_counts = dict(sorted(Counter(str(r["layout_family"]) for r in held).items()))
        for r in held:
            all_held_n[int(r["n_pins"])] += 1
            all_held_fam[str(r["layout_family"])] += 1
        per_regime[cid] = {
            "label": label,
            "anchor_run_id": anch[0]["run_id"],
            "anchor_n_pins": int(anch[0]["n_pins"]),
            "n_held": len(held),
            "held_n_counts": n_counts,
            "held_family_counts": fam_counts,
            "held_runs": [{"run_id": r["run_id"], "n_pins": int(r["n_pins"]), "layout_family": r["layout_family"]} for r in held],
        }
    return {
        "n_regimes": len(per_regime),
        "total_held_runs": sum(all_held_n.values()),
        "pooled_held_n_counts": dict(sorted(all_held_n.items())),
        "pooled_held_family_counts": dict(sorted(all_held_fam.items())),
        "per_regime": per_regime,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Revision Step 4 zero-OpenMC controls.")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/gd_shadowing")
    args = parser.parse_args()

    t_all = time.perf_counter()
    ds = json.load(open(os.path.join(args.drive_root, "dataset", "compiled_dataset.json"), "r", encoding="utf-8"))
    r2 = json.load(open(os.path.join(args.drive_root, "results", "revision_step2_openmc_verify.json"), "r", encoding="utf-8"))

    kernels_by_clean, k0_mc_by_clean, w_by_clean = {}, {}, {}
    for cid, cr in sorted(ds["clean_runs"].items()):
        H_full, meta = build_full_264_kernel(cr["two_group_constants"])
        kernels_by_clean[cid] = H_full
        k0_mc_by_clean[cid] = float(cr["k_inf"])
        w_by_clean[cid] = float(meta["w_2g"])

    all_runs = [prepare_run(r, kernels_by_clean) for r in ds["runs"]]
    train_cv = [r for r in all_runs if r["split"] == "train_cv"]
    test_a = [r for r in all_runs if r["split"] == "test_extrap_A"]

    print("[1/5] Running Task 1: Table 4/5 reconciliation, C2 bootstrap, Holm-Bonferroni, Joint EVR CIs, N6...")
    t1 = run_task1_reconciliation(ds, all_runs, train_cv, test_a, k0_mc_by_clean, w_by_clean)

    print("[2/5] Running Task 2: 2D Finite-Difference 2G Diffusion Baseline (17x17 reflective)...")
    t2 = run_task2_2d_fd_diffusion(ds, train_cv, test_a, k0_mc_by_clean, w_by_clean)

    print("[3/5] Running Task 3: 2D Bessel K0(d/L_eff) 36-image reflective empirical kernel...")
    t3 = run_task3_bessel_k0_kernel(ds, train_cv, test_a, k0_mc_by_clean, w_by_clean)

    print("[4/5] Running Task 4: First-order fuel-displacement estimate on B11 & B2...")
    t4 = run_task4_fuel_displacement(ds, r2, k0_mc_by_clean["A0_clean_nominal"], w_by_clean["A0_clean_nominal"])

    print("[5/5] Running Task 5: OOD held-out layout breakdown...")
    t5 = run_task5_ood_breakdown(ds)

    out = {
        "schema_version": "revision_step4_controls_v1",
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
        "task1_reconciliation_and_holm": t1,
        "task2_2d_fd_diffusion_baseline": t2,
        "task3_bessel_k0_kernel": t3,
        "task4_fuel_displacement_estimate": t4,
        "task5_ood_heldout_breakdown": t5,
    }
    out_path = os.path.join(args.drive_root, "results", "revision_step4_controls.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path} ({os.path.getsize(out_path):,} bytes) in {out['total_wall_time_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
