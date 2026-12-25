#!/usr/bin/env python3
"""
Stage 3C: Hybrid Residual Feature Ablation & Fast 10,000-Layout Screening Benchmark.

Zero new OpenMC runs. Imports the locked Stage 3B physics kernel, dataset
preparation, and Pure ML/GNN/GP baselines directly from run_stage3b_benchmarks.py
to guarantee 100% protocol parity (zero leakage; all scalers, physics params, and
ML weights fit strictly on Block A train_cv, N <= 12, 200 runs / 1,380 pins).

Tasks:
  1. Hybrid Residual Feature Ablation (Hybrid-Ridge & Hybrid-GBDT):
     - A0: Pure Physics baseline (no residual model)
     - A1: Guide-Tube adjacency features only (5 features)
     - A2: Local cluster / shadowing features only (8 features)
     - A3: Full local Hybrid set (16 features, identical to Stage 3B M5a/M5b)
     - A4: Permutation feature importance (5-fold OOF CV & Test A) for Hybrid-GBDT
     Evaluated on 5-fold CV, Test A (All & Clustered), and All-11 OOD 1-shot
     (single 12-pin anchor recalibration; residual ML weights 100% frozen).

  2. Ranking Fidelity on Test A & Fast 10,000-Layout N=16 Screening Demo:
     - Pooled (36 layouts) and Fixed-N (N=16, 20, 24) Spearman rho, Kendall tau,
       Top-5 accuracy, and Top-1 regret for total absorber worth (sum a_i) and
       assembly k_inf: Pure Physics vs Hybrid-Ridge vs Hybrid-GBDT vs Pure GBDT,
       Pure GNN, and Pure GP.
     - 10,000 unique valid N=16 Gd-pin layouts (exhaustive 2,628 octant-symmetric
       D4 layouts + 7,372 unconstrained random/clustered/dispersed candidates).
     - Exact wall-clock throughput benchmark vs Stage 2 OpenMC (156 s/run).
     - Characterization of min-shadowing (top) vs max-shadowing (worst) layouts.

  3. Deliverables:
     - results/stage3c_ablation_screening.json
     - figures/stage3c/fig1_ablation_and_screening.{svg,png}
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import torch

# Import locked Stage 3B physics kernel, preprocessing, and Pure ML baselines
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
    SEEDS_3,
    PureGBDTModel,
    PureGNNModel,
    PureGPModel,
    build_full_264_kernel,
    build_hybrid_local_features,
    compute_metrics,
    fit_physics_parameters,
    map_test_a_family,
    pin_rc_to_box_xy,
    predict_physics_absorption,
    prepare_run,
    reflective_pairwise_distances_cm,
)

OPENMC_WALL_TIME_S = 156.0  # Measured Stage 2 mean wall time on 8-core High-RAM CPU

# Exact 16-feature schema from Stage 3B build_hybrid_local_features
HYBRID_FEATURE_NAMES = [
    "adj_ortho_gt",           # 0  [GT]
    "adj_diag_only_gt",       # 1  [GT]
    "n_ortho_gt",             # 2  [GT]
    "n_moore_gt",             # 3  [GT]
    "min_gt_dist",            # 4  [GT]
    "n_touch_abs",            # 5  [Cluster/Shadow]
    "n_moore_abs",            # 6  [Cluster/Shadow]
    "n_r2_abs",               # 7  [Cluster/Shadow]
    "shadow_ratio",           # 8  [Cluster/Shadow]  a_phys / (s0 * p_clean)
    "shadow_dep",             # 9  [Cluster/Shadow]  1 - shadow_ratio
    "local_shad",             # 10 [Cluster/Shadow]  sum_{d<=2.5} lam * H_ij * a_phys_j
    "local_shad_frac",        # 11 [Cluster/Shadow]  local_shad / (total_shad + 0.05)
    "dist_edge_norm",         # 12 [Assembly boundary]
    "ortho_gt_x_shad_dep",    # 13 [Interaction: GT x Shadow]
    "diag_gt_x_shad_dep",     # 14 [Interaction: GT x Shadow]
    "touch_abs_x_shad_dep",   # 15 [Cluster/Shadow interaction]
]

HYBRID_FEATURE_GROUPS = {
    "GT adjacency": [0, 1, 2, 3, 4],
    "Cluster / shadowing": [5, 6, 7, 8, 9, 10, 11, 15],
    "GT x shadowing interactions": [13, 14],
    "Boundary distance": [12],
}

ABLATION_SUBSETS = {
    "A1_GT_only": {
        "label": "A1: GT adjacency only",
        "indices": [0, 1, 2, 3, 4],
        "description": "Orthogonal/diagonal GT flags, GT neighbor counts, and min GT distance (5 features).",
    },
    "A2_Cluster_only": {
        "label": "A2: Cluster / shadowing only",
        "indices": [5, 6, 7, 8, 9, 10, 11, 15],
        "description": "Touching/Moore/r<=2.5 absorber counts, dimensionless a_phys/(s0*p), local shadowing fraction, and touch*shadow_dep (8 features).",
    },
    "A3_Full_Hybrid": {
        "label": "A3: Full local Hybrid (GT + Cluster)",
        "indices": list(range(16)),
        "description": "Complete 16-feature local dimensionless Hybrid set from Stage 3B (GT + Cluster/Shadowing + GT*Shadowing + Edge).",
    },
}


# =============================================================================
# Subset-Configurable Hybrid Residual Models (Exact Stage 3B Hyperparameters)
# =============================================================================
class HybridRidgeSubsetModel:
    def __init__(self, feat_indices: Sequence[int]):
        self.feat_indices = list(feat_indices)
        self.scaler = StandardScaler()
        self.ridge: Optional[RidgeCV] = None

    def fit(self, train_runs: Sequence[dict], s0: float, lam: float) -> "HybridRidgeSubsetModel":
        X_list, r_list, w_list = [], [], []
        for r in train_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            X_list.append(x_tab[:, self.feat_indices])
            r_list.append((r["a_tot"] - a_phys) / a_phys)
            w_list.append((a_phys / r["a_tot"]) ** 2)
        X = np.vstack(X_list)
        y = np.concatenate(r_list)
        w = np.concatenate(w_list)

        X_s = self.scaler.fit_transform(X)
        self.ridge = RidgeCV(alphas=np.logspace(0.0, 3.5, 16))
        self.ridge.fit(X_s, y, sample_weight=w)
        return self

    def predict(self, eval_runs: Sequence[dict], s0: float, lam: float) -> List[np.ndarray]:
        assert self.ridge is not None
        out = []
        for r in eval_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            r_hat = np.clip(self.ridge.predict(self.scaler.transform(x_tab[:, self.feat_indices])), -0.35, 0.35)
            out.append(a_phys * (1.0 + r_hat))
        return out


class HybridGBDTSubsetModel:
    def __init__(self, feat_indices: Sequence[int], seed: int = 42):
        self.feat_indices = list(feat_indices)
        self.seed = seed
        self.model: Optional[GradientBoostingRegressor] = None

    def fit(self, train_runs: Sequence[dict], s0: float, lam: float) -> "HybridGBDTSubsetModel":
        X_list, r_list, w_list = [], [], []
        for r in train_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            X_list.append(x_tab[:, self.feat_indices])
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

    def predict(self, eval_runs: Sequence[dict], s0: float, lam: float) -> List[np.ndarray]:
        assert self.model is not None
        out = []
        for r in eval_runs:
            a_phys = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            x_tab, _, _ = build_hybrid_local_features(r, a_phys, s0, lam)
            r_hat = np.clip(self.model.predict(x_tab[:, self.feat_indices]), -0.35, 0.35)
            out.append(a_phys * (1.0 + r_hat))
        return out


# =============================================================================
# TASK 1: Hybrid Residual Feature Ablation (A0-A3) & Permutation Importance (A4)
# =============================================================================
def run_task1_ablation(
    all_runs: Sequence[dict],
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> Tuple[dict, dict]:
    t0 = time.perf_counter()
    folds = sorted({int(r["cv_fold"]) for r in train_cv})
    assert folds == [0, 1, 2, 3, 4]
    test_a_clus = [r for r in test_a if map_test_a_family(r["layout_family"]) == "Clustered"]

    fold_splits = []
    for f in folds:
        tr = [r for r in train_cv if int(r["cv_fold"]) != f]
        va = [r for r in train_cv if int(r["cv_fold"]) == f]
        s0_f, lam_f = fit_physics_parameters(tr)
        fold_splits.append((f, tr, va, s0_f, lam_f))

    s0_nom, lam_nom = fit_physics_parameters(train_cv)

    ood_regimes = []
    for cid, lbl, grp in REGIME_ORDER[1:]:
        reg_runs = [r for r in all_runs if r["condition_id"] == cid]
        anch = [r for r in reg_runs if "n12_anchor_stage1" in r["run_id"]][0]
        held = [r for r in reg_runs if "n12_anchor_stage1" not in r["run_id"]]
        s0_1s, lam_1s = fit_physics_parameters([anch])
        ood_regimes.append({
            "cid": cid, "label": lbl, "group": grp,
            "split": anch["split"], "held": held,
            "s0_1s": s0_1s, "lam_1s": lam_1s,
        })

    def eval_ood_model(pred_fn: Callable[[Sequence[dict], float, float], List[np.ndarray]]) -> dict:
        per_reg_pin, per_reg_k = {}, {}
        for reg in ood_regimes:
            m = compute_metrics(reg["held"], pred_fn(reg["held"], reg["s0_1s"], reg["lam_1s"]), k0_mc_by_clean, w_by_clean)
            per_reg_pin[reg["cid"]] = m["pin_rms_pct"]
            per_reg_k[reg["cid"]] = m["k_rms_pcm"]
        tb_cids = [r["cid"] for r in ood_regimes if r["split"] == "test_ood_B"]
        tc_cids = [r["cid"] for r in ood_regimes if r["split"] == "test_ood_C"]
        all_cids = [r["cid"] for r in ood_regimes]
        return {
            "all_11_ood_pin_rms_pct": float(np.mean([per_reg_pin[c] for c in all_cids])),
            "test_B_9_pin_rms_pct": float(np.mean([per_reg_pin[c] for c in tb_cids])),
            "test_C_2_pin_rms_pct": float(np.mean([per_reg_pin[c] for c in tc_cids])),
            "all_11_ood_k_rms_pcm": float(np.mean([per_reg_k[c] for c in all_cids])),
            "per_regime_pin_rms_pct": {c: round(v, 3) for c, v in per_reg_pin.items()},
        }

    # --- A0: Pure Physics Baseline ---
    oof_a0: Dict[str, np.ndarray] = {}
    for _, _, va, s0_f, lam_f in fold_splits:
        for r in va:
            oof_a0[r["run_id"]] = predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f)
    a0_cv = compute_metrics(train_cv, [oof_a0[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
    a0_ta_all = compute_metrics(
        test_a, [predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in test_a],
        k0_mc_by_clean, w_by_clean,
    )
    a0_ta_clus = compute_metrics(
        test_a_clus, [predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in test_a_clus],
        k0_mc_by_clean, w_by_clean,
    )
    a0_ood = eval_ood_model(
        lambda rs, s0_, lam_: [predict_physics_absorption(r["p_clean"], r["H"], s0_, lam_) for r in rs]
    )

    ablation_table: Dict[str, Any] = {
        "A0_Pure_Physics": {
            "label": "A0: Pure Physics (no residual)",
            "n_features": 0,
            "features": [],
            "Ridge": {
                "cv_pin_rms_pct": a0_cv["pin_rms_pct"],
                "cv_k_rms_pcm": a0_cv["k_rms_pcm"],
                "test_a_all_pin_rms_pct": a0_ta_all["pin_rms_pct"],
                "test_a_clus_pin_rms_pct": a0_ta_clus["pin_rms_pct"],
                "test_a_k_rms_pcm": a0_ta_all["k_rms_pcm"],
                "ood_1shot": a0_ood,
            },
            "GBDT": {
                "cv_pin_rms_pct": a0_cv["pin_rms_pct"],
                "cv_pin_rms_std": 0.0,
                "cv_k_rms_pcm": a0_cv["k_rms_pcm"],
                "test_a_all_pin_rms_pct": a0_ta_all["pin_rms_pct"],
                "test_a_all_pin_rms_std": 0.0,
                "test_a_clus_pin_rms_pct": a0_ta_clus["pin_rms_pct"],
                "test_a_clus_pin_rms_std": 0.0,
                "test_a_k_rms_pcm": a0_ta_all["k_rms_pcm"],
                "ood_1shot": a0_ood,
            },
        }
    }

    full_ridge_a3: Optional[HybridRidgeSubsetModel] = None
    full_gbdt_a3_seeds: List[HybridGBDTSubsetModel] = []
    fold_gbdt_a3_models: List[Tuple[int, Sequence[dict], float, float, List[HybridGBDTSubsetModel]]] = []

    for sub_key in ("A1_GT_only", "A2_Cluster_only", "A3_Full_Hybrid"):
        cfg = ABLATION_SUBSETS[sub_key]
        fidxs = cfg["indices"]

        # Hybrid-Ridge
        oof_r: Dict[str, np.ndarray] = {}
        for _, tr, va, s0_f, lam_f in fold_splits:
            hr = HybridRidgeSubsetModel(fidxs).fit(tr, s0_f, lam_f)
            for r, p in zip(va, hr.predict(va, s0_f, lam_f)):
                oof_r[r["run_id"]] = p
        cv_r = compute_metrics(train_cv, [oof_r[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)

        hr_full = HybridRidgeSubsetModel(fidxs).fit(train_cv, s0_nom, lam_nom)
        if sub_key == "A3_Full_Hybrid":
            full_ridge_a3 = hr_full
        ta_all_r = compute_metrics(test_a, hr_full.predict(test_a, s0_nom, lam_nom), k0_mc_by_clean, w_by_clean)
        ta_clus_r = compute_metrics(test_a_clus, hr_full.predict(test_a_clus, s0_nom, lam_nom), k0_mc_by_clean, w_by_clean)
        ood_r = eval_ood_model(lambda rs, s0_, lam_, _m=hr_full: _m.predict(rs, s0_, lam_))

        # Hybrid-GBDT (3 seeds)
        oof_g_seeds = [{} for _ in SEEDS_3]
        for f, tr, va, s0_f, lam_f in fold_splits:
            fold_models = []
            for si, seed in enumerate(SEEDS_3):
                hg = HybridGBDTSubsetModel(fidxs, seed=seed + f).fit(tr, s0_f, lam_f)
                fold_models.append(hg)
                for r, p in zip(va, hg.predict(va, s0_f, lam_f)):
                    oof_g_seeds[si][r["run_id"]] = p
            if sub_key == "A3_Full_Hybrid":
                fold_gbdt_a3_models.append((f, va, s0_f, lam_f, fold_models))

        cv_g_list = [
            compute_metrics(train_cv, [sm[r["run_id"]] for r in train_cv], k0_mc_by_clean, w_by_clean)
            for sm in oof_g_seeds
        ]
        hg_full_seeds = [HybridGBDTSubsetModel(fidxs, seed=seed).fit(train_cv, s0_nom, lam_nom) for seed in SEEDS_3]
        if sub_key == "A3_Full_Hybrid":
            full_gbdt_a3_seeds = hg_full_seeds

        ta_all_g_list = [
            compute_metrics(test_a, m.predict(test_a, s0_nom, lam_nom), k0_mc_by_clean, w_by_clean)
            for m in hg_full_seeds
        ]
        ta_clus_g_list = [
            compute_metrics(test_a_clus, m.predict(test_a_clus, s0_nom, lam_nom), k0_mc_by_clean, w_by_clean)
            for m in hg_full_seeds
        ]
        ood_g_list = [
            eval_ood_model(lambda rs, s0_, lam_, _m=m: _m.predict(rs, s0_, lam_))
            for m in hg_full_seeds
        ]

        ood_g_avg = {
            "all_11_ood_pin_rms_pct": float(np.mean([o["all_11_ood_pin_rms_pct"] for o in ood_g_list])),
            "all_11_ood_pin_rms_std": float(np.std([o["all_11_ood_pin_rms_pct"] for o in ood_g_list])),
            "test_B_9_pin_rms_pct": float(np.mean([o["test_B_9_pin_rms_pct"] for o in ood_g_list])),
            "test_C_2_pin_rms_pct": float(np.mean([o["test_C_2_pin_rms_pct"] for o in ood_g_list])),
            "all_11_ood_k_rms_pcm": float(np.mean([o["all_11_ood_k_rms_pcm"] for o in ood_g_list])),
            "per_regime_pin_rms_pct": {
                reg["cid"]: round(float(np.mean([o["per_regime_pin_rms_pct"][reg["cid"]] for o in ood_g_list])), 3)
                for reg in ood_regimes
            },
        }

        ablation_table[sub_key] = {
            "label": cfg["label"],
            "description": cfg["description"],
            "n_features": len(fidxs),
            "features": [HYBRID_FEATURE_NAMES[i] for i in fidxs],
            "Ridge": {
                "cv_pin_rms_pct": cv_r["pin_rms_pct"],
                "cv_k_rms_pcm": cv_r["k_rms_pcm"],
                "test_a_all_pin_rms_pct": ta_all_r["pin_rms_pct"],
                "test_a_clus_pin_rms_pct": ta_clus_r["pin_rms_pct"],
                "test_a_k_rms_pcm": ta_all_r["k_rms_pcm"],
                "ood_1shot": ood_r,
            },
            "GBDT": {
                "cv_pin_rms_pct": float(np.mean([m["pin_rms_pct"] for m in cv_g_list])),
                "cv_pin_rms_std": float(np.std([m["pin_rms_pct"] for m in cv_g_list])),
                "cv_k_rms_pcm": float(np.mean([m["k_rms_pcm"] for m in cv_g_list])),
                "test_a_all_pin_rms_pct": float(np.mean([m["pin_rms_pct"] for m in ta_all_g_list])),
                "test_a_all_pin_rms_std": float(np.std([m["pin_rms_pct"] for m in ta_all_g_list])),
                "test_a_clus_pin_rms_pct": float(np.mean([m["pin_rms_pct"] for m in ta_clus_g_list])),
                "test_a_clus_pin_rms_std": float(np.std([m["pin_rms_pct"] for m in ta_clus_g_list])),
                "test_a_k_rms_pcm": float(np.mean([m["k_rms_pcm"] for m in ta_all_g_list])),
                "ood_1shot": ood_g_avg,
            },
        }

    # --- A4: Permutation Feature Importance for Hybrid-GBDT (5-fold OOF CV & Test A) ---
    n_repeats = 30
    rng_perm = np.random.default_rng(20260425)

    cv_fold_eval_data = []
    for f, va, s0_f, lam_f, fold_models in fold_gbdt_a3_models:
        X_va = np.vstack([
            build_hybrid_local_features(r, predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f), s0_f, lam_f)[0]
            for r in va
        ])
        a_phys_va = np.concatenate([predict_physics_absorption(r["p_clean"], r["H"], s0_f, lam_f) for r in va])
        a_tot_va = np.concatenate([r["a_tot"] for r in va])
        cv_fold_eval_data.append((X_va, a_phys_va, a_tot_va, fold_models))

    X_ta = np.vstack([
        build_hybrid_local_features(r, predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom), s0_nom, lam_nom)[0]
        for r in test_a
    ])
    a_phys_ta = np.concatenate([predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in test_a])
    a_tot_ta = np.concatenate([r["a_tot"] for r in test_a])

    def eval_oof_rms(cols: Optional[Sequence[int]], rng: np.random.Generator) -> float:
        fold_perms = [rng.permutation(X_va.shape[0]) for X_va, _, _, _ in cv_fold_eval_data]
        seed_rmss = []
        for si in range(len(SEEDS_3)):
            rel_parts = []
            for (X_va, a_phys_va, a_tot_va, f_models), perm in zip(cv_fold_eval_data, fold_perms):
                if cols is None:
                    X_use = X_va
                else:
                    X_use = X_va.copy()
                    for c in cols:
                        X_use[:, c] = X_va[perm, c]
                r_hat = np.clip(f_models[si].model.predict(X_use), -0.35, 0.35)
                a_hat = a_phys_va * (1.0 + r_hat)
                rel_parts.append((a_hat - a_tot_va) / a_tot_va * 100.0)
            rel_all = np.concatenate(rel_parts)
            seed_rmss.append(float(np.sqrt(np.mean(rel_all ** 2))))
        return float(np.mean(seed_rmss))

    def eval_ta_rms(cols: Optional[Sequence[int]], rng: np.random.Generator) -> float:
        perm = rng.permutation(X_ta.shape[0])
        if cols is None:
            X_use = X_ta
        else:
            X_use = X_ta.copy()
            for c in cols:
                X_use[:, c] = X_ta[perm, c]
        seed_rmss = []
        for m in full_gbdt_a3_seeds:
            r_hat = np.clip(m.model.predict(X_use), -0.35, 0.35)
            a_hat = a_phys_ta * (1.0 + r_hat)
            rel = (a_hat - a_tot_ta) / a_tot_ta * 100.0
            seed_rmss.append(float(np.sqrt(np.mean(rel ** 2))))
        return float(np.mean(seed_rmss))

    base_cv_rms = eval_oof_rms(None, rng_perm)
    base_ta_rms = eval_ta_rms(None, rng_perm)
    native_imp = np.mean([m.model.feature_importances_ for m in full_gbdt_a3_seeds], axis=0)

    per_feature_imp = []
    for fi, fname in enumerate(HYBRID_FEATURE_NAMES):
        deltas_cv = [eval_oof_rms([fi], rng_perm) - base_cv_rms for _ in range(n_repeats)]
        deltas_ta = [eval_ta_rms([fi], rng_perm) - base_ta_rms for _ in range(n_repeats)]
        grp = next(g for g, idxs in HYBRID_FEATURE_GROUPS.items() if fi in idxs)
        per_feature_imp.append({
            "feature": fname,
            "group": grp,
            "cv_delta_rms_pct_mean": float(np.mean(deltas_cv)),
            "cv_delta_rms_pct_std": float(np.std(deltas_cv)),
            "test_a_delta_rms_pct_mean": float(np.mean(deltas_ta)),
            "test_a_delta_rms_pct_std": float(np.std(deltas_ta)),
            "gbdt_gain_importance": float(native_imp[fi]),
        })
    per_feature_imp_sorted = sorted(per_feature_imp, key=lambda d: d["cv_delta_rms_pct_mean"], reverse=True)

    group_imp = []
    for gname, gidxs in HYBRID_FEATURE_GROUPS.items():
        deltas_cv = [eval_oof_rms(gidxs, rng_perm) - base_cv_rms for _ in range(n_repeats)]
        deltas_ta = [eval_ta_rms(gidxs, rng_perm) - base_ta_rms for _ in range(n_repeats)]
        group_imp.append({
            "group": gname,
            "n_features": len(gidxs),
            "cv_delta_rms_pct_mean": float(np.mean(deltas_cv)),
            "cv_delta_rms_pct_std": float(np.std(deltas_cv)),
            "test_a_delta_rms_pct_mean": float(np.mean(deltas_ta)),
            "test_a_delta_rms_pct_std": float(np.std(deltas_ta)),
        })
    group_imp_sorted = sorted(group_imp, key=lambda d: d["cv_delta_rms_pct_mean"], reverse=True)

    ablation_summary = {
        "n_repeats_perm": n_repeats,
        "full_train_physics_params": {"s0": round(s0_nom, 6), "lambda": round(lam_nom, 5)},
        "subsets": ablation_table,
        "A4_permutation_importance": {
            "baseline_cv_pin_rms_pct": round(base_cv_rms, 4),
            "baseline_test_a_pin_rms_pct": round(base_ta_rms, 4),
            "per_feature_ranked_by_cv": per_feature_imp_sorted,
            "by_group_ranked_by_cv": group_imp_sorted,
        },
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }

    full_models_cache = {
        "s0_nom": s0_nom,
        "lam_nom": lam_nom,
        "Hybrid_Ridge": full_ridge_a3,
        "Hybrid_GBDT_seeds": full_gbdt_a3_seeds,
    }
    return ablation_summary, full_models_cache


# =============================================================================
# TASK 2A: Ranking Fidelity on Test A
# =============================================================================
def compute_ranking_metrics_subset(
    true_vals: np.ndarray,
    pred_vals: np.ndarray,
    higher_is_better: bool = True,
    top_k: int = 5,
) -> dict:
    rho, _ = spearmanr(true_vals, pred_vals)
    tau, _ = kendalltau(true_vals, pred_vals)
    if higher_is_better:
        true_order = np.argsort(-true_vals)
        pred_order = np.argsort(-pred_vals)
        best_true = float(np.max(true_vals))
        picked_true = float(true_vals[pred_order[0]])
        regret_abs = best_true - picked_true
    else:
        true_order = np.argsort(true_vals)
        pred_order = np.argsort(pred_vals)
        best_true = float(np.min(true_vals))
        picked_true = float(true_vals[pred_order[0]])
        regret_abs = picked_true - best_true

    k_eff = min(top_k, len(true_vals))
    overlap = len(set(true_order[:k_eff].tolist()) & set(pred_order[:k_eff].tolist()))
    return {
        "spearman_rho": float(rho),
        "kendall_tau": float(tau),
        "top_k": int(k_eff),
        "top_k_hits": int(overlap),
        "top_k_acc": float(overlap / k_eff),
        "top1_exact_match": bool(pred_order[0] == true_order[0]),
        "top1_regret_abs": float(regret_abs),
        "top1_regret_pct": float(regret_abs / max(abs(best_true), 1e-12) * 100.0),
    }


def run_task2a_ranking(
    train_cv: Sequence[dict],
    test_a: Sequence[dict],
    full_models_cache: dict,
    k0_mc_by_clean: Dict[str, float],
    w_by_clean: Dict[str, float],
) -> dict:
    t0 = time.perf_counter()
    s0_nom = full_models_cache["s0_nom"]
    lam_nom = full_models_cache["lam_nom"]

    pure_gbdt_seeds = [PureGBDTModel(seed=s).fit(train_cv) for s in SEEDS_3]
    pure_gnn_seeds = [PureGNNModel(seed=s).fit(train_cv) for s in SEEDS_3]
    pure_gp = PureGPModel(seed=42).fit(train_cv)

    model_preds_seeds: Dict[str, List[List[np.ndarray]]] = {
        "M1_Physics": [[predict_physics_absorption(r["p_clean"], r["H"], s0_nom, lam_nom) for r in test_a]],
        "M5a_Hybrid_Ridge": [full_models_cache["Hybrid_Ridge"].predict(test_a, s0_nom, lam_nom)],
        "M5b_Hybrid_GBDT": [m.predict(test_a, s0_nom, lam_nom) for m in full_models_cache["Hybrid_GBDT_seeds"]],
        "M2a_Pure_GBDT": [m.predict(test_a) for m in pure_gbdt_seeds],
        "M3_Pure_GNN": [m.predict(test_a) for m in pure_gnn_seeds],
        "M4_Pure_GP": [pure_gp.predict(test_a)],
    }

    true_worth = np.array([float(np.sum(r["a_tot"])) for r in test_a], dtype=float)
    true_kinf = np.array([float(r["k_inf"]) for r in test_a], dtype=float)
    ns_arr = np.array([int(r["n_pins"]) for r in test_a], dtype=int)

    ranking_out: Dict[str, Any] = {}
    for mname, seed_preds_list in model_preds_seeds.items():
        all_worth_m, all_kinf_m = [], []
        wn_worth_by_N: Dict[int, List[dict]] = {16: [], 20: [], 24: []}
        wn_kinf_by_N: Dict[int, List[dict]] = {16: [], 20: [], 24: []}

        for preds in seed_preds_list:
            pred_worth = np.array([float(np.sum(p)) for p in preds], dtype=float)
            pred_kinf = np.array([
                k0_mc_by_clean[r["clean_ref"]] - w_by_clean[r["clean_ref"]] * float(np.sum(p))
                for r, p in zip(test_a, preds)
            ], dtype=float)

            all_worth_m.append(compute_ranking_metrics_subset(true_worth, pred_worth, higher_is_better=True, top_k=5))
            all_kinf_m.append(compute_ranking_metrics_subset(true_kinf, pred_kinf, higher_is_better=False, top_k=5))

            for N_val in (16, 20, 24):
                mask = ns_arr == N_val
                wn_worth_by_N[N_val].append(
                    compute_ranking_metrics_subset(true_worth[mask], pred_worth[mask], higher_is_better=True, top_k=5)
                )
                wn_kinf_by_N[N_val].append(
                    compute_ranking_metrics_subset(true_kinf[mask], pred_kinf[mask], higher_is_better=False, top_k=5)
                )

        def avg_rank(ms: Sequence[dict]) -> dict:
            return {
                "spearman_rho": float(np.mean([m["spearman_rho"] for m in ms])),
                "spearman_rho_std": float(np.std([m["spearman_rho"] for m in ms])),
                "kendall_tau": float(np.mean([m["kendall_tau"] for m in ms])),
                "top5_hits": float(np.mean([m["top_k_hits"] for m in ms])),
                "top5_acc": float(np.mean([m["top_k_acc"] for m in ms])),
                "top1_regret_pct": float(np.mean([m["top1_regret_pct"] for m in ms])),
                "top1_regret_abs": float(np.mean([m["top1_regret_abs"] for m in ms])),
            }

        per_N_worth = {str(N_val): avg_rank(wn_worth_by_N[N_val]) for N_val in (16, 20, 24)}
        per_N_kinf = {str(N_val): avg_rank(wn_kinf_by_N[N_val]) for N_val in (16, 20, 24)}

        mean_wn_worth = {
            "spearman_rho": float(np.mean([per_N_worth[str(N)]["spearman_rho"] for N in (16, 20, 24)])),
            "kendall_tau": float(np.mean([per_N_worth[str(N)]["kendall_tau"] for N in (16, 20, 24)])),
            "top5_hits": float(np.mean([per_N_worth[str(N)]["top5_hits"] for N in (16, 20, 24)])),
            "top5_acc": float(np.mean([per_N_worth[str(N)]["top5_acc"] for N in (16, 20, 24)])),
            "top1_regret_pct": float(np.mean([per_N_worth[str(N)]["top1_regret_pct"] for N in (16, 20, 24)])),
        }
        mean_wn_kinf = {
            "spearman_rho": float(np.mean([per_N_kinf[str(N)]["spearman_rho"] for N in (16, 20, 24)])),
            "kendall_tau": float(np.mean([per_N_kinf[str(N)]["kendall_tau"] for N in (16, 20, 24)])),
            "top5_hits": float(np.mean([per_N_kinf[str(N)]["top5_hits"] for N in (16, 20, 24)])),
            "top5_acc": float(np.mean([per_N_kinf[str(N)]["top5_acc"] for N in (16, 20, 24)])),
            "top1_regret_pcm": float(np.mean([per_N_kinf[str(N)]["top1_regret_abs"] * 1e5 for N in (16, 20, 24)])),
        }

        ranking_out[mname] = {
            "pooled_all36_worth": avg_rank(all_worth_m),
            "pooled_all36_kinf": avg_rank(all_kinf_m),
            "within_N_mean_worth": mean_wn_worth,
            "within_N_mean_kinf": mean_wn_kinf,
            "within_N_by_N_worth": per_N_worth,
            "within_N_by_N_kinf": per_N_kinf,
        }

    return {"models": ranking_out, "wall_time_s": round(time.perf_counter() - t0, 2)}


# =============================================================================
# TASK 2B: Fast 10,000-Layout N=16 Screening & Throughput Benchmark
# =============================================================================
def build_264_lookup_tables(clean_nominal: dict, H_nom: np.ndarray) -> dict:
    n_tot = len(FUEL_PINS)
    rc = np.array(FUEL_PINS, dtype=float)
    xy = np.array([pin_rc_to_box_xy(r, c) for r, c in FUEL_PINS], dtype=float)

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


def generate_exhaustive_d4_n16_layouts() -> List[Tuple[int, ...]]:
    """
    Enumerate ALL 2,628 unique octant-symmetric (D4) N=16 layouts on the 264
    valid fuel pins: C(27,2) + 27*C(12,2) + C(12,4) = 351 + 1782 + 495 = 2,628.
    """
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


def generate_10k_n16_candidates(lookup: dict, seed: int = 20260430) -> Tuple[np.ndarray, List[str]]:
    """
    Generate exactly 10,000 unique valid N=16 layouts respecting 25 GT exclusions:
      - 2,628 exhaustive octant-symmetric (D4)
      - 1,000 clustered unconstrained
      - 1,000 dispersed unconstrained
      - 5,372 uniform random unconstrained
    """
    rng = np.random.default_rng(seed)
    d4_layouts = generate_exhaustive_d4_n16_layouts()
    seen = set(d4_layouts)
    all_layouts: List[Tuple[int, ...]] = list(d4_layouts)
    categories: List[str] = ["octant_symmetric"] * len(d4_layouts)

    n_fuel = len(FUEL_PINS)
    d_refl = lookup["d_refl"]
    moore_nbrs = [np.where(lookup["is_moore"][i] > 0.5)[0].tolist() for i in range(n_fuel)]
    touch_nbrs = [np.where(lookup["is_touch"][i] > 0.5)[0].tolist() for i in range(n_fuel)]

    # 1,000 clustered unconstrained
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

    # 1,000 dispersed unconstrained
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

    # 5,372 uniform random unconstrained
    while len(all_layouts) < 10000:
        key = tuple(sorted(rng.choice(n_fuel, size=16, replace=False).tolist()))
        if key not in seen:
            seen.add(key)
            all_layouts.append(key)
            categories.append("unconstrained_random")

    return np.asarray(all_layouts, dtype=np.int32), categories


def eval_batch_physics_and_hybrid_features(
    layouts_idx: np.ndarray,
    lookup: dict,
    s0: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized exact Physics solve + 16-feature Hybrid extraction for [M, N] layouts."""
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


def verify_vectorized_equivalence(
    test_a_raw: Sequence[dict],
    test_a_prep: Sequence[dict],
    lookup: dict,
    s0: float,
    lam: float,
) -> float:
    raw_by_id = {r["run_id"]: r for r in test_a_raw}
    max_err = 0.0
    for N_val in (16, 20, 24):
        sub = [r for r in test_a_prep if r["n_pins"] == N_val]
        idxs_mat = np.vstack([
            [PIN_TO_IDX[(int(p["row"]), int(p["col"]))] for p in raw_by_id[r["run_id"]]["absorber_pins"]]
            for r in sub
        ])
        a_vec, X_vec = eval_batch_physics_and_hybrid_features(idxs_mat, lookup, s0, lam)
        X_vec = X_vec.reshape(len(sub), N_val, 16)
        for i, r in enumerate(sub):
            a_ref = predict_physics_absorption(r["p_clean"], r["H"], s0, lam)
            X_ref, _, _ = build_hybrid_local_features(r, a_ref, s0, lam)
            max_err = max(max_err, float(np.max(np.abs(a_vec[i] - a_ref))), float(np.max(np.abs(X_vec[i] - X_ref))))
    assert max_err < 1e-11, f"Vectorized equivalence failed: max_err={max_err}"
    return max_err


def describe_layout(
    idx_vec: np.ndarray,
    a_hyb: np.ndarray,
    a_phys: np.ndarray,
    lookup: dict,
    s0: float,
    k0_nom: float,
    w_nom: float,
    category: str,
) -> dict:
    p = lookup["p_clean_264"][idx_vec]
    indep_worth = float(np.sum(s0 * p))
    w_hyb = float(np.sum(a_hyb))
    w_phys = float(np.sum(a_phys))
    d_refl = lookup["d_refl"][np.ix_(idx_vec, idx_vec)].copy()
    np.fill_diagonal(d_refl, np.inf)
    nn_dist_cm = np.min(d_refl, axis=1)

    return {
        "category": category,
        "pins_rc": [[int(FUEL_PINS[i][0]), int(FUEL_PINS[i][1])] for i in idx_vec],
        "total_worth_hyb": round(w_hyb, 6),
        "total_worth_phys": round(w_phys, 6),
        "indep_worth": round(indep_worth, 6),
        "shadowing_efficiency_pct": round(w_hyb / indep_worth * 100.0, 2),
        "shadowing_loss_pct": round((1.0 - w_hyb / indep_worth) * 100.0, 2),
        "delta_kinf_hyb_pcm": round(w_nom * w_hyb * 1e5, 1),
        "delta_kinf_phys_pcm": round(w_nom * w_phys * 1e5, 1),
        "pred_kinf_hyb": round(k0_nom - w_nom * w_hyb, 5),
        "n_gt_ortho_pins": int(np.sum(lookup["adj_ortho_gt"][idx_vec])),
        "n_gt_moore_pins": int(np.sum(lookup["adj_moore_gt"][idx_vec])),
        "n_touching_pairs": int(np.sum(lookup["is_touch"][np.ix_(idx_vec, idx_vec)]) // 2),
        "n_moore_pairs": int(np.sum(lookup["is_moore"][np.ix_(idx_vec, idx_vec)]) // 2),
        "mean_nn_dist_cm": round(float(np.mean(nn_dist_cm)), 3),
        "mean_nn_dist_pitch": round(float(np.mean(nn_dist_cm) / PIN_PITCH_CM), 3),
        "min_pair_dist_pitch": round(float(np.min(nn_dist_cm) / PIN_PITCH_CM), 3),
    }


def summarize_group_descriptors(
    indices_subset: np.ndarray,
    layouts_idx: np.ndarray,
    a_hyb_all: np.ndarray,
    lookup: dict,
    s0: float,
    w_nom: float,
) -> dict:
    worths = np.sum(a_hyb_all[indices_subset], axis=1)
    dks = w_nom * worths * 1e5
    gt_orthos, gt_moores, touch_pairs, moore_pairs, nn_pitches, effs = [], [], [], [], [], []
    for k in indices_subset:
        iv = layouts_idx[k]
        p = lookup["p_clean_264"][iv]
        effs.append(float(np.sum(a_hyb_all[k]) / np.sum(s0 * p) * 100.0))
        gt_orthos.append(float(np.sum(lookup["adj_ortho_gt"][iv])))
        gt_moores.append(float(np.sum(lookup["adj_moore_gt"][iv])))
        touch_pairs.append(float(np.sum(lookup["is_touch"][np.ix_(iv, iv)]) / 2.0))
        moore_pairs.append(float(np.sum(lookup["is_moore"][np.ix_(iv, iv)]) / 2.0))
        d_r = lookup["d_refl"][np.ix_(iv, iv)].copy()
        np.fill_diagonal(d_r, np.inf)
        nn_pitches.append(float(np.mean(np.min(d_r, axis=1)) / PIN_PITCH_CM))

    return {
        "n_layouts": int(len(indices_subset)),
        "mean_worth": round(float(np.mean(worths)), 6),
        "mean_delta_kinf_pcm": round(float(np.mean(dks)), 1),
        "mean_shadowing_eff_pct": round(float(np.mean(effs)), 2),
        "mean_gt_ortho_pins": round(float(np.mean(gt_orthos)), 2),
        "mean_gt_moore_pins": round(float(np.mean(gt_moores)), 2),
        "mean_touching_pairs": round(float(np.mean(touch_pairs)), 2),
        "mean_moore_pairs": round(float(np.mean(moore_pairs)), 2),
        "mean_nn_dist_pitch": round(float(np.mean(nn_pitches)), 3),
    }


def run_task2b_screening(
    test_a_raw: Sequence[dict],
    test_a_prep: Sequence[dict],
    lookup: dict,
    full_models_cache: dict,
    k0_nom: float,
    w_nom: float,
) -> Tuple[dict, dict]:
    s0_nom = full_models_cache["s0_nom"]
    lam_nom = full_models_cache["lam_nom"]
    gbdt_single = full_models_cache["Hybrid_GBDT_seeds"][0].model
    gbdt_models = [m.model for m in full_models_cache["Hybrid_GBDT_seeds"]]

    max_equiv_err = verify_vectorized_equivalence(test_a_raw, test_a_prep, lookup, s0_nom, lam_nom)

    t_gen0 = time.perf_counter()
    layouts_idx, categories = generate_10k_n16_candidates(lookup, seed=20260430)
    t_gen = time.perf_counter() - t_gen0
    M, N = layouts_idx.shape
    cat_arr = np.array(categories)

    # Warm-up BLAS & sklearn
    _ = eval_batch_physics_and_hybrid_features(layouts_idx[:64], lookup, s0_nom, lam_nom)
    _ = gbdt_single.predict(np.zeros((64, 16), dtype=float))

    # Timing: Pure Physics (3 repeats, median)
    t_phys_runs = []
    a_phys_all = None
    for _ in range(3):
        t0 = time.perf_counter()
        p = lookup["p_clean_264"][layouts_idx]
        H_sub = lookup["H_nom"][layouts_idx[:, :, None], layouts_idx[:, None, :]]
        s = s0_nom * p
        A_mat = np.eye(N, dtype=float)[None, :, :] + lam_nom * (s[:, :, None] * H_sub)
        a_phys_all = np.linalg.solve(A_mat, s[:, :, None])[..., 0]
        t_phys_runs.append(time.perf_counter() - t0)
    t_phys_10k = float(np.median(t_phys_runs))

    # Timing: Hybrid-GBDT single model (3 repeats, median)
    t_hyb1_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        ap, X_hyb = eval_batch_physics_and_hybrid_features(layouts_idx, lookup, s0_nom, lam_nom)
        r_hat = np.clip(gbdt_single.predict(X_hyb), -0.35, 0.35).reshape(M, N)
        _ = ap * (1.0 + r_hat)
        t_hyb1_runs.append(time.perf_counter() - t0)
    t_hyb1_10k = float(np.median(t_hyb1_runs))

    # Timing & predictions: Hybrid-GBDT 3-seed ensemble
    t0 = time.perf_counter()
    ap_ens, X_hyb_ens = eval_batch_physics_and_hybrid_features(layouts_idx, lookup, s0_nom, lam_nom)
    r_hats = [np.clip(m.predict(X_hyb_ens), -0.35, 0.35).reshape(M, N) for m in gbdt_models]
    a_hyb_ens = ap_ens * (1.0 + np.mean(r_hats, axis=0))
    t_hyb3_10k = time.perf_counter() - t0

    # Unbatched single-layout Python loop latency on 1,000 layouts
    t0 = time.perf_counter()
    for k in range(1000):
        iv = layouts_idx[k]
        _ = predict_physics_absorption(lookup["p_clean_264"][iv], lookup["H_nom"][np.ix_(iv, iv)], s0_nom, lam_nom)
    t_phys_seq_ms = time.perf_counter() - t0

    worth_phys = np.sum(a_phys_all, axis=1)
    worth_hyb = np.sum(a_hyb_ens, axis=1)
    dk_hyb_pcm = w_nom * worth_hyb * 1e5

    oct_mask = cat_arr == "octant_symmetric"
    unc_mask = ~oct_mask
    rand_mask = cat_arr == "unconstrained_random"
    clus_mask = cat_arr == "unconstrained_clustered"
    disp_mask = cat_arr == "unconstrained_dispersed"

    def dist_stats(mask: np.ndarray) -> dict:
        w_sub = worth_hyb[mask]
        dk_sub = dk_hyb_pcm[mask]
        w_min, w_max = float(np.min(w_sub)), float(np.max(w_sub))
        dk_min, dk_max = float(np.min(dk_sub)), float(np.max(dk_sub))
        return {
            "n_layouts": int(np.sum(mask)),
            "worth_min": round(w_min, 6),
            "worth_median": round(float(np.median(w_sub)), 6),
            "worth_mean": round(float(np.mean(w_sub)), 6),
            "worth_max": round(w_max, 6),
            "spread_pct_of_max": round((w_max - w_min) / w_max * 100.0, 2),
            "spread_pct_of_min": round((w_max - w_min) / w_min * 100.0, 2),
            "delta_kinf_min_pcm": round(dk_min, 1),
            "delta_kinf_p05_pcm": round(float(np.percentile(dk_sub, 5)), 1),
            "delta_kinf_median_pcm": round(float(np.median(dk_sub)), 1),
            "delta_kinf_p95_pcm": round(float(np.percentile(dk_sub, 95)), 1),
            "delta_kinf_max_pcm": round(dk_max, 1),
            "delta_kinf_spread_pcm": round(dk_max - dk_min, 1),
        }

    order_all = np.argsort(-worth_hyb)
    oct_indices = np.where(oct_mask)[0]
    order_oct = oct_indices[np.argsort(-worth_hyb[oct_indices])]

    best_all_i, worst_all_i = int(order_all[0]), int(order_all[-1])
    best_oct_i, worst_oct_i = int(order_oct[0]), int(order_oct[-1])

    rho_10k, _ = spearmanr(worth_phys, worth_hyb)
    top50_overlap = len(set(np.argsort(-worth_phys)[:50].tolist()) & set(order_all[:50].tolist()))
    openmc_10k_s = M * OPENMC_WALL_TIME_S

    screening_summary = {
        "n_pins": N,
        "n_layouts_total": M,
        "vectorized_equivalence_max_err": float(max_equiv_err),
        "candidate_generation_time_s": round(t_gen, 3),
        "composition_counts": {
            "octant_symmetric_exhaustive": int(np.sum(oct_mask)),
            "unconstrained_random": int(np.sum(rand_mask)),
            "unconstrained_clustered": int(np.sum(clus_mask)),
            "unconstrained_dispersed": int(np.sum(disp_mask)),
        },
        "throughput_benchmark": {
            "openmc_ref_s_per_run": OPENMC_WALL_TIME_S,
            "openmc_10k_cpu_hours": round(openmc_10k_s / 3600.0, 1),
            "openmc_10k_days": round(openmc_10k_s / 86400.0, 2),
            "physics_10k_total_s": round(t_phys_10k, 4),
            "physics_ms_per_layout": round(t_phys_10k / M * 1000.0, 4),
            "physics_seq_ms_per_layout": round(t_phys_seq_ms, 4),
            "physics_speedup_vs_openmc": round(openmc_10k_s / t_phys_10k, 0),
            "hybrid_gbdt_single_10k_total_s": round(t_hyb1_10k, 4),
            "hybrid_gbdt_single_ms_per_layout": round(t_hyb1_10k / M * 1000.0, 4),
            "hybrid_gbdt_single_speedup_vs_openmc": round(openmc_10k_s / t_hyb1_10k, 0),
            "hybrid_gbdt_3seed_10k_total_s": round(t_hyb3_10k, 4),
            "hybrid_gbdt_3seed_ms_per_layout": round(t_hyb3_10k / M * 1000.0, 4),
            "hybrid_gbdt_3seed_speedup_vs_openmc": round(openmc_10k_s / t_hyb3_10k, 0),
        },
        "physics_vs_hybrid_10k_spearman_rho": round(float(rho_10k), 5),
        "physics_vs_hybrid_top50_overlap": int(top50_overlap),
        "distributions": {
            "all_10000": dist_stats(np.ones(M, dtype=bool)),
            "octant_symmetric_2628": dist_stats(oct_mask),
            "unconstrained_7372": dist_stats(unc_mask),
            "unconstrained_random_5372": dist_stats(rand_mask),
            "unconstrained_clustered_1000": dist_stats(clus_mask),
            "unconstrained_dispersed_1000": dist_stats(disp_mask),
        },
        "extremes": {
            "best_overall_min_shadowing": describe_layout(
                layouts_idx[best_all_i], a_hyb_ens[best_all_i], a_phys_all[best_all_i],
                lookup, s0_nom, k0_nom, w_nom, str(cat_arr[best_all_i]),
            ),
            "worst_overall_max_shadowing": describe_layout(
                layouts_idx[worst_all_i], a_hyb_ens[worst_all_i], a_phys_all[worst_all_i],
                lookup, s0_nom, k0_nom, w_nom, str(cat_arr[worst_all_i]),
            ),
            "best_octant_symmetric": describe_layout(
                layouts_idx[best_oct_i], a_hyb_ens[best_oct_i], a_phys_all[best_oct_i],
                lookup, s0_nom, k0_nom, w_nom, "octant_symmetric",
            ),
            "worst_octant_symmetric": describe_layout(
                layouts_idx[worst_oct_i], a_hyb_ens[worst_oct_i], a_phys_all[worst_oct_i],
                lookup, s0_nom, k0_nom, w_nom, "octant_symmetric",
            ),
        },
        "top_vs_bottom_characterization": {
            "top_25_overall": summarize_group_descriptors(order_all[:25], layouts_idx, a_hyb_ens, lookup, s0_nom, w_nom),
            "bottom_25_overall": summarize_group_descriptors(order_all[-25:], layouts_idx, a_hyb_ens, lookup, s0_nom, w_nom),
            "top_25_octant": summarize_group_descriptors(order_oct[:25], layouts_idx, a_hyb_ens, lookup, s0_nom, w_nom),
            "bottom_25_octant": summarize_group_descriptors(order_oct[-25:], layouts_idx, a_hyb_ens, lookup, s0_nom, w_nom),
        },
    }

    plot_arrays = {
        "dk_hyb_pcm": dk_hyb_pcm,
        "oct_mask": oct_mask,
        "rand_mask": rand_mask,
        "clus_mask": clus_mask,
        "disp_mask": disp_mask,
        "best_oct_rc": screening_summary["extremes"]["best_octant_symmetric"]["pins_rc"],
        "worst_all_rc": screening_summary["extremes"]["worst_overall_max_shadowing"]["pins_rc"],
    }
    return screening_summary, plot_arrays


# =============================================================================
# Publication Figure (2-Panel: Ablation + 10,000-Layout Screening Distribution)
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
        "legend.fontsize": 7.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def draw_mini_assembly(ax: plt.Axes, pins_rc: Sequence[Sequence[int]], pin_color: str, title: str) -> None:
    ax.set_xlim(-0.5, 16.5)
    ax.set_ylim(16.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.65)
        sp.set_color("#5A6572")

    ax.scatter([c for _, c in FUEL_PINS], [r for r, _ in FUEL_PINS], s=2.2, color="#E3E8EE", marker="s", linewidths=0, zorder=1)
    ax.scatter([c for _, c in GUIDE_TUBE_POSITIONS], [r for r, _ in GUIDE_TUBE_POSITIONS], s=5.5, color="#FFFFFF", edgecolor="#607080", marker="o", linewidths=0.55, zorder=2)
    ax.scatter([c for _, c in pins_rc], [r for r, _ in pins_rc], s=11.0, color=pin_color, edgecolor="white", marker="o", linewidths=0.35, zorder=3)
    ax.set_title(title, fontsize=6.7, fontweight="bold", pad=2.5, color="#1F2933")


def make_stage3c_figure(
    ablation_summary: dict,
    screening_summary: dict,
    plot_arrays: dict,
    fig_dir: str,
) -> Dict[str, str]:
    set_pub_style()
    os.makedirs(fig_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.06, 1.14], "wspace": 0.24}
    )

    # Panel a: Hybrid Residual Feature Ablation (A0-A3 across 4 regimes)
    subs = ablation_summary["subsets"]
    eval_groups = [
        ("In-Dist\n5-Fold CV",     lambda d: d["cv_pin_rms_pct"]),
        ("Test A\nAll (N=16–24)",  lambda d: d["test_a_all_pin_rms_pct"]),
        ("Test A\nClustered",      lambda d: d["test_a_clus_pin_rms_pct"]),
        ("OOD 11-Reg.\n(1-Shot)",  lambda d: d["ood_1shot"]["all_11_ood_pin_rms_pct"]),
    ]
    bar_specs = [
        ("A0_Pure_Physics", "GBDT",  "A0: Pure Physics",               "#4D5D6C", None),
        ("A1_GT_only",      "GBDT",  "A1: +GT adjacency only (GBDT)",  "#0072B2", None),
        ("A2_Cluster_only", "GBDT",  "A2: +Cluster/shadowing (GBDT)",  "#E69F00", None),
        ("A3_Full_Hybrid",  "Ridge", "A3: Full local Hybrid (Ridge)",  "#56B4E9", "//"),
        ("A3_Full_Hybrid",  "GBDT",  "A3: Full local Hybrid (GBDT)",   "#2E8B57", None),
    ]

    x = np.arange(len(eval_groups))
    w = 0.155
    ax1.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax1.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    ymax_a = 0.0
    for idx, (skey, mtype, lbl, col, hatch) in enumerate(bar_specs):
        vals = np.array([getter(subs[skey][mtype]) for _, getter in eval_groups], dtype=float)
        ymax_a = max(ymax_a, float(np.max(vals)))
        pos = x + (idx - 2.0) * w
        bars = ax1.bar(
            pos, vals, width=w * 0.90,
            color=col, edgecolor="white" if hatch is None else "#1E3A5F",
            linewidth=0.55, hatch=hatch, label=lbl, zorder=3,
        )
        if idx in (0, 4):
            txt_col = "#2E3B46" if idx == 0 else "#1B5E3A"
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, v + 0.055, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=txt_col,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in eval_groups], fontsize=7.9)
    ax1.set_ylabel("Per-pin absorption RMS error (%)")
    ax1.set_ylim(0.0, ymax_a * 1.32)
    ax1.set_title("Hybrid Residual Feature Ablation (A0–A3)", pad=9)
    ax1.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper left", ncol=2, frameon=True,
        facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=6.6, columnspacing=0.8,
    )
    ax1.text(-0.11, 1.04, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="bottom")

    # Panel b: 10,000-Layout N=16 Screening Distribution + Insets + Speedup
    dk = plot_arrays["dk_hyb_pcm"]
    oct_m, rand_m = plot_arrays["oct_mask"], plot_arrays["rand_mask"]
    clus_m, disp_m = plot_arrays["clus_mask"], plot_arrays["disp_mask"]

    bins = np.linspace(float(np.min(dk)) - 150.0, float(np.max(dk)) + 150.0, 52)
    # Plot density in units of 10^-3 pcm^-1 for clean, compact y-axis tick labels
    def plot_scaled_hist(vals: np.ndarray, col: str, ec: str, alpha: float, lw: float, lbl: str, zo: int) -> None:
        counts, edges = np.histogram(vals, bins=bins, density=True)
        ax2.bar(
            edges[:-1], counts * 1e3, width=np.diff(edges), align="edge",
            color=col, alpha=alpha, edgecolor=ec, lw=lw, label=lbl, zorder=zo,
        )

    plot_scaled_hist(dk[clus_m], "#C85A32", "#9C3F1E", 0.42, 0.45, f"Clustered unc. (n={int(np.sum(clus_m)):,})", 2)
    plot_scaled_hist(dk[rand_m], "#7C8FA1", "#516273", 0.36, 0.45, f"Random unc. (n={int(np.sum(rand_m)):,})", 3)
    plot_scaled_hist(dk[oct_m],  "#1E3A5F", "#102540", 0.46, 0.55, f"Octant-sym. exhaustive (n={int(np.sum(oct_m)):,})", 4)
    plot_scaled_hist(dk[disp_m], "#2E8B57", "#1C603B", 0.44, 0.50, f"Dispersed unc. (n={int(np.sum(disp_m)):,})", 5)

    ex = screening_summary["extremes"]
    dk_worst = ex["worst_overall_max_shadowing"]["delta_kinf_hyb_pcm"]
    eff_worst = ex["worst_overall_max_shadowing"]["shadowing_efficiency_pct"]
    dk_best_oct = ex["best_octant_symmetric"]["delta_kinf_hyb_pcm"]
    eff_best_oct = ex["best_octant_symmetric"]["shadowing_efficiency_pct"]
    dk_best_all = ex["best_overall_min_shadowing"]["delta_kinf_hyb_pcm"]

    ymax_b = ax2.get_ylim()[1]
    ax2.set_ylim(0.0, ymax_b * 1.54)
    y_top = ax2.get_ylim()[1]
    ax2.set_xlim(float(np.min(dk)) - 650.0, float(np.max(dk)) + 750.0)

    # Truncated vertical reference lines (stop cleanly below top callout & insets)
    ax2.axvline(dk_worst, ymin=0.0, ymax=0.58, color="#B23A1C", ls="--", lw=1.25, zorder=6)
    ax2.axvline(dk_best_all, ymin=0.0, ymax=0.58, color="#1B6B3F", ls="--", lw=1.25, zorder=6)
    if abs(dk_best_all - dk_best_oct) > 10.0:
        ax2.axvline(dk_best_oct, ymin=0.0, ymax=0.58, color="#1E3A5F", ls="-.", lw=1.15, zorder=6)

    tp = screening_summary["throughput_benchmark"]
    dist_all = screening_summary["distributions"]["all_10000"]
    speedup_m = tp["hybrid_gbdt_single_speedup_vs_openmc"] / 1e6
    callout_txt = (
        f"10,000 N=16 layouts screened\n"
        f"Hybrid-GBDT: {tp['hybrid_gbdt_single_10k_total_s']:.2f} s ({tp['hybrid_gbdt_single_ms_per_layout']:.3f} ms/layout)\n"
        f"Physics only: {tp['physics_10k_total_s']:.2f} s ({tp['physics_ms_per_layout']:.3f} ms/layout)\n"
        f"vs OpenMC (156 s/run): {speedup_m:.2f}×10⁶× speedup\n"
        f"Worth spread: {dist_all['delta_kinf_spread_pcm']:,.0f} pcm ({dist_all['spread_pct_of_max']:.1f}%)"
    )
    ax2.text(
        0.025, 0.965, callout_txt, transform=ax2.transAxes, va="top", ha="left", fontsize=6.6,
        color="#1A2634", bbox=dict(boxstyle="round,pad=0.32", fc="#F7FAFC", ec="#B8C7D6", lw=0.7), zorder=8,
    )

    # Non-overlapping callouts placed strictly in open whitespace with crisp arrows
    y_ann_w = y_top * 0.36
    y_ann_b = y_top * 0.50
    ax2.annotate(
        f"Max shadowing\n{dk_worst:,.0f} pcm ({eff_worst:.1f}% eff.)",
        xy=(dk_worst, y_ann_w), xytext=(dk_worst + 750.0, y_ann_w),
        fontsize=6.5, color="#9C2D12", fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E0B4A8", alpha=0.95, lw=0.55),
        arrowprops=dict(arrowstyle="->", color="#B23A1C", lw=0.85),
        zorder=7,
    )
    best_lbl = (
        f"Min shadowing (D4 opt.)\n{dk_best_oct:,.0f} pcm ({eff_best_oct:.1f}% eff.)"
        if abs(dk_best_all - dk_best_oct) <= 10.0
        else f"Min shadowing\nD4: {dk_best_oct:,.0f} | All: {dk_best_all:,.0f} pcm"
    )
    ax2.annotate(
        best_lbl,
        xy=(dk_best_all, y_ann_b), xytext=(dk_best_all - 3650.0, y_ann_b),
        fontsize=6.5, color="#155432", fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#A8D5BA", alpha=0.95, lw=0.55),
        arrowprops=dict(arrowstyle="->", color="#1B6B3F", lw=0.85, connectionstyle="arc3,rad=-0.08"),
        zorder=7,
    )

    inset_w = ax2.inset_axes([0.55, 0.63, 0.19, 0.30])
    draw_mini_assembly(inset_w, plot_arrays["worst_all_rc"], "#C85A32", "Worst (Clustered)")
    inset_b = ax2.inset_axes([0.775, 0.63, 0.19, 0.30])
    draw_mini_assembly(inset_b, plot_arrays["best_oct_rc"], "#2E8B57", "Best Octant (D4)")

    ax2.set_xlabel(r"Predicted total 16-pin Gd reactivity worth $\Delta k_\infty$ (pcm)")
    ax2.set_ylabel(r"Candidate density ($\times 10^{-3}\ \mathrm{pcm}^{-1}$)")
    ax2.set_title("Fast 10,000-Layout N=16 Design-Space Screening", pad=9)
    ax2.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=6.9,
    )
    ax2.text(-0.09, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="bottom")

    svg_p = os.path.join(fig_dir, "fig1_ablation_and_screening.svg")
    png_p = os.path.join(fig_dir, "fig1_ablation_and_screening.png")
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return {"svg": svg_p, "png": png_p}


# =============================================================================
# Console Summary Printer & Main
# =============================================================================
def print_summary_tables(summary: dict) -> None:
    print("\n" + "=" * 98)
    print("STAGE 3C: HYBRID RESIDUAL ABLATION & FAST 10,000-LAYOUT SCREENING SUMMARY")
    print("=" * 98)

    ab = summary["task1_ablation"]
    print("\n[TASK 1] Hybrid Residual Feature Ablation (Pin RMS%, MC Noise Floor = 1.16%)")
    hdr = f"{'Subset':20s} | {'Model':5s} | {'Feats':5s} | {'5-Fold CV':9s} | {'Test A All':10s} | {'Test A Clus':11s} | {'OOD 11 (1s)':11s}"
    print(hdr)
    print("-" * len(hdr))
    for skey in ("A0_Pure_Physics", "A1_GT_only", "A2_Cluster_only", "A3_Full_Hybrid"):
        entry = ab["subsets"][skey]
        nf = entry["n_features"]
        for mtype in (["GBDT"] if skey == "A0_Pure_Physics" else ["Ridge", "GBDT"]):
            d = entry[mtype]
            m_lbl = "Phys" if skey == "A0_Pure_Physics" else mtype
            print(
                f"{skey:20s} | {m_lbl:5s} | {nf:5d} | "
                f"{d['cv_pin_rms_pct']:8.2f}% | {d['test_a_all_pin_rms_pct']:9.2f}% | "
                f"{d['test_a_clus_pin_rms_pct']:10.2f}% | {d['ood_1shot']['all_11_ood_pin_rms_pct']:10.2f}%"
            )

    print("\n[A4] Hybrid-GBDT Permutation Feature Importance (Delta Pin RMS%, 30 repeats)")
    a4 = ab["A4_permutation_importance"]
    print("  By Feature Group:")
    for g in a4["by_group_ranked_by_cv"]:
        print(
            f"    {g['group']:28s} ({g['n_features']}f): "
            f"CV +{g['cv_delta_rms_pct_mean']:.3f}±{g['cv_delta_rms_pct_std']:.3f} pp | "
            f"Test A +{g['test_a_delta_rms_pct_mean']:.3f}±{g['test_a_delta_rms_pct_std']:.3f} pp"
        )
    print("  Top 8 Individual Features (ranked by CV delta RMS%):")
    for f in a4["per_feature_ranked_by_cv"][:8]:
        print(
            f"    {f['feature']:22s} [{f['group']:19s}]: "
            f"CV +{f['cv_delta_rms_pct_mean']:.3f} pp | "
            f"Test A +{f['test_a_delta_rms_pct_mean']:.3f} pp | gain={f['gbdt_gain_importance']:.3f}"
        )

    rk = summary["task2a_test_a_ranking"]["models"]
    print("\n[TASK 2A] Test A Layout Ranking Fidelity (Pooled 36 vs Fixed-N Mean across N=16,20,24)")
    hdr2 = (
        f"{'Model':18s} | {'Pool rho(W)':11s} {'Top5(W)':7s} | "
        f"{'FixN rho(W)':11s} {'Top5(W)':7s} {'Regret%':7s} | "
        f"{'FixN rho(k)':11s} {'Top5(k)':7s} {'Reg(pcm)':8s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for m in ("M1_Physics", "M5a_Hybrid_Ridge", "M5b_Hybrid_GBDT", "M2a_Pure_GBDT", "M3_Pure_GNN", "M4_Pure_GP"):
        d = rk[m]
        pw, ww, wk = d["pooled_all36_worth"], d["within_N_mean_worth"], d["within_N_mean_kinf"]
        print(
            f"{m:18s} | {pw['spearman_rho']:11.4f} {pw['top5_hits']:4.1f}/5  | "
            f"{ww['spearman_rho']:11.4f} {ww['top5_hits']:4.2f}/5  {ww['top1_regret_pct']:6.2f}% | "
            f"{wk['spearman_rho']:11.4f} {wk['top5_hits']:4.2f}/5  {wk['top1_regret_pcm']:7.1f}"
        )

    sc = summary["task2b_10k_screening"]
    tp = sc["throughput_benchmark"]
    print("\n[TASK 2B] Fast 10,000-Layout N=16 Screening Benchmark")
    print(f"  Vectorized equivalence max error vs Stage 3B: {sc['vectorized_equivalence_max_err']:.2e}")
    print(f"  Pure Physics (10,000 layouts)        : {tp['physics_10k_total_s']:.3f} s ({tp['physics_ms_per_layout']:.4f} ms/layout) -> {tp['physics_speedup_vs_openmc']:,.0f}x vs OpenMC")
    print(f"  Hybrid-GBDT 1-seed (10,000 layouts)  : {tp['hybrid_gbdt_single_10k_total_s']:.3f} s ({tp['hybrid_gbdt_single_ms_per_layout']:.4f} ms/layout) -> {tp['hybrid_gbdt_single_speedup_vs_openmc']:,.0f}x vs OpenMC")
    print(f"  Hybrid-GBDT 3-seed (10,000 layouts)  : {tp['hybrid_gbdt_3seed_10k_total_s']:.3f} s ({tp['hybrid_gbdt_3seed_ms_per_layout']:.4f} ms/layout) -> {tp['hybrid_gbdt_3seed_speedup_vs_openmc']:,.0f}x vs OpenMC")
    print(f"  Stage 2 OpenMC reference (10,000)    : {tp['openmc_10k_cpu_hours']:,.1f} h ({tp['openmc_10k_days']:.2f} days on 8-core CPU)")
    for dkey in ("all_10000", "octant_symmetric_2628", "unconstrained_7372"):
        ds = sc["distributions"][dkey]
        print(
            f"  {dkey:24s}: worth [{ds['worth_min']:.5f}, {ds['worth_max']:.5f}] "
            f"({ds['spread_pct_of_max']:.1f}% of max / {ds['spread_pct_of_min']:.1f}% of min), "
            f"dK [{ds['delta_kinf_min_pcm']:,.0f}, {ds['delta_kinf_max_pcm']:,.0f}] pcm (spread {ds['delta_kinf_spread_pcm']:,.0f} pcm)"
        )
    ex = sc["extremes"]
    for label, key in [
        ("Best Overall (min shadow)", "best_overall_min_shadowing"),
        ("Best Octant  (D4 global) ", "best_octant_symmetric"),
        ("Worst Octant (D4)        ", "worst_octant_symmetric"),
        ("Worst Overall(max shadow)", "worst_overall_max_shadowing"),
    ]:
        e = ex[key]
        print(
            f"  {label}: dK={e['delta_kinf_hyb_pcm']:7.1f} pcm, eff={e['shadowing_efficiency_pct']:5.2f}%, "
            f"GT_ortho={e['n_gt_ortho_pins']:2d}, touch_pairs={e['n_touching_pairs']:2d}, "
            f"mean_NN={e['mean_nn_dist_pitch']:.2f} pitches"
        )
    print("=" * 98)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3C Hybrid Residual Ablation & Fast 10k Screening.")
    parser.add_argument("--compiled", type=str, default="/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json")
    parser.add_argument("--summary-out", type=str, default="/content/drive/MyDrive/gd_shadowing/results/stage3c_ablation_screening.json")
    parser.add_argument("--fig-dir", type=str, default="/content/drive/MyDrive/gd_shadowing/figures/stage3c")
    parser.add_argument("--figures-only", action="store_true", help="Reload existing summary JSON and quickly regenerate figure.")
    args = parser.parse_args()

    t_total = time.perf_counter()
    torch.set_num_threads(max(1, os.cpu_count() or 2))

    print(f"Loading compiled dataset: {args.compiled}")
    with open(args.compiled, "r", encoding="utf-8") as f:
        ds = json.load(f)

    t0 = time.perf_counter()
    kernels_by_clean: Dict[str, np.ndarray] = {}
    k0_mc_by_clean: Dict[str, float] = {}
    w_by_clean: Dict[str, float] = {}
    for cid, cr in ds["clean_runs"].items():
        H_full, meta = build_full_264_kernel(cr["two_group_constants"])
        kernels_by_clean[cid] = H_full
        k0_mc_by_clean[cid] = float(cr["k_inf"])
        w_by_clean[cid] = float(meta["w_2g"])

    all_runs = [prepare_run(r, kernels_by_clean) for r in ds["runs"]]
    train_cv = [r for r in all_runs if r["split"] == "train_cv"]
    test_a = [r for r in all_runs if r["split"] == "test_extrap_A"]
    test_a_raw = [r for r in ds["runs"] if r["split"] == "test_extrap_A"]
    lookup = build_264_lookup_tables(ds["clean_runs"]["A0_clean_nominal"], kernels_by_clean["A0_clean_nominal"])
    print(f"Prepared {len(all_runs)} runs & 264-pin lookup in {time.perf_counter() - t0:.2f} s")

    if args.figures_only:
        with open(args.summary_out, "r", encoding="utf-8") as f:
            summary = json.load(f)
        s0_nom = float(summary["task1_ablation"]["full_train_physics_params"]["s0"])
        lam_nom = float(summary["task1_ablation"]["full_train_physics_params"]["lambda"])
        gbdt_seeds = [HybridGBDTSubsetModel(list(range(16)), seed=s).fit(train_cv, s0_nom, lam_nom) for s in SEEDS_3]
        layouts_idx, categories = generate_10k_n16_candidates(lookup, seed=20260430)
        cat_arr = np.array(categories)
        ap_ens, X_hyb_ens = eval_batch_physics_and_hybrid_features(layouts_idx, lookup, s0_nom, lam_nom)
        r_hats = [np.clip(m.model.predict(X_hyb_ens), -0.35, 0.35).reshape(layouts_idx.shape) for m in gbdt_seeds]
        a_hyb_ens = ap_ens * (1.0 + np.mean(r_hats, axis=0))
        dk_hyb_pcm = w_by_clean["A0_clean_nominal"] * np.sum(a_hyb_ens, axis=1) * 1e5
        plot_arrays = {
            "dk_hyb_pcm": dk_hyb_pcm,
            "oct_mask": cat_arr == "octant_symmetric",
            "rand_mask": cat_arr == "unconstrained_random",
            "clus_mask": cat_arr == "unconstrained_clustered",
            "disp_mask": cat_arr == "unconstrained_dispersed",
            "best_oct_rc": summary["task2b_10k_screening"]["extremes"]["best_octant_symmetric"]["pins_rc"],
            "worst_all_rc": summary["task2b_10k_screening"]["extremes"]["worst_overall_max_shadowing"]["pins_rc"],
        }
        figs = make_stage3c_figure(summary["task1_ablation"], summary["task2b_10k_screening"], plot_arrays, args.fig_dir)
        print("Regenerated figures:", figs)
        return 0

    print("Running Task 1 (Hybrid Residual Ablation A0-A3 & Permutation Importance A4)...")
    task1, full_models_cache = run_task1_ablation(all_runs, train_cv, test_a, k0_mc_by_clean, w_by_clean)
    print(f"  Task 1 complete in {task1['wall_time_s']:.1f} s")

    print("Running Task 2A (Test A Ranking Fidelity: Physics vs Hybrid vs Pure ML/GNN/GP)...")
    task2a = run_task2a_ranking(train_cv, test_a, full_models_cache, k0_mc_by_clean, w_by_clean)
    print(f"  Task 2A complete in {task2a['wall_time_s']:.1f} s")

    print("Running Task 2B (Fast 10,000-Layout N=16 Screening & Throughput Benchmark)...")
    task2b, plot_arrays = run_task2b_screening(
        test_a_raw, test_a, lookup, full_models_cache,
        k0_mc_by_clean["A0_clean_nominal"], w_by_clean["A0_clean_nominal"],
    )

    print("Generating Stage 3C publication figure (SVG + 300 DPI PNG)...")
    fig_paths = make_stage3c_figure(task1, task2b, plot_arrays, args.fig_dir)

    summary = {
        "schema_version": "stage3c_ablation_screening_v1",
        "seeds": SEEDS_3,
        "mc_noise_floor_pin_rms_pct": MC_NOISE_FLOOR_PCT,
        "mc_noise_floor_k_rms_pcm": MC_K_NOISE_PCM,
        "task1_ablation": task1,
        "task2a_test_a_ranking": task2a,
        "task2b_10k_screening": task2b,
        "figures": fig_paths,
        "total_wall_time_s": round(time.perf_counter() - t_total, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.summary_out)), exist_ok=True)
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_summary_tables(summary)
    print(f"\nSaved summary JSON: {args.summary_out}")
    print(f"Saved figures dir : {args.fig_dir}")
    print(f"Total runtime     : {summary['total_wall_time_s']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
