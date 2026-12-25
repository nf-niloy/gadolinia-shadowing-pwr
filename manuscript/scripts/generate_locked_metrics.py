#!/usr/bin/env python3
"""
Programmatically generate manuscript/locked_metrics.md from the three locked
Stage 3 summary JSON files. Zero hand-typed numbers.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_MD = ROOT / "manuscript" / "locked_metrics.md"


def load_json(name: str):
    with open(RESULTS / name, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_pm(mean, std, decimals=2):
    if std is None or std == 0.0:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def main():
    s3a = load_json("stage3a_physics_summary.json")
    s3b = load_json("stage3b_benchmark_summary.json")
    s3c = load_json("stage3c_ablation_screening.json")

    lines = []
    add = lines.append

    add("# Locked Manuscript Metrics (Single Source of Truth)")
    add("")
    add("**Generated programmatically** by `manuscript/scripts/generate_locked_metrics.py` directly from:")
    add("- `results/stage3a_physics_summary.json`")
    add("- `results/stage3b_benchmark_summary.json`")
    add("- `results/stage3c_ablation_screening.json`")
    add("")
    add("Every quantitative value in `manuscript/main.tex` must trace verbatim to a table below.")
    add("")

    # ------------------------------------------------------------------
    # SECTION 1: DATASET AUDIT & CLEAN 2G CONSTANTS
    # ------------------------------------------------------------------
    au = s3a["audit_summary"]
    add("## 1. Dataset Audit & Clean-Lattice Two-Group Constants (Stage 3A)")
    add("")
    add("| Property | Locked Value |")
    add("|---|---|")
    add(f"| Manifest SHA-256 | `{au['manifest_sha256']}` |")
    add(f"| Expected / Verified Runs | `{au['expected_entries']} / {au['found_entries']}` (`audit_passed = {au['audit_passed']}`) |")
    add(f"| Clean Runs / Poisoned Runs | `{au['n_clean_runs']}` / `{au['n_poisoned_runs']}` |")
    add(f"| Total Absorber Pins | `{au['total_absorber_pins']}` |")
    add(f"| Errors / Warnings | `{au['n_errors']}` / `{au['n_warnings']}` |")
    add(f"| Split Counts | " + ", ".join(f"`{k}`={v}" for k, v in au["split_counts"].items()) + " |")
    add(f"| $k_\\infty$ Range | `{au['k_inf_min']:.5f}` – `{au['k_inf_max']:.5f}` |")
    add(f"| $f_{{\\text{{epi}}}}$ Range | `{au['f_epi_min']:.4f}` – `{au['f_epi_max']:.4f}` |")
    add(f"| Total New OpenMC Wall Time | `{au['new_runs_total_wall_hours']:.3f} h` |")
    add(f"| Median OpenMC Speed | `{au['new_runs_median_hist_per_sec']:.1f} hist/s` |")
    add("")

    add("### 1.1 Seven Clean-Lattice Two-Group Constants (`0.625 eV` Cutoff, $(n,2n)$-Reduced)")
    add("")
    add("| Run ID | Condition | $k_{\\infty,\\text{MC}}$ | $\\sigma_k$ (pcm) | $k_{\\infty,2\\text{G}}$ | $\\Delta k$ (pcm) | $w_{2\\text{G}}$ | $H_{00}$ | $D_1$ (cm) | $D_2$ (cm) | $L_1$ (cm) | $L_2$ (cm) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in s3a["clean_runs_2g"]:
        add(
            f"| `{r['run_id']}` | `{r['condition_id']}` | {r['k_inf_mc']:.5f} | {r['k_inf_std_pcm']:.1f} | "
            f"{r['k_inf_2g']:.5f} | {r['k_diff_pcm']:+.2f} | {r['w_2g']:.4f} | {r['H_00']:.4f} | "
            f"{r['D_1']:.4f} | {r['D_2']:.4f} | {r['L1_cm']:.3f} | {r['L2_cm']:.3f} |"
        )
    add("")

    # ------------------------------------------------------------------
    # SECTION 2: TRUE MC NOISE FLOOR (A5_noise_dups)
    # ------------------------------------------------------------------
    nf = s3a["mc_noise_floor"]
    add("## 2. True Monte Carlo Noise Floor (`A5_noise_dups`, Duplicate-Seed Pairs)")
    add("")
    add(f"- **Pairs / Paired Pins:** `{nf['n_pairs']}` pairs, `{nf['total_paired_pins']}` pins")
    add(f"- **Pooled Single-Run Real Pin RMS%:** **`{nf['pooled_real_pin_rms_pct']:.4f}%`** vs OpenMC Reported `{nf['pooled_reported_pin_rms_pct']:.4f}%` (**`{nf['pooled_pin_inflation_ratio']:.4f}x`** real/apparent variance inflation)")
    add(f"- **Pooled Single-Run Real $k_\\infty$ RMS:** **`{nf['pooled_real_k_single_rms_pcm']:.2f} pcm`** vs OpenMC Reported `{nf['pooled_reported_k_single_rms_pcm']:.2f} pcm` (`{nf['pooled_k_inflation_ratio']:.4f}x` ratio; median $|\\Delta k_\\infty| = {nf['median_abs_dk_inf_pcm']:.2f}$ pcm, max `{nf['max_abs_dk_inf_pcm']:.2f} pcm`)")
    add("")
    add("| $N$ | Original Run | Duplicate Run | Real Pin RMS% | Reported Pin RMS% | Inflation | $\\Delta k_\\infty$ (pcm) | Implied $1\\sigma_k$ (pcm) | Reported $1\\sigma_k$ (pcm) | $|z_k|$ |")
    add("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for p in nf["pairs"]:
        add(
            f"| {p['n_pins']} | `{p['orig_run_id']}` | `{p['dup_run_id']}` | {p['real_pin_rms_pct']:.3f}% | "
            f"{p['reported_pin_rms_pct']:.3f}% | {p['inflation_ratio']:.2f}x | {p['dk_inf_pcm']:+.1f} | "
            f"{p['single_run_k_implied_pcm']:.1f} | {p['reported_k_std_pcm']:.1f} | {abs(p['k_z_score']):.2f} |"
        )
    add("")

    # ------------------------------------------------------------------
    # SECTION 3: 12-REGIME PHYSICS FITS & LAMBDA SCALING
    # ------------------------------------------------------------------
    add("## 3. Twelve-Regime Two-Group Shadowing Fits & $\\lambda(f_{\\text{epi}})$ Scaling (Stage 3A)")
    add("")
    nfc = s3a["nominal_fit_comparison"]
    add(
        f"- **Nominal Overfitting Check:** `train_cv` (200 runs): $s_0 = {nfc['train_cv_200runs']['s0']:.6f}$, "
        f"$\\lambda = {nfc['train_cv_200runs']['lambda']:.5f}$ (train `{nfc['train_cv_200runs']['train_rms_pct']:.4f}%`, "
        f"Test A `{nfc['train_cv_200runs']['testA_rms_pct']:.4f}%`) vs All Block A (236 runs): "
        f"$s_0 = {nfc['all_blockA_236runs_ref_only']['s0']:.6f}$, $\\lambda = {nfc['all_blockA_236runs_ref_only']['lambda']:.5f}$ "
        f"(all `{nfc['all_blockA_236runs_ref_only']['all_rms_pct']:.4f}%`)."
    )
    add("")
    add("| Regime | Runs | Pins | $f_{\\text{epi}}$ | $(1-f_{\\text{epi}})^2$ | $s_0$ | $\\lambda_{\\text{fit}}$ | Fit RMS% | $\\lambda=1$ RMS% | Indep RMS% | vs $\\lambda=1$ | $k_\\infty$ RMS (pcm) | $k_\\infty$ Bias (pcm) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in s3a["regimes_12"]:
        add(
            f"| {r['label']} | {r['n_runs']} | {r['n_pins_total']} | {r['f_epi']:.4f} | {r['one_minus_f_sq']:.4f} | "
            f"{r['s0_fit']:.6f} | {r['lambda_fit']:.4f} | {r['rms_fit_pct']:.2f}% | {r['rms_lam1_pct']:.2f}% | "
            f"{r['rms_indep_pct']:.2f}% | {r['improvement_vs_lam1']:.2f}x | {r['k_rms_pcm']:.1f} | {r['k_bias_pcm']:+.1f} |"
        )
    add("")

    add("### 3.1 Epithermal Coupling Scaling Law Fits ($\\lambda$ vs $(1 - f_{\\text{epi}})^2$)")
    add("")
    add("| Regime Subset | $n$ | Through-Origin $c$ | Origin $R^2$ | Origin RMSE | Blueprint ($c=0.93$) $R^2$ | Affine Intercept $a$ | Affine Slope $b$ | Affine $R^2$ | Affine RMSE |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, name in [
        ("all_12_regimes", "All 12 Regimes"),
        ("gd_10_regimes", "10 Gd2O3 Regimes"),
        ("fissile_11_regimes", "11 Fissile Regimes (Gd + Er2O3)"),
    ]:
        ls = s3a["lambda_scaling"][key]
        add(
            f"| {name} | {ls['n_regimes']} | {ls['origin_fit']['prefactor_c']:.4f} | {ls['origin_fit']['r2']:.4f} | "
            f"{ls['origin_fit']['rmse']:.4f} | {ls['blueprint_093']['r2']:.4f} | "
            f"{ls['affine_fit']['intercept']:.4f} | {ls['affine_fit']['slope']:.4f} | "
            f"{ls['affine_fit']['r2']:.4f} | {ls['affine_fit']['rmse']:.4f} |"
        )
    add("")

    # ------------------------------------------------------------------
    # SECTION 4: BLOCK A PURE-PHYSICS EXTRAPOLATION & RESIDUAL AUDIT
    # ------------------------------------------------------------------
    ex = s3a["blockA_extrapolation"]
    add("## 4. Block A Pure-Physics Zero-Refit Extrapolation & Residual Audit (Stage 3A)")
    add("")
    add("| Split / Family | Runs | Pins | Fit RMS% | Fit Bias% | $\\lambda=1$ RMS% | Indep RMS% | vs $\\lambda=1$ | $k_\\infty$ RMS (pcm) | $k_\\infty$ Bias (pcm) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, d in [
        ("Train/CV ($N \\le 12$)", ex["train_cv_overall"]),
        ("Test A Overall ($N \\in \\{16,20,24\\}$)", ex["test_extrap_A_overall"]),
        ("Test A — Symmetric", ex["testA_by_group"]["symmetric"]),
        ("Test A — Random", ex["testA_by_group"]["random"]),
        ("Test A — Clustered", ex["testA_by_group"]["clustered"]),
    ]:
        add(
            f"| {label} | {d['n_runs']} | {d['n_pins_total']} | {d['rms_fit_pct']:.2f}% | {d['bias_fit_pct']:+.2f}% | "
            f"{d['rms_lam1_pct']:.2f}% | {d['rms_indep_pct']:.2f}% | {d['improvement_vs_lam1']:.2f}x | "
            f"{d['k_rms_pcm']:.1f} | {d['k_bias_pcm']:+.1f} |"
        )
    add("")

    add("### 4.1 Pure-Physics Pin RMS% by Pin Count $N$")
    add("")
    add("| $N$ | Split | Runs | Pins | Fit RMS% | $\\lambda=1$ RMS% | Indep RMS% | $k_\\infty$ RMS (pcm) |")
    add("|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in ex["by_N"]:
        add(
            f"| {row['n_pins']} | `{row.get('split', 'train_cv' if row['n_pins'] <= 12 else 'test_extrap_A')}` | "
            f"{row['n_runs']} | {row['n_pins_total']} | {row['rms_fit_pct']:.2f}% | "
            f"{row['rms_lam1_pct']:.2f}% | {row['rms_indep_pct']:.2f}% | {row['k_rms_pcm']:.1f} |"
        )
    add("")

    add("### 4.2 Homogenized Physics Residual Audit (Guide Tubes, Crowding, Spectral Hardening)")
    add("")
    ra_a = s3a["residual_audit"]["blockA_combined"]
    ra_ta = s3a["residual_audit"]["blockA_test_extrap_A"]
    ra_b = s3a["residual_audit"]["blockB_all11"]
    add("| Subgroup | Block A Combined ($n$, Bias%, RMS%) | Test A Only ($n$, Bias%, RMS%) | Block B All 11 ($n$, Bias%, RMS%) |")
    add("|---|---|---|---|")
    for gt_key, gt_lbl in [("ortho", "GT Orthogonal"), ("diag_only", "GT Diagonal-Only"), ("non_gt", "Non-GT Adjacent")]:
        a1 = ra_a["by_gt_class"][gt_key]
        t1 = ra_ta["by_gt_class"][gt_key]
        b1 = ra_b["by_gt_class"][gt_key]
        add(
            f"| {gt_lbl} | {a1['n']}, {a1['bias_pct']:+.2f}%, {a1['rms_pct']:.2f}% | "
            f"{t1['n']}, {t1['bias_pct']:+.2f}%, {t1['rms_pct']:.2f}% | "
            f"{b1['n']}, {b1['bias_pct']:+.2f}%, {b1['rms_pct']:.2f}% |"
        )
    add("")
    add("**Block A Combined by Touching Absorber Neighbors (`n_touch_abs`):**")
    add("")
    add("| Touching Absorbers | Pins ($n$) | Bias% | RMS% | MAE% |")
    add("|---|---:|---:|---:|---:|")
    for k, v in ra_a["by_n_touch_abs"].items():
        add(f"| `{k}` | {v['n']} | {v['bias_pct']:+.2f}% | {v['rms_pct']:.2f}% | {v['mae_pct']:.2f}% |")
    add("")
    add("**Block A Combined by Pin-Level $f_{\\text{epi,pin}}$ Quartiles:**")
    add("")
    add("| Quartile | $f_{\\text{epi,pin}}$ Range | Pins ($n$) | Bias% | RMS% |")
    add("|---|---|---:|---:|---:|")
    for idx, q in enumerate(ra_a["by_f_epi_quartile"], 1):
        add(f"| Q{idx} | `{q['bin_lo']*100:.2f}% – {q['bin_hi']*100:.2f}%` | {q['n']} | {q['bias_pct']:+.2f}% | {q['rms_pct']:.2f}% |")
    add("")
    ca = ra_a["correlations_with_abs_err"]
    add("**Block A Correlations with $|e|$ (Pearson $r$ / Spearman $\\rho$):** " + ", ".join(
        f"`{k}` = `{v['pearson_r']:+.4f}` / `{v['spearman_rho']:+.4f}`" for k, v in ca.items()
    ))
    add("")

    # ------------------------------------------------------------------
    # SECTION 5: STAGE 3B BENCHMARKS (EVAL 1–4)
    # ------------------------------------------------------------------
    add("## 5. Physics vs Pure ML/GNN/GP vs Hybrid Benchmarks (Stage 3B)")
    add("")
    add(f"- **Seeds:** `{s3b['seeds']}` | **MC Noise Floor:** `{s3b['mc_noise_floor_pin_rms_pct']:.2f}%` pin RMS, `{s3b['mc_noise_floor_k_rms_pcm']:.1f} pcm` $k_\\infty$ RMS.")
    add("")
    model_order = [
        ("M1_Physics", "M1: Pure Physics (2-param)"),
        ("M2a_Pure_GBDT", "M2a: Pure GBDT"),
        ("M2b_Pure_MLP", "M2b: Pure MLP"),
        ("M3_Pure_GNN", "M3: Pure GNN (MPNN)"),
        ("M4_Pure_GP", "M4: Pure GP (Matérn-2.5)"),
        ("M5a_Hybrid_Ridge", "M5a: Hybrid Physics+Ridge"),
        ("M5b_Hybrid_GBDT", "M5b: Hybrid Physics+GBDT"),
        ("M5c_Hybrid_GNN", "M5c: Hybrid Physics+GNN"),
    ]

    add("### 5.1 Eval 1 (In-Distribution 5-Fold CV, $N \\le 12$) & Eval 2 (Test A Extrapolation, $N \\in \\{16,20,24\\}$)")
    add("")
    add("| Model | CV Pin RMS% | CV Max% | CV $k_\\infty$ (pcm) | Test A All% | Test A Sym% | Test A Rand% | Test A Clus% | Test A $k_\\infty$ (pcm) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    e1 = s3b["eval1_5fold_cv"]["models"]
    e2 = s3b["eval2_test_a"]["models"]
    for mk, mlbl in model_order:
        m1 = e1[mk]
        m2 = e2[mk]
        ov = m2["overall"]
        fam = m2["by_family"]
        add(
            f"| {mlbl} | {fmt_pm(m1['pin_rms_pct'], m1.get('pin_rms_pct_std', 0.0), 2)} | "
            f"{m1['pin_max_abs_pct']:.2f}% | {m1['k_rms_pcm']:.1f} | "
            f"{fmt_pm(ov['pin_rms_pct'], ov.get('pin_rms_pct_std', 0.0), 2)} | "
            f"{fam['Symmetric']['pin_rms_pct']:.2f}% | {fam['Random']['pin_rms_pct']:.2f}% | "
            f"{fam['Clustered']['pin_rms_pct']:.2f}% | {ov['k_rms_pcm']:.1f} |"
        )
    add("")

    add("### 5.2 Eval 3: Sample Efficiency on Test A (Pin RMS% Mean ± Std Across 3 Subsets)")
    add("")
    n_vals = s3b["eval3_sample_efficiency"]["n_values"]
    curves = s3b["eval3_sample_efficiency"]["curves"]
    add("| Model | " + " | ".join(f"$n={n}$" for n in n_vals) + " |")
    add("|---|" + "|".join(["---:"] * len(n_vals)) + "|")
    for mk, mlbl in model_order:
        cells = []
        for n in n_vals:
            c = curves[mk][str(n)]
            cells.append(f"{c['pin_rms_mean']:.2f} ± {c['pin_rms_std']:.2f}")
        add(f"| {mlbl} | " + " | ".join(cells) + " |")
    add("")

    add("### 5.3 Eval 4: OOD Regime Transfer Summary (Mean Pin RMS% & $k_\\infty$ RMS across Held-Out Runs)")
    add("")
    gs = s3b["eval4_ood_transfer"]["group_summary"]
    add("**A. Zero-Shot Transfer (0 Target Poisoned Runs, Clean $\\bar{\\phi}_2$-Scaling for Physics/Hybrid):**")
    add("")
    add("| Model | Test B Host-6 (`B04–B09`) | Test B All-9 (`B01–B09`) | Test C Alt-2 (`B10–B11`) | All-11 OOD |")
    add("|---|---:|---:|---:|---:|")
    zs_keys = [
        ("M1_Physics_phi2", "M1: Pure Physics (phi2)"),
        ("M1_Physics_phi2_aff", "M1: Pure Physics (phi2 + affine lam)"),
        ("M2a_Pure_GBDT", "M2a: Pure GBDT"),
        ("M2b_Pure_MLP", "M2b: Pure MLP"),
        ("M3_Pure_GNN", "M3: Pure GNN"),
        ("M4_Pure_GP", "M4: Pure GP"),
        ("M5a_Hybrid_Ridge", "M5a: Hybrid-Ridge (frozen)"),
        ("M5b_Hybrid_GBDT", "M5b: Hybrid-GBDT (frozen)"),
        ("M5c_Hybrid_GNN", "M5c: Hybrid-GNN (frozen)"),
    ]
    for zk, zlbl in zs_keys:
        add(
            f"| {zlbl} | {gs['test_B_host6']['zero_shot_mean_pin_rms_pct'][zk]:.2f}% | "
            f"{gs['test_B_all9']['zero_shot_mean_pin_rms_pct'][zk]:.2f}% | "
            f"{gs['test_C_alt2']['zero_shot_mean_pin_rms_pct'][zk]:.2f}% | "
            f"{gs['all_11_ood']['zero_shot_mean_pin_rms_pct'][zk]:.2f}% |"
        )
    add("")

    add("**B. 1-Shot Anchor Recalibration (Single 12-Pin Anchor; Residual ML 100% Frozen):**")
    add("")
    add("| Model | Test B All-9 Pin% | Test B $k_\\infty$ (pcm) | Test C Alt-2 Pin% | Test C $k_\\infty$ (pcm) | All-11 OOD Pin% | All-11 $k_\\infty$ (pcm) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    os_keys = [
        ("M1_Physics_2p", "M1: Pure Physics (2-param)"),
        ("M1_Physics_aff", "M1: Pure Physics (1-param affine)"),
        ("M2a_Pure_GBDT_scale", "M2a: Pure GBDT (1-shot scale)"),
        ("M2b_Pure_MLP_scale", "M2b: Pure MLP (1-shot scale)"),
        ("M3_Pure_GNN_scale", "M3: Pure GNN (1-shot scale)"),
        ("M4_Pure_GP_scale", "M4: Pure GP (1-shot scale)"),
        ("M5a_Hybrid_Ridge_2p", "M5a: Hybrid-Ridge (2-param, frozen)"),
        ("M5b_Hybrid_GBDT_2p", "M5b: Hybrid-GBDT (2-param, frozen)"),
        ("M5b_Hybrid_GBDT_aff", "M5b: Hybrid-GBDT (1-param affine, frozen)"),
        ("M5c_Hybrid_GNN_2p", "M5c: Hybrid-GNN (2-param, frozen)"),
    ]
    for ok, olbl in os_keys:
        add(
            f"| {olbl} | {gs['test_B_all9']['one_shot_mean_pin_rms_pct'][ok]:.2f}% | "
            f"{gs['test_B_all9']['one_shot_mean_k_rms_pcm'][ok]:.1f} | "
            f"{gs['test_C_alt2']['one_shot_mean_pin_rms_pct'][ok]:.2f}% | "
            f"{gs['test_C_alt2']['one_shot_mean_k_rms_pcm'][ok]:.1f} | "
            f"{gs['all_11_ood']['one_shot_mean_pin_rms_pct'][ok]:.2f}% | "
            f"{gs['all_11_ood']['one_shot_mean_k_rms_pcm'][ok]:.1f} |"
        )
    add("")

    add("**C. Per-Regime 1-Shot (2-Param) Pin RMS% Across All 11 OOD Regimes:**")
    add("")
    add("| Regime | Group | M1 Physics | M5a Hybrid-Ridge | M5b Hybrid-GBDT | M5c Hybrid-GNN | M2a Pure GBDT | M3 Pure GNN | M4 Pure GP |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for rk, rd in s3b["eval4_ood_transfer"]["per_regime"].items():
        os_r = rd["one_shot"]
        add(
            f"| {rd['label']} | {rd['group']} | {os_r['M1_Physics_2p']['pin_rms_pct']:.2f}% | "
            f"{os_r['M5a_Hybrid_Ridge_2p']['pin_rms_pct']:.2f}% | {os_r['M5b_Hybrid_GBDT_2p']['pin_rms_pct']:.2f}% | "
            f"{os_r['M5c_Hybrid_GNN_2p']['pin_rms_pct']:.2f}% | {os_r['M2a_Pure_GBDT_scale']['pin_rms_pct']:.2f}% | "
            f"{os_r['M3_Pure_GNN_scale']['pin_rms_pct']:.2f}% | {os_r['M4_Pure_GP_scale']['pin_rms_pct']:.2f}% |"
        )
    add("")

    # ------------------------------------------------------------------
    # SECTION 6: STAGE 3C ABLATION, RANKING & 10,000-LAYOUT SCREENING
    # ------------------------------------------------------------------
    add("## 6. Hybrid Residual Ablation, Ranking Fidelity & 10,000-Layout Screening (Stage 3C)")
    add("")
    add("### 6.1 Progressive Feature Ablation (A0–A3, Frozen Weights on Test A & 1-Shot OOD)")
    add("")
    add("| Subset | Model | Feats | 5-Fold CV | Test A All | Test A Clus | All-11 OOD (1-Shot) | All-11 OOD $k_\\infty$ (pcm) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    subs = s3c["task1_ablation"]["subsets"]
    a0 = subs["A0_Pure_Physics"]["Ridge"]
    add(
        f"| A0: Pure Physics | Physics | 0 | {a0['cv_pin_rms_pct']:.2f}% | {a0['test_a_all_pin_rms_pct']:.2f}% | "
        f"{a0['test_a_clus_pin_rms_pct']:.2f}% | {a0['ood_1shot']['all_11_ood_pin_rms_pct']:.2f}% | "
        f"{a0['ood_1shot']['all_11_ood_k_rms_pcm']:.1f} |"
    )
    for sk in ["A1_GT_only", "A2_Cluster_only", "A3_Full_Hybrid"]:
        sd = subs[sk]
        for mname in ["Ridge", "GBDT"]:
            md = sd[mname]
            add(
                f"| {sd['label']} | {mname} | {sd['n_features']} | {md['cv_pin_rms_pct']:.2f}% | "
                f"{md['test_a_all_pin_rms_pct']:.2f}% | {md['test_a_clus_pin_rms_pct']:.2f}% | "
                f"{md['ood_1shot']['all_11_ood_pin_rms_pct']:.2f}% | {md['ood_1shot']['all_11_ood_k_rms_pcm']:.1f} |"
            )
    add("")

    add("### 6.2 A4 Permutation Feature Importance (Hybrid-GBDT, 30 Repeats, $\\Delta$ Pin RMS%)")
    add("")
    a4 = s3c["task1_ablation"]["A4_permutation_importance"]
    add("**By Physical Feature Group:**")
    add("")
    add("| Feature Group | Feats | CV $\\Delta$ RMS% | Test A $\\Delta$ RMS% |")
    add("|---|---:|---:|---:|")
    for g in a4["by_group_ranked_by_cv"]:
        add(
            f"| {g['group']} | {g['n_features']} | "
            f"+{g['cv_delta_rms_pct_mean']:.3f} ± {g['cv_delta_rms_pct_std']:.3f} | "
            f"+{g['test_a_delta_rms_pct_mean']:.3f} ± {g['test_a_delta_rms_pct_std']:.3f} |"
        )
    add("")
    add("**Top 8 Individual Features (Ranked by CV $\\Delta$ RMS%):**")
    add("")
    add("| Rank | Feature | Group | CV $\\Delta$ RMS% | Test A $\\Delta$ RMS% | GBDT Gain |")
    add("|---:|---|---|---:|---:|---:|")
    for idx, frow in enumerate(a4["per_feature_ranked_by_cv"][:8], 1):
        add(
            f"| {idx} | `{frow['feature']}` | {frow['group']} | "
            f"+{frow['cv_delta_rms_pct_mean']:.3f} ± {frow['cv_delta_rms_pct_std']:.3f} | "
            f"+{frow['test_a_delta_rms_pct_mean']:.3f} ± {frow['test_a_delta_rms_pct_std']:.3f} | "
            f"{frow['gbdt_gain_importance']:.3f} |"
        )
    add("")

    add("### 6.3 Task 2A: Test A Layout Ranking Fidelity (36 Layouts; Fixed-$N$ Mean Across $N \\in \\{16,20,24\\}$)")
    add("")
    add("| Model | Pooled $\\rho(W)$ | Pooled Top-5 ($W$) | Pooled $\\rho(k_\\infty)$ | Fixed-$N$ $\\rho(W)$ | Fixed-$N$ Top-5 ($W$) | Fixed-$N$ Top-1 Regret ($W$ / $k_\\infty$) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    rk_models = [
        ("M1_Physics", "M1: Pure Physics"),
        ("M5a_Hybrid_Ridge", "M5a: Hybrid-Ridge"),
        ("M5b_Hybrid_GBDT", "M5b: Hybrid-GBDT"),
        ("M2a_Pure_GBDT", "M2a: Pure GBDT"),
        ("M3_Pure_GNN", "M3: Pure GNN"),
        ("M4_Pure_GP", "M4: Pure GP"),
    ]
    for mk, mlbl in rk_models:
        rm = s3c["task2a_test_a_ranking"]["models"][mk]
        pw = rm["pooled_all36_worth"]
        pk = rm["pooled_all36_kinf"]
        fw = rm["within_N_mean_worth"]
        fk = rm["within_N_mean_kinf"]
        add(
            f"| {mlbl} | {pw['spearman_rho']:.4f} | {pw['top5_hits']:.1f}/5 | {pk['spearman_rho']:.4f} | "
            f"{fw['spearman_rho']:.4f} | {fw['top5_hits']:.2f}/5 | {fw['top1_regret_pct']:.2f}% / {fk['top1_regret_pcm']:.1f} pcm |"
        )
    add("")

    add("### 6.4 Task 2B: Fast 10,000-Layout $N=16$ Screening Throughput & Shadowing Envelope")
    add("")
    t2b = s3c["task2b_10k_screening"]
    tp = t2b["throughput_benchmark"]
    add("| Metric | Locked Value |")
    add("|---|---|")
    add(f"| Screened Layouts ($N={t2b['n_pins']}$) | `{t2b['n_layouts_total']}` (`{t2b['composition_counts']['octant_symmetric_exhaustive']}` exhaustive $D_4$ + `{t2b['composition_counts']['unconstrained_random']}` random + `{t2b['composition_counts']['unconstrained_clustered']}` clustered + `{t2b['composition_counts']['unconstrained_dispersed']}` dispersed) |")
    add(f"| Vectorized Equivalence Max Abs Error | `{t2b['vectorized_equivalence_max_err']:.2e}` |")
    add(f"| OpenMC Reference Cost (10,000 runs @ {tp['openmc_ref_s_per_run']:.0f} s/run) | `{tp['openmc_10k_cpu_hours']:.1f} h` (`{tp['openmc_10k_days']:.2f} days`) |")
    add(f"| Pure Physics (Batched 10k / Unbatched Loop) | `{tp['physics_10k_total_s']:.3f} s` (`{tp['physics_ms_per_layout']:.4f} ms/layout`, **`{tp['physics_speedup_vs_openmc']/1e6:.2f}e6 x`**) / `{tp['physics_seq_ms_per_layout']:.4f} ms/layout` |")
    add(f"| Hybrid-GBDT 1-Seed (10k) | `{tp['hybrid_gbdt_single_10k_total_s']:.4f} s` (`{tp['hybrid_gbdt_single_ms_per_layout']:.4f} ms/layout`, **`{tp['hybrid_gbdt_single_speedup_vs_openmc']/1e6:.2f}e6 x`**) |")
    add(f"| Hybrid-GBDT 3-Seed Ensemble (10k) | `{tp['hybrid_gbdt_3seed_10k_total_s']:.4f} s` (`{tp['hybrid_gbdt_3seed_ms_per_layout']:.4f} ms/layout`, **`{tp['hybrid_gbdt_3seed_speedup_vs_openmc']/1e6:.2f}e6 x`**) |")
    add(f"| Physics vs Hybrid-GBDT 10k Agreement | Spearman $\\rho = {t2b['physics_vs_hybrid_10k_spearman_rho']:.5f}$, Top-50 overlap `{t2b['physics_vs_hybrid_top50_overlap']}/50` |")
    add("")

    add("**Shadowing Distributions ($N=16$, Hybrid-GBDT):**")
    add("")
    add("| Pool | Count | Min $\\Delta k_\\infty$ (pcm) | Median $\\Delta k_\\infty$ (pcm) | Max $\\Delta k_\\infty$ (pcm) | Spread (pcm) | Spread (% of max) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for dk, dlbl in [
        ("all_10000", "All 10,000 Layouts"),
        ("octant_symmetric_2628", "Exhaustive $D_4$ (2,628)"),
        ("unconstrained_7372", "Unconstrained (7,372)"),
    ]:
        dd = t2b["distributions"][dk]
        add(
            f"| {dlbl} | {dd['n_layouts']} | {dd['delta_kinf_min_pcm']:.1f} | {dd['delta_kinf_median_pcm']:.1f} | "
            f"{dd['delta_kinf_max_pcm']:.1f} | {dd['delta_kinf_spread_pcm']:.1f} | {dd['spread_pct_of_max']:.2f}% |"
        )
    add("")

    add("**Extreme Layouts & Top-25 vs Bottom-25 Characterization:**")
    add("")
    add("| Design | Category | Worth ($\\sum a_i$) | $\\Delta k_\\infty$ (pcm) | Pred $k_\\infty$ | Shadow Eff.% | Ortho GT | Touching Pairs | Mean NN (pitch) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for ek, elbl in [
        ("best_overall_min_shadowing", "Best Overall (= Best $D_4$)"),
        ("worst_octant_symmetric", "Worst $D_4$"),
        ("worst_overall_max_shadowing", "Worst Overall (Corner Cluster)"),
    ]:
        exd = t2b["extremes"][ek]
        add(
            f"| {elbl} | `{exd['category']}` | {exd['total_worth_hyb']:.6f} | {exd['delta_kinf_hyb_pcm']:.1f} | "
            f"{exd['pred_kinf_hyb']:.5f} | {exd['shadowing_efficiency_pct']:.2f}% | {exd['n_gt_ortho_pins']}/16 | "
            f"{exd['n_touching_pairs']} | {exd['mean_nn_dist_pitch']:.3f} |"
        )
    tb = t2b["top_vs_bottom_characterization"]
    for tk, tlbl in [("top_25_overall", "Top-25 Overall Mean (all $D_4$)"), ("bottom_25_overall", "Bottom-25 Overall Mean")]:
        tbd = tb[tk]
        add(
            f"| {tlbl} | mean | {tbd['mean_worth']:.6f} | {tbd['mean_delta_kinf_pcm']:.1f} | — | "
            f"{tbd['mean_shadowing_eff_pct']:.2f}% | {tbd['mean_gt_ortho_pins']:.2f}/16 | "
            f"{tbd['mean_touching_pairs']:.2f} | {tbd['mean_nn_dist_pitch']:.3f} |"
        )
    add("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines, {OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
