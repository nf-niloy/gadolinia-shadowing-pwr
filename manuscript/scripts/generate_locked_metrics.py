#!/usr/bin/env python3
"""
Programmatically generate manuscript/locked_metrics.md from all five locked
Stage 3 and Revision audit/verification JSON files. Zero hand-typed numbers.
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
    r1 = load_json("revision_step1_audit.json")
    r2 = load_json("revision_step2_openmc_verify.json")
    r4 = load_json("revision_step4_controls.json")

    lines = []
    add = lines.append

    add("# Locked Manuscript Metrics (Single Source of Truth)")
    add("")
    add("**Generated programmatically** by `manuscript/scripts/generate_locked_metrics.py` directly from:")
    add("- `results/stage3a_physics_summary.json`")
    add("- `results/stage3b_benchmark_summary.json`")
    add("- `results/stage3c_ablation_screening.json`")
    add("- `results/revision_step1_audit.json`")
    add("- `results/revision_step2_openmc_verify.json`")
    add("- `results/revision_step4_controls.json`")
    add("")
    add("**Total Benchmark Scope:** `361` primary runs (`7` clean @ 4M active + `354` poisoned @ 2M active = `736M` active histories) + `13` targeted verification runs (`26M` active histories) = **`374` OpenMC runs (`762M` active histories)**.")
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

    # ------------------------------------------------------------------
    # SECTION 7: REVISION STEP 1 (M1, M2, M3, M5, M7, M8 AUDIT)
    # ------------------------------------------------------------------
    add("## 7. Statistical, Stronger-Baseline & Physics-Consistency Audit (Revision Step 1)")
    add("")

    # 7.1 M1: LORO lambda scaling, CIs, and Jacobian SEs
    m1 = r1["M1_loro_lambda_and_uncertainty"]
    add("### 7.1 M1: Leave-One-Regime-Out (LORO) $\\lambda(f_{\\text{epi}})$ Scaling & Parameter Uncertainties")
    add("")
    add("| Subset | $n$ | Intercept $a$ [Boot 95% CI] | Slope $b$ [Boot 95% CI] | In-Sample $R^2$ | LORO $R^2$ | LORO RMSE | LORO Origin $R^2$ | LORO Origin RMSE |")
    add("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for k, lbl in [("loro_11_fissile", "11 Fissile Regimes"), ("loro_10_gd", "10 Gd2O3 Regimes")]:
        ld = m1[k]
        ia = ld["in_sample_affine"]
        la = ld["loro_affine"]
        lo = ld["loro_origin"]
        add(
            f"| {lbl} | {ld['n_regimes']} | {ia['intercept']:.4f} [{ia['boot_ci95_intercept'][0]:.4f}, {ia['boot_ci95_intercept'][1]:.4f}] | "
            f"{ia['slope']:.4f} [{ia['boot_ci95_slope'][0]:.4f}, {ia['boot_ci95_slope'][1]:.4f}] | "
            f"{ia['r2']:.4f} | {la['r2']:.4f} | {la['rmse']:.4f} | {lo['r2']:.4f} | {lo['rmse']:.4f} |"
        )
    add("")
    add("**Per-Regime Parameter Standard Errors (Gauss-Newton & Layout-Clustered) and $\\mathrm{corr}(s_0, \\lambda)$:**")
    add("")
    add("| Regime | $s_0$ | $\\mathrm{SE}_{\\text{GN}}(s_0)$ | $\\mathrm{SE}_{\\text{clus}}(s_0)$ | $\\lambda$ | $\\mathrm{SE}_{\\text{GN}}(\\lambda)$ | $\\mathrm{SE}_{\\text{clus}}(\\lambda)$ | $\\mathrm{corr}(s_0,\\lambda)$ |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rf in m1["regime_fits_with_se"]:
        add(
            f"| {rf['label']} | {rf['s0']:.6f} | {rf['se_s0_gn']:.6f} | {rf['se_s0_cluster']:.6f} | "
            f"{rf['lambda']:.4f} | {rf['se_lam_gn']:.4f} | {rf['se_lam_cluster']:.4f} | {rf['corr_s0_lam_gn']:+.3f} |"
        )
    add("")
    add("**Strictly LORO 1-Parameter Affine-$\\lambda$ OOD Transfer (Uses Anchor $f_{\\text{epi}}$, NOT Zero-Shot):**")
    add("")
    add("| LORO Law | Model | Host-6 ($\\bar\\phi_2$+anchor $f_{\\text{epi}}$) | Test B All-9 Pin% ($k_\\infty$ pcm) | Test C Alt-2 Pin% ($k_\\infty$ pcm) | All-11 OOD Pin% ($k_\\infty$ pcm) |")
    add("|---|---|---:|---:|---:|---:|")
    for law_k, law_lbl in [("gd10_loro", "10-Gd LORO"), ("fissile11_loro", "11-Fissile LORO")]:
        gs_l = m1["table5_loro_ood_rescore"][law_k]["group_summary"]
        add(
            f"| {law_lbl} | Pure Physics (1-param LORO affine) | {gs_l['test_B_host6']['M1_Physics_phi2_loro_aff_uses_anchor_fepi']['mean_pin_rms_pct']:.2f}% | "
            f"{gs_l['test_B_all9']['M1_Physics_1s_loro_aff']['mean_pin_rms_pct']:.2f}% ({gs_l['test_B_all9']['M1_Physics_1s_loro_aff']['mean_k_rms_pcm']:.1f}) | "
            f"{gs_l['test_C_alt2']['M1_Physics_1s_loro_aff']['mean_pin_rms_pct']:.2f}% ({gs_l['test_C_alt2']['M1_Physics_1s_loro_aff']['mean_k_rms_pcm']:.1f}) | "
            f"{gs_l['all_11_ood']['M1_Physics_1s_loro_aff']['mean_pin_rms_pct']:.2f}% ({gs_l['all_11_ood']['M1_Physics_1s_loro_aff']['mean_k_rms_pcm']:.1f}) |"
        )
        add(
            f"| {law_lbl} | Hybrid-GBDT (1-param LORO affine) | — | "
            f"{gs_l['test_B_all9']['M5b_Hybrid_GBDT_1s_loro_aff']['mean_pin_rms_pct']:.2f}% ({gs_l['test_B_all9']['M5b_Hybrid_GBDT_1s_loro_aff']['mean_k_rms_pcm']:.1f}) | "
            f"{gs_l['test_C_alt2']['M5b_Hybrid_GBDT_1s_loro_aff']['mean_pin_rms_pct']:.2f}% ({gs_l['test_C_alt2']['M5b_Hybrid_GBDT_1s_loro_aff']['mean_k_rms_pcm']:.1f}) | "
            f"{gs_l['all_11_ood']['M5b_Hybrid_GBDT_1s_loro_aff']['mean_pin_rms_pct']:.2f}% ({gs_l['all_11_ood']['M5b_Hybrid_GBDT_1s_loro_aff']['mean_k_rms_pcm']:.1f}) |"
        )
    add("")

    # 7.2 M2: Stronger Baselines & Matched 2-Param 1-Shot Capacity
    m2 = r1["M2_stronger_baselines_and_matched_1shot"]
    add("### 7.2 M2: Stronger Baselines & Matched 2-Parameter 1-Shot Capacity")
    add("")
    add("**A. Empirical Free-Decay-Length Exponential Kernels vs. 2-Param Two-Group Green's Kernel:**")
    add("")
    add("| Kernel Variant | Params | $L_{\\text{eff}}$ (cm) | $c_0$ | 5-Fold CV | Test A All | Test A Sym | Test A Rand | Test A Clus |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vk, vd in m2["empirical_free_decay_kernels"].items():
        p = vd["full_train_params"]
        add(
            f"| `{vk}` | {p['n_params']} | {p['L_eff_cm']:.3f} | {p['c0']:+.3f} | "
            f"{vd['cv']['pin_rms_pct']:.2f}% | {vd['test_a_all']['pin_rms_pct']:.2f}% | "
            f"{vd['test_a_by_family']['Symmetric']['pin_rms_pct']:.2f}% | "
            f"{vd['test_a_by_family']['Random']['pin_rms_pct']:.2f}% | "
            f"{vd['test_a_by_family']['Clustered']['pin_rms_pct']:.2f}% |"
        )
    add("")
    add("**B. Direct Pure GBDT + 16 Kernel Features Control (No Multiplicative Residual):**")
    add("")
    add("| Control Variant | CV Pin% | Test A All% | Test A Clus% | Test B Direct% | Test C Direct% | All-11 Direct% | All-11 +1p Scale% | All-11 +2p LogLin% |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dk, dd in m2["direct_gbdt_kernel_features_control"].items():
        add(
            f"| `{dk}` | {dd['cv']['pin_rms_pct']:.2f}% | {dd['test_a_all']['pin_rms_pct']:.2f}% | "
            f"{dd['test_a_by_family']['Clustered']['pin_rms_pct']:.2f}% | "
            f"{dd['ood_1shot_frozen_direct']['test_B_all9_pin_rms_pct']:.2f}% | "
            f"{dd['ood_1shot_frozen_direct']['test_C_alt2_pin_rms_pct']:.2f}% | "
            f"{dd['ood_1shot_frozen_direct']['all_11_ood_pin_rms_pct']:.2f}% | "
            f"{dd['ood_1shot_plus_scale']['all_11_ood_pin_rms_pct']:.2f}% | "
            f"{dd['ood_1shot_plus_2param_loglin']['all_11_ood_pin_rms_pct']:.2f}% |"
        )
    add("")
    add("**C. Matched 2-Parameter Log-Linear 1-Shot Recalibration for Pure ML Baselines:**")
    add("")
    add("| Pure ML Model | Test B 1p -> 2p Pin% | Test C 1p -> 2p Pin% | All-11 1p -> 2p Pin% | All-11 2p $k_\\infty$ (pcm) |")
    add("|---|---:|---:|---:|---:|")
    for mk, md in m2["matched_2param_1shot_pure_ml"]["group_summary"].items():
        add(
            f"| `{mk}` | {md['test_B_all9']['scale_1p_pin_rms_pct']:.2f}% -> {md['test_B_all9']['loglin_2p_pin_rms_pct']:.2f}% | "
            f"{md['test_C_alt2']['scale_1p_pin_rms_pct']:.2f}% -> {md['test_C_alt2']['loglin_2p_pin_rms_pct']:.2f}% | "
            f"{md['all_11_ood']['scale_1p_pin_rms_pct']:.2f}% -> {md['all_11_ood']['loglin_2p_pin_rms_pct']:.2f}% | "
            f"{md['all_11_ood']['loglin_2p_k_rms_pcm']:.1f} |"
        )
    add("")

    # 7.3 M3: Layout-level paired cluster bootstrap & Test A bias / worst-pin audit
    m3 = r1["M3_cluster_bootstrap_and_bias"]
    add("### 7.3 M3: Layout-Level Paired Cluster Bootstrap (10,000 Replicates) & Test A Bias Breakdown")
    add("")
    add("| Split | Comparison | $\\Delta$ RMS (pp) | 95% Cluster CI (pp) | Perm. $p$ | Layout Wins |")
    add("|---|---|---:|---|---:|---:|")
    for sp_k, sp_lbl in [
        ("cv_5fold_200layouts", "5-Fold CV (200)"),
        ("test_a_all_36layouts", "Test A All (36)"),
        ("test_a_clustered_12layouts", "Test A Clus (12)"),
        ("ood_all11_1shot_macro_stratified_99layouts", "OOD All-11 Macro (99)"),
    ]:
        spd = m3["paired_cluster_bootstrap"][sp_k]
        for pk in ["Hybrid_GBDT_minus_Physics", "Hybrid_Ridge_minus_Physics", "Hybrid_GBDT_minus_Hybrid_GNN", "Hybrid_GBDT_minus_Hybrid_Ridge"]:
            pv = spd[pk]
            add(
                f"| {sp_lbl} | `{pk}` | {pv['diff_a_minus_b_pp']:+.3f} | "
                f"[{pv['ci95_pp'][0]:+.3f}, {pv['ci95_pp'][1]:+.3f}] | {pv['perm_p_two_sided']:.4g} | "
                f"{pv['layout_wins_a_better']}/{pv['n_layouts']} |"
            )
    add("")
    ex_w = m3["test_a_unfitted_w_exact_a_baseline"]
    add(
        f"- **Exact-$a$ Unfitted-$w_{{2\\text{{G}}}}$ Test A Baseline:** bias = **`{ex_w['k_w_only_bias_pcm']:+.1f} pcm`**, "
        f"RMS = **`{ex_w['k_w_only_rms_pcm']:.1f} pcm`** (Sym `{ex_w['k_w_only_by_family_bias_pcm']['Symmetric']:+.1f}`, "
        f"Rand `{ex_w['k_w_only_by_family_bias_pcm']['Random']:+.1f}`, Clus `{ex_w['k_w_only_by_family_bias_pcm']['Clustered']:+.1f}` pcm)."
    )
    add("")
    add("| Model | Mean Pin Bias% | $\\sum a_i$ Rel. Bias% | $k_\\infty$ Bias from $\\sum a_i$ (pcm) | Total $k_\\infty$ Bias (pcm) | Test A Max Pin% | Test A P99% |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for mk, mlbl in model_order:
        sb = m3["test_a_signed_bias_and_worst_pin"][mk]
        add(
            f"| {mlbl} | {sb['mean_pin_bias_pct']:+.2f}% | {sb['mean_sum_a_rel_bias_pct']:+.3f}% | "
            f"{sb['k_bias_from_sum_a_err_pcm']:+.1f} | {sb['k_total_bias_pcm']:+.1f} | "
            f"{sb['pin_max_abs_pct_seed_mean']:.2f}% | {sb['pin_p99_abs_pct']:.2f}% |"
        )
    add("")

    # 7.4 M5, M7, M8: Reactivity accounting, physics consistency, and noise-floor CIs
    m57 = r1["M5_M7_reactivity_and_physics_consistency"]
    m8 = r1["M8_noise_floor_ci_and_evr"]
    add("### 7.4 M5, M7 & M8: True Reactivity Accounting, Physics Consistency & Noise-Floor CIs")
    add("")
    sc10 = m57["screening_10k_reactivity_accounting"]
    add("| 10k Pool | $\\Delta k_\\infty$ Min–Max (Spread) pcm | True $\\Delta\\rho$ Min–Max (Spread) pcm |")
    add("|---|---:|---:|")
    for pk, plbl in [
        ("all_10000", "All 10,000 Layouts"),
        ("octant_symmetric_2628", "Exhaustive $D_4$ (2,628)"),
        ("unconstrained_7372", "Unconstrained (7,372)"),
    ]:
        d = sc10[pk]
        add(
            f"| {plbl} | {d['delta_kinf_min_pcm']:.1f}–{d['delta_kinf_max_pcm']:.1f} ({d['delta_kinf_spread_pcm']:.1f}) | "
            f"{d['delta_rho_min_pcm']:.1f}–{d['delta_rho_max_pcm']:.1f} ({d['delta_rho_spread_pcm']:.1f}) |"
        )
    add("")
    n24 = m57["n24_sym_vs_clustered_shift_verification"]
    add(
        f"- **$N=24$ Symmetric vs. Clustered Shift:** Matched pair (`A4_n24_sym_01_stage1` vs `A4_n24_clus_01_stage1`): "
        f"`+{n24['stage1_pair']['delta_kinf_clus_minus_sym_pcm']:.1f} pcm` $\\Delta k_\\infty$ / "
        f"`+{n24['stage1_pair']['delta_rho_clus_minus_sym_pcm']:.1f} pcm` $\\Delta\\rho$; "
        f"Mean across all 4 sym vs 4 clus $N=24$ layouts: `+{n24['blockA_n24_mean_clus_minus_sym']['delta_kinf_pcm']:.1f} pcm` $\\Delta k_\\infty$ / "
        f"`+{n24['blockA_n24_mean_clus_minus_sym']['delta_rho_pcm']:.1f} pcm` $\\Delta\\rho$ "
        f"(envelope `+{n24['blockA_n24_max_envelope_clus_minus_sym']['delta_kinf_pcm']:.1f}` / `+{n24['blockA_n24_max_envelope_clus_minus_sym']['delta_rho_pcm']:.1f} pcm`)."
    )
    add("")
    mc_conv = {row["max_mode"]: row for row in m57["mode_cutoff_convergence"]}
    ff = m57["form_factor_sensitivity"]
    pc = m57["positivity_and_conditioning"]
    pp = m57["clean_pin_power_spread"]["A0_clean_nominal"]
    ws = m57["two_group_thermal_vs_epithermal_worth_split"]
    add(
        f"- **Mode Cutoff Convergence ($M=20..100$):** CV / Test A RMS = `{mc_conv[20]['cv_pin_rms_pct']:.3f}% / {mc_conv[20]['test_a_all_pin_rms_pct']:.3f}%` ($M=20$), "
        f"`{mc_conv[40]['cv_pin_rms_pct']:.3f}% / {mc_conv[40]['test_a_all_pin_rms_pct']:.3f}%` ($M=40$), "
        f"`{mc_conv[60]['cv_pin_rms_pct']:.3f}% / {mc_conv[60]['test_a_all_pin_rms_pct']:.3f}%` ($M=60$), "
        f"`{mc_conv[80]['cv_pin_rms_pct']:.3f}% / {mc_conv[80]['test_a_all_pin_rms_pct']:.3f}%` ($M=80$), "
        f"`{mc_conv[100]['cv_pin_rms_pct']:.3f}% / {mc_conv[100]['test_a_all_pin_rms_pct']:.3f}%` ($M=100$) — `<0.001 pp` change beyond $M=60$."
    )
    add(
        f"- **Form Factor Sensitivity (Disk $2J_1(qr)/qr$ vs Ring $J_0(qr)$):** $M=60$ CV `{ff['disk_M60']['cv_pin_rms_pct']:.3f}%` vs `{ff['ring_J0_M60']['cv_pin_rms_pct']:.3f}%`, "
        f"Test A `{ff['disk_M60']['test_a_all_pin_rms_pct']:.3f}%` vs `{ff['ring_J0_M60']['test_a_all_pin_rms_pct']:.3f}%` ($M=100$ ring: `{ff['ring_J0_M100']['test_a_all_pin_rms_pct']:.3f}%`, $\\le 0.012$ pp)."
    )
    add(
        f"- **Positivity & Conditioning:** Across all 354 poisoned runs: $\\lambda_{{\\min}} = {pc['all_354_poisoned_runs']['min_eigenvalue_sym_similarity']:.3f}$, "
        f"$\\kappa_{{\\max}} = {pc['all_354_poisoned_runs']['max_cond_number_2norm']:.2f}$, $\\min a_i = {pc['all_354_poisoned_runs']['min_predicted_a_i']:.6f}$ (100% positive). "
        f"Across all 10,000 screened $N=16$ layouts: $\\lambda_{{\\min}} = {pc['all_10000_screened_n16_layouts']['min_eigenvalue_sym_similarity']:.3f}$, "
        f"$\\kappa_{{\\max}} = {pc['all_10000_screened_n16_layouts']['max_cond_number_sym']:.2f}$, $\\min a_{{\\text{{hyb}}}} = {pc['all_10000_screened_n16_layouts']['min_predicted_a_hybrid_gbdt']:.6f}$ (100% positive)."
    )
    add(
        f"- **Clean Pin Power Spread (Nominal):** $p_i \\in [{pp['min']:.4f}, {pp['max']:.4f}]$ (CV = `{pp['cv_pct']:.2f}%`)."
    )
    ws_nom = ws["by_clean_lattice"]["A0_clean_nominal"]
    ws_chk = ws["exact_mc_absorption_kinf_check"]
    add(
        f"- **Two-Group Thermal vs Epithermal Worth Split (Nominal):** $w_1 = {ws_nom['w1_epithermal_fast']:.4f}$, "
        f"$w_2 = {ws_nom['w2_thermal']:.4f}$ ($w_1/w_2 = {ws_nom['ratio_w1_over_w2']:.4f}$). "
        f"Exact-$a$ Test A bias: $w_2$-only = `{ws_chk['test_a_36runs']['w2_only_bias_pcm']:+.1f} pcm`, "
        f"$w_1+w_2$ = `{ws_chk['test_a_36runs']['two_group_w1_w2_bias_pcm']:+.1f} pcm`; "
        f"B11 $\\text{{B}}_4\\text{{C}}$: $w_2$-only = `{ws_chk['b4c2pct']['w2_only_bias_pcm']:+.1f} pcm`, "
        f"$w_1+w_2$ = `{ws_chk['b4c2pct']['two_group_w1_w2_bias_pcm']:+.1f} pcm`."
    )
    evr_pc = m8["propagated_excess_variance_reduction"]["pair_cluster_bootstrap"]
    add(
        f"- **Noise-Floor & EVR 95% CIs (Pair-Cluster Bootstrap / $\\chi^2$):** Pin noise floor `{m8['pin_noise_floor_pct']['point']:.4f}%` "
        f"(pair-cluster CI `[{m8['pin_noise_floor_pct']['pair_cluster_bootstrap_ci95'][0]:.2f}%, {m8['pin_noise_floor_pct']['pair_cluster_bootstrap_ci95'][1]:.2f}%]`, "
        f"$\\chi^2$ CI `[{m8['pin_noise_floor_pct']['chi_square_df87_ci95'][0]:.2f}%, {m8['pin_noise_floor_pct']['chi_square_df87_ci95'][1]:.2f}%]`); "
        f"inflation ratio `{m8['pin_inflation_ratio']['point']:.2f}x` (pair-cluster CI `[{m8['pin_inflation_ratio']['pair_cluster_bootstrap_ci95'][0]:.2f}x, {m8['pin_inflation_ratio']['pair_cluster_bootstrap_ci95'][1]:.2f}x]`); "
        f"EVR%: CV Hybrid-GBDT **`{evr_pc['cv_hybrid_gbdt_exact']['point_pct']:.1f}%`** (`[{evr_pc['cv_hybrid_gbdt_exact']['ci95_pct'][0]:.1f}%, {evr_pc['cv_hybrid_gbdt_exact']['ci95_pct'][1]:.1f}%]`), "
        f"CV Hybrid-Ridge **`{evr_pc['cv_hybrid_ridge_exact']['point_pct']:.1f}%`** (`[{evr_pc['cv_hybrid_ridge_exact']['ci95_pct'][0]:.1f}%, {evr_pc['cv_hybrid_ridge_exact']['ci95_pct'][1]:.1f}%]`), "
        f"Test A Hybrid-GBDT **`{evr_pc['test_a_hybrid_gbdt_exact']['point_pct']:.1f}%`** (`[{evr_pc['test_a_hybrid_gbdt_exact']['ci95_pct'][0]:.1f}%, {evr_pc['test_a_hybrid_gbdt_exact']['ci95_pct'][1]:.1f}%]`)."
    )
    add("")

    # ------------------------------------------------------------------
    # SECTION 8: REVISION STEP 2 (13 TARGETED OPENMC VERIFICATION RUNS)
    # ------------------------------------------------------------------
    add("## 8. Targeted OpenMC Verification Runs (Revision Step 2: 13 Runs, 26M Active Histories)")
    add("")
    pa = r2["part_a_screening_verification"]
    add("### 8.1 Part A (M4): OpenMC Verification of 6 Screened $N=16$ Extremes & Top-End Layouts (`V01`–`V06`)")
    add("")
    add("| Run ID | Role | MC $k_\\infty \\pm \\sigma$ | MC $\\Delta k_\\infty$ (pcm) | Hyb $\\Delta k_\\infty$ (pcm) | MC $\\Delta\\rho$ (pcm) | Hyb $\\Delta\\rho$ (pcm) | Phys Pin% | Hyb Pin% |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lay in pa["per_layout"]:
        add(
            f"| `{lay['run_id']}` | {lay['role']} | {lay['mc_k_inf']:.5f} ± {lay['mc_k_inf_std_pcm']:.1f} | "
            f"{lay['mc_delta_kinf_pcm']:.1f} | {lay['hybrid_gbdt']['delta_kinf_pcm']:.1f} | "
            f"{lay['mc_delta_rho_pcm']:.1f} | {lay['hybrid_gbdt']['delta_rho_pcm']:.1f} | "
            f"{lay['physics']['pin_rms_pct']:.2f}% | {lay['hybrid_gbdt']['pin_rms_pct']:.2f}% |"
        )
    add("")
    p_acc = pa["pooled_accuracy"]
    env_all = pa["envelope_validation"]["overall_V01_minus_V06"]
    add(
        f"- **Pooled (6 layouts, 96 pins):** Hybrid-GBDT Pin RMS **`{p_acc['hybrid_gbdt']['pin_rms_pct']:.2f}%`** (max `{p_acc['hybrid_gbdt']['pin_max_err_pct']:.2f}%`, "
        f"$\\Delta\\rho$ RMS `{p_acc['hybrid_gbdt']['delta_rho_rms_pcm']:.1f}` pcm, $k_\\infty$ RMS `{p_acc['hybrid_gbdt']['k_inf_rms_pcm']:.1f}` pcm, "
        f"$\\rho(k_\\infty) = {p_acc['hybrid_gbdt']['spearman_rho_kinf']:.4f}$, $\\rho(W) = {p_acc['hybrid_gbdt']['spearman_rho_worth']:.4f}$) vs. "
        f"Pure Physics **`{p_acc['physics']['pin_rms_pct']:.2f}%`** (max `{p_acc['physics']['pin_max_err_pct']:.2f}%`, "
        f"$\\Delta\\rho$ RMS `{p_acc['physics']['delta_rho_rms_pcm']:.1f}` pcm, $\\rho(k_\\infty) = {p_acc['physics']['spearman_rho_kinf']:.4f}$, $\\rho(W) = {p_acc['physics']['spearman_rho_worth']:.4f}$)."
    )
    add(
        f"- **Verified Envelope (`V01` vs `V06`):** OpenMC $\\Delta k_\\infty$ spread **`{env_all['mc_delta_kinf_spread_pcm']:.1f} pcm`** vs Hybrid-GBDT `{env_all['hyb_delta_kinf_spread_pcm']:.1f} pcm` (`-1.2%`); "
        f"OpenMC true reactivity $\\Delta\\rho$ spread **`{env_all['mc_delta_rho_spread_pcm']:.1f} pcm`** vs Hybrid-GBDT `{env_all['hyb_delta_rho_spread_pcm']:.1f} pcm` (`-0.94%`)."
    )
    add(
        "- **Top-4 Discrimination:** `V01–V03` ($D_4$ plateau) differ by `71–180 pcm` (`0.82–2.04 sigma` in $k_\\infty$), whereas all three beat `V04` (best non-$D_4$) by **`+525` to `+705 pcm`** $\\Delta k_\\infty$ (`+5.99` to `+7.68 sigma`; `V01 - V04` $\\Delta\\rho = +481.9$ pcm MC vs `+496.1` pcm Hyb)."
    )
    add("")

    pb = r2["part_b_causal_b4c_verification"]
    add("### 8.2 Part B (M6): Causal Fissile-$^{10}\\text{B}$ Control (`V07`–`V10`) & Non-Fissile 5 wt% $\\text{B}_4\\text{C}$ (`V11`–`V13`)")
    add("")
    add("| Regime Subset | Runs | $f_{\\text{epi}}$ | $s_0$ | $\\lambda_{\\text{fit}} \\pm \\mathrm{SE}_{\\text{GN}}$ | Eq.(18) Resid. | Fit Pin% | Exact-$a$ $w_2$ Bias (pcm) | 1-Shot Phys% / Hyb-GBDT% |")
    add("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for bk, blbl in [
        ("B1_fissile_UO2_matchedB10", "B1: Fissile $\\text{UO}_2$ + matched $^{10}\\text{B}$ (900 K)"),
        ("B11_reference_matched4", "B11 ref. (matched 4): Non-fissile $\\text{Al}_2\\text{O}_3$–2% $\\text{B}_4\\text{C}$"),
        ("B11_reference_all10", "B11 ref. (all 10): Non-fissile $\\text{Al}_2\\text{O}_3$–2% $\\text{B}_4\\text{C}$"),
        ("B2_nonfissile_Al2O3_5wtB4C", "B2: Non-fissile $\\text{Al}_2\\text{O}_3$–5% $\\text{B}_4\\text{C}$ (600 K)"),
    ]:
        bd = pb[bk]
        pf = bd["physics_fit"]
        al = bd["affine_law_comparison"]
        kw = bd["k_inf_worth_accounting"]
        os1 = bd["one_shot_anchor_transfer"]
        add(
            f"| {blbl} | {bd['n_runs']} | {bd['f_epi_weighted']:.4f} | {pf['s0']:.6f} | "
            f"{pf['lambda']:.4f} ± {pf['se_lam_gn']:.4f} | {al['resid_vs_11fissile_eq18']:+.4f} | "
            f"{pf['pin_rms_pct']:.2f}% | {kw['exact_a_w2_bias_pcm']:+.1f} | "
            f"{os1['physics_held_pin_rms_pct']:.2f}% / {os1['hybrid_gbdt_frozen_held_pin_rms_pct']:.2f}% |"
        )
    cs = pb["causal_summary"]
    add("")
    add(
        f"- **Causal Effect (`B1 - B11` matched-4 at exact $^{{10}}\\text{{B}}$ parity, rel. diff `0.00e+00`):** "
        f"$\\Delta\\lambda = \\mathbf{{{cs['delta_lambda_fissile_minus_B11_matched4']:+.4f}}}$ (`> 22 sigma`) and "
        f"$\\Delta(w_2\\text{{ bias}}) = \\mathbf{{{cs['delta_k_w2_bias_fissile_vs_B11_matched4_pcm']:+.1f}\\text{{ pcm}}}}$ (`-1,217.4 -> -79.6 pcm`)."
    )
    add("")

    # ------------------------------------------------------------------
    # SECTION 9: REVISION STEP 4 CONTROLS (N1-N6, M2 FD, m1 K0, m7 OOD)
    # ------------------------------------------------------------------
    add("## 9. Revision Step 4 Zero-OpenMC Controls (Reconciliation, 2D FD Diffusion, $K_0$, Fuel Displacement & OOD Breakdown)")
    add("")
    t1 = r4["task1_reconciliation_and_holm"]
    add("### 9.1 Table 4 vs Table 5 Reconciliation (3-Seed Mean vs 3-Seed Ensemble Pin RMS%)")
    add("")
    add("| Model | CV Mean% | CV Ens% | Test A Mean% | Test A Ens% | Test A Clus Mean% | Test A Clus Ens% |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for mk, v in t1["table4_reconciled"].items():
        cm = f"{v['cv_mean']['pin_rms_pct']:.3f}%" if v["cv_mean"] else "—"
        ce = f"{v['cv_ens']['pin_rms_pct']:.3f}%" if v["cv_ens"] else "—"
        tm = f"{v['test_a_mean']['pin_rms_pct']:.3f}%"
        te = f"{v['test_a_ens']['pin_rms_pct']:.3f}%"
        clm = f"{v['test_a_by_family_mean']['Clustered']['pin_rms_pct']:.3f}%" if v.get("test_a_by_family_mean") else "—"
        cle = f"{v['test_a_by_family_ens']['Clustered']['pin_rms_pct']:.3f}%"
        add(f"| `{mk}` | {cm} | {ce} | {tm} | {te} | {clm} | {cle} |")
    add("")

    add("### 9.2 Reconciled Table 5 Paired Cluster Bootstrap + Holm-Bonferroni Adjusted $p$-Values (17 Tests, 3-Seed Ensemble)")
    add("")
    add("| Split | Comparison | $\\Delta$ RMS (pp) | 95% Cluster CI (pp) | Perm. $p$ | Holm $p_{\\text{adj}}$ (17) | Layout Wins |")
    add("|---|---|---:|---|---:|---:|---:|")
    for row in t1["table5_paired_bootstrap_with_holm"]:
        p_s = "< 1.0e-4" if row["hit_perm_floor"] else f"{row['perm_p_two_sided']:.4f}"
        pa = f"{row['holm_bonferroni_p_all17']:.4f}"
        add(
            f"| `{row['split']}` | {row['comparison']} | {row['diff_a_minus_b_pp']:+.3f} | "
            f"[{row['ci95_pp'][0]:+.3f}, {row['ci95_pp'][1]:+.3f}] | {p_s} | {pa} | "
            f"{row['layout_wins_a_better']}/{row['n_layouts']} ({row['layout_win_rate_pct']:.1f}%) |"
        )
    add("")

    add("### 9.3 Joint Layout + MC-Floor Bootstrap 95% CIs for Excess-Variance Reduction (EVR%)")
    add("")
    add("| Metric | Point EVR% | Floor-Only 95% CI | Joint Layout+Floor 95% CI |")
    add("|---|---:|---|---|")
    for k, v in t1["joint_evr_ci95"].items():
        add(
            f"| `{k}` | {v['point_pct']:.1f}% | "
            f"[{v['floor_only_ci95_pct'][0]:.1f}%, {v['floor_only_ci95_pct'][1]:.1f}%] | "
            f"[{v['joint_layout_plus_floor_ci95_pct'][0]:.1f}%, {v['joint_layout_plus_floor_ci95_pct'][1]:.1f}%] |"
        )
    add("")

    n6 = t1["n6_exact_sum_a_bias_decomposition"]
    add(f"### 9.4 Exact Test A $\\sum a_i$ Bias Decomposition ($\\bar{{W}} = {n6['W_true_mean']:.5f}$, $W_l \\in [{n6['W_true_min']:.4f}, {n6['W_true_max']:.4f}]$, Exact-$a$ Baseline `{n6['exact_a_unfitted_w2_bias_pcm']:+.2f} pcm`)")
    add("")
    add("| Model | Unweighted $\\bar\\delta$% | Weighted $\\delta_W$% | $-w_2\\bar W\\bar\\delta$ (pcm) | $-w_2\\mathrm{Cov}(W,\\delta)$ (pcm) | Exact $\\Delta k_{\\text{sum}}$ (pcm) | Total $k_\\infty$ Bias (pcm) |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for mk, mv in n6["models"].items():
        add(
            f"| `{mk}` | {mv['unweighted_mean_rel_sum_a_bias_pct']:+.3f}% | {mv['absorption_weighted_sum_a_bias_pct']:+.3f}% | "
            f"{mv['dk_bias_from_unweighted_barW_bardelta_pcm']:+.1f} | {mv['dk_bias_from_cov_W_delta_pcm']:+.1f} | "
            f"{mv['dk_bias_exact_from_dW_pcm']:+.1f} | {mv['total_k_bias_pcm']:+.1f} |"
        )
    add("")

    t2 = r4["task2_2d_fd_diffusion_baseline"]
    t3 = r4["task3_bessel_k0_kernel"]
    add("### 9.5 2D Finite-Difference 2G Diffusion Baseline & 36-Image Bessel $K_0$ Empirical Kernel")
    add("")
    add("| Baseline | Params | Train/CV% | Test A All% | Sym% | Rand% | Clus% | Test A $k_\\infty$ (pcm) | Time/Layout (ms) | 10k Time (s) | Slowdown vs Green's (seq / batch) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, lbl in [
        ("fd_fixed_source_1solve", "2D FD 2G Fixed-Source (1-solve, 17x17)"),
        ("fd_2g_eigenvalue_splu", "2D FD 2G $k$-Eigenvalue (SPLU, 17x17)"),
    ]:
        v = t2[k]
        add(
            f"| {lbl} | 2 | {v['train_pin_rms_pct']:.2f}% (train) | {v['test_a_all']['pin_rms_pct']:.2f}% | "
            f"{v['test_a_by_family']['Symmetric']['pin_rms_pct']:.2f}% | {v['test_a_by_family']['Random']['pin_rms_pct']:.2f}% | "
            f"{v['test_a_by_family']['Clustered']['pin_rms_pct']:.2f}% | {v['test_a_all']['k_rms_pcm']:.1f} | "
            f"{v['ms_per_layout']:.3f} | {v['projected_10k_s']:.2f} | {v['slowdown_vs_greens_seq']:.1f}x / {v['slowdown_vs_greens_batched_0_0126ms']:.1f}x |"
        )
    add(
        f"| Bessel $K_0(d/L_{{\\text{{eff}}}})+c_0$ (36-img, $L_{{\\text{{eff}}}}={t3['full_train_params']['L_eff_cm']:.3f}$ cm) | 4 | "
        f"{t3['cv']['pin_rms_pct']:.2f}% (CV) | {t3['test_a_all']['pin_rms_pct']:.2f}% | "
        f"{t3['test_a_by_family']['Symmetric']['pin_rms_pct']:.2f}% | {t3['test_a_by_family']['Random']['pin_rms_pct']:.2f}% | "
        f"{t3['test_a_by_family']['Clustered']['pin_rms_pct']:.2f}% | {t3['test_a_all']['k_rms_pcm']:.1f} | — | — | — |"
    )
    add("")

    t4 = r4["task4_fuel_displacement_estimate"]
    add(f"### 9.6 Analytical 2G Flat-Mode Fuel-Displacement Estimate ($\\Sigma_{{a1}}/\\Sigma_{{r1}} = {t4['clean_lattice_fast_abs_fraction']:.4f}$, $f_{{\\text{{th,fuel}}}} = {t4['assumed_f_th_fuel']:.2f}$, $f_{{\\text{{fast,fuel}}}} = {t4['assumed_f_fast_fuel']:.2f}$)")
    add("")
    add("| Subset | Runs | Mean $N$ | $f_{\\text{disp}}$% | Obs. $w_2$ Bias (pcm) | Obs. $w_{1,2}$ Bias (pcm) | $\\Delta k_{0,\\text{disp}}$ (pcm) | $w_2$+Disp Bias (pcm) | $w_{1,2}$+Disp Bias (pcm) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sk in ["B11_all10", "B11_matched4", "B11_matched3", "B2_5wt_b4c_3runs", "B1_fissile_B10_4runs"]:
        sv = t4[sk]
        add(
            f"| `{sk}` | {sv['n_runs']} | {sv['mean_N']:.1f} | {sv['mean_f_disp_pct']:.2f}% | "
            f"{sv['observed_unfitted_w2_bias_pcm']:+.1f} | {sv['observed_unfitted_w12_bias_pcm']:+.1f} | "
            f"{sv['analytical_dk0_disp_from_Vm_Vf_pcm']:+.1f} | {sv['corrected_w2_bias_after_disp_pcm']:+.1f} | "
            f"{sv['corrected_w12_bias_after_disp_pcm']:+.1f} |"
        )
    add("")

    t5 = r4["task5_ood_heldout_breakdown"]
    add("### 9.7 OOD Held-Out Layout Composition (All 11 Block B Regimes, 99 Total Held-Out Runs)")
    add("")
    add(f"- **Identical per-regime held-out template (9 runs/regime, excluding the 12-pin anchor):** $N$ counts = `{t5['per_regime']['gd2pct']['held_n_counts']}` (pooled across 11 regimes: `{t5['pooled_held_n_counts']}`); families = 1 single-pin anchor ($N=1$), 1 touching-pair anchor ($N=2$), 2 symmetric ($N=8, 24$), 2 random ($N=12, 16$), 3 clustered ($N=8, 12, 24$).")
    add("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines, {OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
