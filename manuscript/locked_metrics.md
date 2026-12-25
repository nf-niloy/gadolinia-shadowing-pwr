# Locked Manuscript Metrics (Single Source of Truth)

**Generated programmatically** by `manuscript/scripts/generate_locked_metrics.py` directly from:
- `results/stage3a_physics_summary.json`
- `results/stage3b_benchmark_summary.json`
- `results/stage3c_ablation_screening.json`

Every quantitative value in `manuscript/main.tex` must trace verbatim to a table below.

## 1. Dataset Audit & Clean-Lattice Two-Group Constants (Stage 3A)

| Property | Locked Value |
|---|---|
| Manifest SHA-256 | `24337761ae6eeb0f546bcad16e2106d0b882868cb008bd4fee16b707a692a26d` |
| Expected / Verified Runs | `361 / 361` (`audit_passed = True`) |
| Clean Runs / Poisoned Runs | `7` / `354` |
| Total Absorber Pins | `3496` |
| Errors / Warnings | `0` / `0` |
| Split Counts | `clean`=1, `train_cv`=200, `test_extrap_A`=36, `noise_dup`=8, `test_cond_B`=90, `clean_cond_B`=6, `test_absorber_C`=20 |
| $k_\infty$ Range | `1.00723` – `1.41953` |
| $f_{\text{epi}}$ Range | `0.0545` – `0.3010` |
| Total New OpenMC Wall Time | `15.895 h` |
| Median OpenMC Speed | `16888.4 hist/s` |

### 1.1 Seven Clean-Lattice Two-Group Constants (`0.625 eV` Cutoff, $(n,2n)$-Reduced)

| Run ID | Condition | $k_{\infty,\text{MC}}$ | $\sigma_k$ (pcm) | $k_{\infty,2\text{G}}$ | $\Delta k$ (pcm) | $w_{2\text{G}}$ | $H_{00}$ | $D_1$ (cm) | $D_2$ (cm) | $L_1$ (cm) | $L_2$ (cm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_clean_nominal` | `nominal_hfp` | 1.40779 | 46.3 | 1.40710 | -69.30 | 1.7770 | 1.6306 | 1.1049 | 0.3602 | 6.407 | 1.863 |
| `B04_boron600_clean` | `boron600` | 1.34109 | 45.6 | 1.34028 | -80.70 | 1.6806 | 1.6430 | 1.1049 | 0.3611 | 6.408 | 1.820 |
| `B05_boron1200_clean` | `boron1200` | 1.28129 | 44.9 | 1.28078 | -50.90 | 1.5943 | 1.6539 | 1.1057 | 0.3611 | 6.412 | 1.779 |
| `B06_rho045_clean` | `rho045` | 1.31045 | 42.7 | 1.31093 | +48.10 | 1.8043 | 2.0287 | 1.3674 | 0.5271 | 8.489 | 2.337 |
| `B07_rho065_clean` | `rho065` | 1.39112 | 40.9 | 1.39132 | +20.00 | 1.7837 | 1.6914 | 1.1564 | 0.3886 | 6.788 | 1.947 |
| `B08_rho076_clean` | `rho076` | 1.41953 | 50.3 | 1.41984 | +31.50 | 1.7714 | 1.5868 | 1.0658 | 0.3395 | 6.125 | 1.798 |
| `B09_enr3pct_clean` | `enr3pct` | 1.33357 | 52.0 | 1.33324 | -33.70 | 1.6737 | 1.5413 | 1.1040 | 0.3622 | 6.435 | 2.132 |

## 2. True Monte Carlo Noise Floor (`A5_noise_dups`, Duplicate-Seed Pairs)

- **Pairs / Paired Pins:** `8` pairs, `87` pins
- **Pooled Single-Run Real Pin RMS%:** **`1.1602%`** vs OpenMC Reported `0.9887%` (**`1.1735x`** real/apparent variance inflation)
- **Pooled Single-Run Real $k_\infty$ RMS:** **`42.77 pcm`** vs OpenMC Reported `65.36 pcm` (`0.6544x` ratio; median $|\Delta k_\infty| = 50.39$ pcm, max `117.83 pcm`)

| $N$ | Original Run | Duplicate Run | Real Pin RMS% | Reported Pin RMS% | Inflation | $\Delta k_\infty$ (pcm) | Implied $1\sigma_k$ (pcm) | Reported $1\sigma_k$ (pcm) | $|z_k|$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `A1_n01_04_single_interior_non_gt_1` | `A5_dup_n01_A1_n01_04_single_interior_non_gt_1` | 1.193% | 0.889% | 1.34x | +58.9 | 41.6 | 61.9 | 0.67 |
| 2 | `A2_n02_01_pair_dist_sweep` | `A5_dup_n02_A2_n02_01_pair_dist_sweep` | 0.697% | 0.919% | 0.76x | -117.8 | 83.3 | 64.1 | 1.30 |
| 4 | `A3_n04_clus_01` | `A5_dup_n04_A3_n04_clus_01` | 0.761% | 1.014% | 0.75x | +15.5 | 10.9 | 67.8 | 0.16 |
| 8 | `A3_n08_rand_01` | `A5_dup_n08_A3_n08_rand_01` | 1.283% | 0.927% | 1.38x | +0.2 | 0.2 | 60.0 | 0.00 |
| 12 | `A3_n12_rand_01_stage1_gd12` | `A5_dup_n12_A3_n12_rand_01_stage1_gd12` | 0.968% | 0.926% | 1.04x | -46.3 | 32.7 | 64.6 | 0.51 |
| 16 | `A4_n16_clus_01` | `A5_dup_n16_A4_n16_clus_01` | 1.453% | 1.163% | 1.25x | +54.5 | 38.5 | 69.7 | 0.55 |
| 20 | `A4_n20_rand_03` | `A5_dup_n20_A4_n20_rand_03` | 1.291% | 0.971% | 1.33x | +68.2 | 48.2 | 69.2 | 0.70 |
| 24 | `A4_n24_sym_01_stage1` | `A5_dup_n24_A4_n24_sym_01_stage1` | 0.932% | 0.930% | 1.00x | -43.8 | 31.0 | 65.0 | 0.48 |

## 3. Twelve-Regime Two-Group Shadowing Fits & $\lambda(f_{\text{epi}})$ Scaling (Stage 3A)

- **Nominal Overfitting Check:** `train_cv` (200 runs): $s_0 = 0.007250$, $\lambda = 0.70967$ (train `1.9077%`, Test A `2.1761%`) vs All Block A (236 runs): $s_0 = 0.007246$, $\lambda = 0.71132$ (all `2.0014%`).

| Regime | Runs | Pins | $f_{\text{epi}}$ | $(1-f_{\text{epi}})^2$ | $s_0$ | $\lambda_{\text{fit}}$ | Fit RMS% | $\lambda=1$ RMS% | Indep RMS% | vs $\lambda=1$ | $k_\infty$ RMS (pcm) | $k_\infty$ Bias (pcm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal HFP (8% Gd) | 200 | 1380 | 0.1494 | 0.7236 | 0.007250 | 0.7097 | 1.91% | 8.11% | 28.34% | 4.25x | 98.2 | -47.7 |
| B01: 2 wt% Gd2O3 | 10 | 119 | 0.0617 | 0.8803 | 0.005509 | 0.8369 | 2.10% | 4.01% | 20.06% | 1.91x | 133.9 | +73.8 |
| B02: 4 wt% Gd2O3 | 10 | 119 | 0.0994 | 0.8111 | 0.006314 | 0.7554 | 1.85% | 6.68% | 26.14% | 3.60x | 108.5 | +76.5 |
| B03: 12 wt% Gd2O3 | 10 | 119 | 0.1934 | 0.6506 | 0.007804 | 0.6701 | 1.78% | 10.02% | 25.00% | 5.62x | 303.4 | -217.0 |
| B04: 600 ppm B | 10 | 119 | 0.1611 | 0.7037 | 0.006855 | 0.6979 | 1.68% | 8.30% | 22.58% | 4.94x | 113.8 | +68.0 |
| B05: 1200 ppm B | 10 | 119 | 0.1668 | 0.6941 | 0.006579 | 0.7218 | 1.89% | 7.66% | 23.96% | 4.06x | 258.7 | +240.4 |
| B06: H2O 0.45 g/cm3 | 10 | 119 | 0.2197 | 0.6089 | 0.006689 | 0.6535 | 1.84% | 8.88% | 19.05% | 4.82x | 364.8 | -299.8 |
| B07: H2O 0.65 g/cm3 | 10 | 119 | 0.1627 | 0.7011 | 0.007153 | 0.6919 | 1.64% | 7.52% | 19.23% | 4.58x | 191.9 | -135.0 |
| B08: H2O 0.76 g/cm3 | 10 | 119 | 0.1465 | 0.7284 | 0.007275 | 0.7146 | 1.94% | 8.59% | 26.98% | 4.42x | 92.6 | -39.6 |
| B09: 3.0 wt% U-235 | 10 | 119 | 0.1309 | 0.7553 | 0.009576 | 0.7863 | 2.22% | 7.54% | 32.75% | 3.39x | 140.9 | +11.4 |
| B10: 6 wt% Er2O3 | 10 | 119 | 0.2640 | 0.5417 | 0.002619 | 0.6350 | 1.71% | 5.76% | 12.32% | 3.37x | 224.4 | -191.7 |
| B11: 2 wt% B4C (Al2O3) | 10 | 119 | 0.2276 | 0.5966 | 0.005806 | 0.4369 | 1.48% | 12.72% | 11.73% | 8.61x | 1085.0 | -903.4 |

### 3.1 Epithermal Coupling Scaling Law Fits ($\lambda$ vs $(1 - f_{\text{epi}})^2$)

| Regime Subset | $n$ | Through-Origin $c$ | Origin $R^2$ | Origin RMSE | Blueprint ($c=0.93$) $R^2$ | Affine Intercept $a$ | Affine Slope $b$ | Affine $R^2$ | Affine RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All 12 Regimes | 12 | 0.9872 | 0.5960 | 0.0597 | 0.4114 | 0.1135 | 0.8275 | 0.6194 | 0.0580 |
| 10 Gd2O3 Regimes | 10 | 0.9941 | 0.6582 | 0.0307 | -0.1359 | 0.2391 | 0.6679 | 0.8671 | 0.0191 |
| 11 Fissile Regimes (Gd + Er2O3) | 11 | 1.0034 | 0.4744 | 0.0407 | -0.3975 | 0.2902 | 0.6002 | 0.8752 | 0.0198 |

## 4. Block A Pure-Physics Zero-Refit Extrapolation & Residual Audit (Stage 3A)

| Split / Family | Runs | Pins | Fit RMS% | Fit Bias% | $\lambda=1$ RMS% | Indep RMS% | vs $\lambda=1$ | $k_\infty$ RMS (pcm) | $k_\infty$ Bias (pcm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train/CV ($N \le 12$) | 200 | 1380 | 1.91% | -0.04% | 8.11% | 28.34% | 4.25x | 98.2 | -47.7 |
| Test A Overall ($N \in \{16,20,24\}$) | 36 | 720 | 2.18% | +0.22% | 10.72% | 45.66% | 4.93x | 242.8 | -206.8 |
| Test A — Symmetric | 12 | 240 | 1.55% | +0.35% | 3.96% | 18.38% | 2.55x | 254.7 | -221.5 |
| Test A — Random | 12 | 240 | 1.86% | +0.78% | 4.62% | 17.13% | 2.48x | 284.6 | -266.1 |
| Test A — Clustered | 12 | 240 | 2.89% | -0.48% | 17.54% | 74.99% | 6.08x | 176.1 | -132.8 |

### 4.1 Pure-Physics Pin RMS% by Pin Count $N$

| $N$ | Split | Runs | Pins | Fit RMS% | $\lambda=1$ RMS% | Indep RMS% | $k_\infty$ RMS (pcm) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `train_cv` | 12 | 12 | 1.64% | 4.40% | 25.11% | 58.1 |
| 2 | `train_cv` | 24 | 48 | 1.13% | 3.69% | 24.21% | 56.8 |
| 4 | `train_cv` | 32 | 128 | 1.72% | 5.58% | 21.44% | 74.6 |
| 6 | `train_cv` | 36 | 216 | 1.69% | 6.70% | 21.75% | 86.0 |
| 8 | `train_cv` | 44 | 352 | 1.95% | 7.81% | 24.96% | 107.0 |
| 12 | `train_cv` | 52 | 624 | 2.04% | 9.36% | 33.31% | 128.8 |
| 16 | `test_extrap_A` | 12 | 192 | 2.04% | 9.96% | 38.87% | 169.8 |
| 20 | `test_extrap_A` | 12 | 240 | 2.39% | 11.47% | 49.04% | 279.6 |
| 24 | `test_extrap_A` | 12 | 288 | 2.08% | 10.56% | 46.91% | 264.3 |

### 4.2 Homogenized Physics Residual Audit (Guide Tubes, Crowding, Spectral Hardening)

| Subgroup | Block A Combined ($n$, Bias%, RMS%) | Test A Only ($n$, Bias%, RMS%) | Block B All 11 ($n$, Bias%, RMS%) |
|---|---|---|---|
| GT Orthogonal | 778, -0.24%, 1.86% | 252, -0.24%, 2.04% | 489, +0.13%, 1.75% |
| GT Diagonal-Only | 587, -0.46%, 1.85% | 230, -0.37%, 1.86% | 534, -0.48%, 1.69% |
| Non-GT Adjacent | 735, +0.76%, 2.25% | 238, +1.27%, 2.56% | 286, +0.51%, 2.22% |

**Block A Combined by Touching Absorber Neighbors (`n_touch_abs`):**

| Touching Absorbers | Pins ($n$) | Bias% | RMS% | MAE% |
|---|---:|---:|---:|---:|
| `0` | 1231 | +0.29% | 1.49% | 1.16% |
| `1` | 384 | -0.27% | 1.91% | 1.55% |
| `2` | 264 | -0.89% | 2.74% | 2.24% |
| `3+` | 221 | +0.40% | 3.24% | 2.61% |

**Block A Combined by Pin-Level $f_{\text{epi,pin}}$ Quartiles:**

| Quartile | $f_{\text{epi,pin}}$ Range | Pins ($n$) | Bias% | RMS% |
|---|---|---:|---:|---:|
| Q1 | `11.87% – 13.63%` | 525 | +0.07% | 1.30% |
| Q2 | `13.63% – 15.02%` | 525 | +0.08% | 1.43% |
| Q3 | `15.02% – 17.32%` | 525 | +0.02% | 1.98% |
| Q4 | `17.32% – 33.13%` | 525 | +0.04% | 2.90% |

**Block A Correlations with $|e|$ (Pearson $r$ / Spearman $\rho$):** `f_epi_pin` = `+0.3864` / `+0.3320`, `delta_f_epi_pin` = `+0.3864` / `+0.3320`, `n_touch_abs` = `+0.3920` / `+0.3216`, `n_moore_abs` = `+0.4019` / `+0.3089`, `shadow_dep` = `+0.4266` / `+0.3386`

## 5. Physics vs Pure ML/GNN/GP vs Hybrid Benchmarks (Stage 3B)

- **Seeds:** `[42, 102, 202]` | **MC Noise Floor:** `1.16%` pin RMS, `42.8 pcm` $k_\infty$ RMS.

### 5.1 Eval 1 (In-Distribution 5-Fold CV, $N \le 12$) & Eval 2 (Test A Extrapolation, $N \in \{16,20,24\}$)

| Model | CV Pin RMS% | CV Max% | CV $k_\infty$ (pcm) | Test A All% | Test A Sym% | Test A Rand% | Test A Clus% | Test A $k_\infty$ (pcm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1: Pure Physics (2-param) | 1.92 | 7.19% | 98.6 | 2.18 | 1.55% | 1.86% | 2.89% | 242.8 |
| M2a: Pure GBDT | 2.84 ± 0.02 | 18.99% | 127.8 | 6.62 ± 0.10 | 3.17% | 3.51% | 10.44% | 511.1 |
| M2b: Pure MLP | 3.35 ± 0.07 | 18.05% | 135.6 | 9.67 ± 1.78 | 3.79% | 5.53% | 15.29% | 902.3 |
| M3: Pure GNN (MPNN) | 3.65 ± 0.14 | 20.74% | 172.3 | 7.84 ± 0.31 | 6.12% | 5.75% | 10.27% | 961.5 |
| M4: Pure GP (Matérn-2.5) | 2.46 | 10.92% | 115.8 | 7.42 | 4.71% | 4.43% | 11.10% | 874.1 |
| M5a: Hybrid Physics+Ridge | 1.60 | 6.16% | 101.8 | 2.03 | 1.60% | 1.83% | 2.54% | 349.7 |
| M5b: Hybrid Physics+GBDT | 1.62 ± 0.00 | 6.63% | 98.7 | 1.96 ± 0.01 | 1.46% | 1.74% | 2.53% | 299.5 |
| M5c: Hybrid Physics+GNN | 1.75 ± 0.03 | 7.05% | 101.8 | 2.37 ± 0.11 | 1.63% | 1.72% | 3.34% | 196.2 |

### 5.2 Eval 3: Sample Efficiency on Test A (Pin RMS% Mean ± Std Across 3 Subsets)

| Model | $n=1$ | $n=3$ | $n=10$ | $n=25$ | $n=50$ | $n=100$ | $n=200$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1: Pure Physics (2-param) | 3.82 ± 1.08 | 2.34 ± 0.18 | 2.20 ± 0.01 | 2.20 ± 0.02 | 2.18 ± 0.01 | 2.18 ± 0.01 | 2.18 ± 0.00 |
| M2a: Pure GBDT | 50.41 ± 15.75 | 33.95 ± 6.31 | 30.04 ± 5.76 | 17.70 ± 4.70 | 12.96 ± 5.03 | 8.11 ± 0.34 | 6.62 ± 0.10 |
| M2b: Pure MLP | 52.34 ± 23.38 | 42.13 ± 16.42 | 30.59 ± 5.06 | 20.40 ± 6.35 | 11.45 ± 0.83 | 10.38 ± 2.48 | 9.67 ± 1.78 |
| M3: Pure GNN (MPNN) | 48.17 ± 12.72 | 36.77 ± 14.86 | 30.45 ± 4.09 | 20.96 ± 3.18 | 13.41 ± 3.85 | 9.36 ± 1.53 | 7.84 ± 0.31 |
| M4: Pure GP (Matérn-2.5) | 56.35 ± 12.10 | 39.45 ± 21.59 | 28.76 ± 13.48 | 28.93 ± 5.30 | 8.55 ± 0.60 | 8.78 ± 0.65 | 7.42 ± 0.00 |
| M5a: Hybrid Physics+Ridge | 3.67 ± 0.92 | 2.39 ± 0.34 | 2.01 ± 0.10 | 1.94 ± 0.11 | 2.09 ± 0.12 | 2.08 ± 0.05 | 2.03 ± 0.00 |
| M5b: Hybrid Physics+GBDT | 4.03 ± 1.24 | 2.29 ± 0.05 | 2.14 ± 0.10 | 2.16 ± 0.09 | 2.11 ± 0.04 | 2.06 ± 0.04 | 1.96 ± 0.01 |
| M5c: Hybrid Physics+GNN | 4.08 ± 1.30 | 2.83 ± 0.46 | 2.75 ± 0.19 | 3.29 ± 0.51 | 3.28 ± 0.20 | 2.60 ± 0.17 | 2.37 ± 0.11 |

### 5.3 Eval 4: OOD Regime Transfer Summary (Mean Pin RMS% & $k_\infty$ RMS across Held-Out Runs)

**A. Zero-Shot Transfer (0 Target Poisoned Runs, Clean $\bar{\phi}_2$-Scaling for Physics/Hybrid):**

| Model | Test B Host-6 (`B04–B09`) | Test B All-9 (`B01–B09`) | Test C Alt-2 (`B10–B11`) | All-11 OOD |
|---|---:|---:|---:|---:|
| M1: Pure Physics (phi2) | 3.68% | 7.88% | 75.77% | 20.22% |
| M1: Pure Physics (phi2 + affine lam) | 3.16% | 6.78% | 79.27% | 19.96% |
| M2a: Pure GBDT | 8.62% | 11.24% | 74.74% | 22.78% |
| M2b: Pure MLP | 10.61% | 13.12% | 77.54% | 24.84% |
| M3: Pure GNN | 10.83% | 13.41% | 76.46% | 24.87% |
| M4: Pure GP | 8.15% | 10.53% | 71.10% | 21.55% |
| M5a: Hybrid-Ridge (frozen) | 3.81% | 8.09% | 76.62% | 20.55% |
| M5b: Hybrid-GBDT (frozen) | 3.71% | 7.97% | 76.25% | 20.38% |
| M5c: Hybrid-GNN (frozen) | 3.88% | 8.03% | 75.58% | 20.31% |

**B. 1-Shot Anchor Recalibration (Single 12-Pin Anchor; Residual ML 100% Frozen):**

| Model | Test B All-9 Pin% | Test B $k_\infty$ (pcm) | Test C Alt-2 Pin% | Test C $k_\infty$ (pcm) | All-11 OOD Pin% | All-11 $k_\infty$ (pcm) |
|---|---:|---:|---:|---:|---:|---:|
| M1: Pure Physics (2-param) | 2.29% | 219.8 | 2.02% | 621.7 | 2.24% | 292.9 |
| M1: Pure Physics (1-param affine) | 2.17% | 207.9 | 3.87% | 522.2 | 2.48% | 265.1 |
| M2a: Pure GBDT (1-shot scale) | 5.20% | 401.6 | 11.49% | 652.0 | 6.34% | 447.2 |
| M2b: Pure MLP (1-shot scale) | 7.38% | 631.9 | 10.71% | 767.6 | 7.99% | 656.6 |
| M3: Pure GNN (1-shot scale) | 7.68% | 775.1 | 12.09% | 692.5 | 8.48% | 760.1 |
| M4: Pure GP (1-shot scale) | 5.79% | 677.0 | 14.09% | 741.2 | 7.30% | 688.7 |
| M5a: Hybrid-Ridge (2-param, frozen) | 2.13% | 215.8 | 2.36% | 753.7 | 2.17% | 313.6 |
| M5b: Hybrid-GBDT (2-param, frozen) | 2.01% | 207.4 | 1.94% | 669.4 | 2.00% | 291.4 |
| M5b: Hybrid-GBDT (1-param affine, frozen) | 1.99% | 211.6 | 3.64% | 559.0 | 2.29% | 274.8 |
| M5c: Hybrid-GNN (2-param, frozen) | 2.56% | 255.0 | 2.58% | 611.0 | 2.56% | 319.7 |

**C. Per-Regime 1-Shot (2-Param) Pin RMS% Across All 11 OOD Regimes:**

| Regime | Group | M1 Physics | M5a Hybrid-Ridge | M5b Hybrid-GBDT | M5c Hybrid-GNN | M2a Pure GBDT | M3 Pure GNN | M4 Pure GP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B01: 2% Gd | Absorber wt% | 2.24% | 1.75% | 1.73% | 2.20% | 3.95% | 6.39% | 6.00% |
| B02: 4% Gd | Absorber wt% | 1.94% | 2.16% | 1.92% | 2.09% | 4.27% | 7.23% | 5.45% |
| B03: 12% Gd | Absorber wt% | 2.27% | 2.14% | 2.09% | 2.66% | 6.03% | 7.88% | 6.06% |
| B04: 600 ppm B | Host lattice | 2.02% | 2.00% | 1.81% | 2.33% | 4.42% | 7.30% | 5.41% |
| B05: 1200 ppm B | Host lattice | 2.03% | 2.30% | 2.06% | 2.44% | 4.59% | 7.28% | 5.67% |
| B06: H2O 0.45 | Host lattice | 2.22% | 1.69% | 1.74% | 2.54% | 3.93% | 6.88% | 5.44% |
| B07: H2O 0.65 | Host lattice | 2.26% | 1.88% | 1.84% | 2.77% | 4.20% | 7.00% | 5.08% |
| B08: H2O 0.76 | Host lattice | 2.60% | 2.41% | 2.31% | 2.95% | 5.60% | 7.72% | 5.62% |
| B09: 3% U-235 | Host lattice | 3.00% | 2.85% | 2.60% | 3.06% | 9.79% | 11.43% | 7.32% |
| B10: 6% Er2O3 | Test C (Alt.) | 2.41% | 2.46% | 2.17% | 3.07% | 14.87% | 15.27% | 17.17% |
| B11: 2% B4C | Test C (Alt.) | 1.64% | 2.26% | 1.70% | 2.08% | 8.12% | 8.91% | 11.01% |

## 6. Hybrid Residual Ablation, Ranking Fidelity & 10,000-Layout Screening (Stage 3C)

### 6.1 Progressive Feature Ablation (A0–A3, Frozen Weights on Test A & 1-Shot OOD)

| Subset | Model | Feats | 5-Fold CV | Test A All | Test A Clus | All-11 OOD (1-Shot) | All-11 OOD $k_\infty$ (pcm) |
|---|---|---:|---:|---:|---:|---:|---:|
| A0: Pure Physics | Physics | 0 | 1.92% | 2.18% | 2.89% | 2.24% | 292.9 |
| A1: GT adjacency only | Ridge | 5 | 1.86% | 2.06% | 2.74% | 2.17% | 287.9 |
| A1: GT adjacency only | GBDT | 5 | 1.86% | 2.06% | 2.75% | 2.17% | 288.1 |
| A2: Cluster / shadowing only | Ridge | 8 | 1.63% | 2.00% | 2.51% | 2.18% | 318.5 |
| A2: Cluster / shadowing only | GBDT | 8 | 1.64% | 2.02% | 2.64% | 2.00% | 297.8 |
| A3: Full local Hybrid (GT + Cluster) | Ridge | 16 | 1.60% | 2.03% | 2.54% | 2.17% | 313.6 |
| A3: Full local Hybrid (GT + Cluster) | GBDT | 16 | 1.62% | 1.96% | 2.53% | 2.00% | 291.4 |

### 6.2 A4 Permutation Feature Importance (Hybrid-GBDT, 30 Repeats, $\Delta$ Pin RMS%)

**By Physical Feature Group:**

| Feature Group | Feats | CV $\Delta$ RMS% | Test A $\Delta$ RMS% |
|---|---:|---:|---:|
| Cluster / shadowing | 8 | +0.272 ± 0.015 | +0.240 ± 0.019 |
| GT x shadowing interactions | 2 | +0.093 ± 0.011 | +0.145 ± 0.018 |
| Boundary distance | 1 | +0.036 ± 0.005 | +0.059 ± 0.010 |
| GT adjacency | 5 | +0.020 ± 0.003 | +0.016 ± 0.003 |

**Top 8 Individual Features (Ranked by CV $\Delta$ RMS%):**

| Rank | Feature | Group | CV $\Delta$ RMS% | Test A $\Delta$ RMS% | GBDT Gain |
|---:|---|---|---:|---:|---:|
| 1 | `n_r2_abs` | Cluster / shadowing | +0.386 ± 0.022 | +0.537 ± 0.035 | 0.225 |
| 2 | `touch_abs_x_shad_dep` | Cluster / shadowing | +0.113 ± 0.010 | +0.180 ± 0.020 | 0.155 |
| 3 | `ortho_gt_x_shad_dep` | GT x shadowing interactions | +0.074 ± 0.010 | +0.103 ± 0.019 | 0.173 |
| 4 | `local_shad_frac` | Cluster / shadowing | +0.043 ± 0.005 | +0.022 ± 0.005 | 0.102 |
| 5 | `n_touch_abs` | Cluster / shadowing | +0.042 ± 0.004 | +0.095 ± 0.011 | 0.078 |
| 6 | `dist_edge_norm` | Boundary distance | +0.035 ± 0.007 | +0.060 ± 0.008 | 0.092 |
| 7 | `diag_gt_x_shad_dep` | GT x shadowing interactions | +0.027 ± 0.005 | +0.057 ± 0.008 | 0.076 |
| 8 | `min_gt_dist` | GT adjacency | +0.019 ± 0.003 | +0.013 ± 0.003 | 0.042 |

### 6.3 Task 2A: Test A Layout Ranking Fidelity (36 Layouts; Fixed-$N$ Mean Across $N \in \{16,20,24\}$)

| Model | Pooled $\rho(W)$ | Pooled Top-5 ($W$) | Pooled $\rho(k_\infty)$ | Fixed-$N$ $\rho(W)$ | Fixed-$N$ Top-5 ($W$) | Fixed-$N$ Top-1 Regret ($W$ / $k_\infty$) |
|---|---:|---:|---:|---:|---:|---:|
| M1: Pure Physics | 0.9995 | 5.0/5 | 0.9990 | 0.9977 | 5.00/5 | 0.00% / 0.0 pcm |
| M5a: Hybrid-Ridge | 0.9995 | 5.0/5 | 0.9995 | 0.9977 | 5.00/5 | 0.00% / 0.0 pcm |
| M5b: Hybrid-GBDT | 0.9995 | 5.0/5 | 0.9995 | 0.9977 | 5.00/5 | 0.00% / 0.0 pcm |
| M2a: Pure GBDT | 0.9912 | 5.0/5 | 0.9915 | 0.9852 | 5.00/5 | 0.00% / 0.0 pcm |
| M3: Pure GNN | 0.9880 | 4.3/5 | 0.9886 | 0.9448 | 4.56/5 | 0.99% / 218.4 pcm |
| M4: Pure GP | 0.9889 | 4.0/5 | 0.9897 | 0.9627 | 4.00/5 | 0.00% / 0.0 pcm |

### 6.4 Task 2B: Fast 10,000-Layout $N=16$ Screening Throughput & Shadowing Envelope

| Metric | Locked Value |
|---|---|
| Screened Layouts ($N=16$) | `10000` (`2628` exhaustive $D_4$ + `5372` random + `1000` clustered + `1000` dispersed) |
| Vectorized Equivalence Max Abs Error | `0.00e+00` |
| OpenMC Reference Cost (10,000 runs @ 156 s/run) | `433.3 h` (`18.06 days`) |
| Pure Physics (Batched 10k / Unbatched Loop) | `0.126 s` (`0.0126 ms/layout`, **`12.38e6 x`**) / `0.0693 ms/layout` |
| Hybrid-GBDT 1-Seed (10k) | `0.6483 s` (`0.0648 ms/layout`, **`2.41e6 x`**) |
| Hybrid-GBDT 3-Seed Ensemble (10k) | `1.2567 s` (`0.1257 ms/layout`, **`1.24e6 x`**) |
| Physics vs Hybrid-GBDT 10k Agreement | Spearman $\rho = 0.99877$, Top-50 overlap `49/50` |

**Shadowing Distributions ($N=16$, Hybrid-GBDT):**

| Pool | Count | Min $\Delta k_\infty$ (pcm) | Median $\Delta k_\infty$ (pcm) | Max $\Delta k_\infty$ (pcm) | Spread (pcm) | Spread (% of max) |
|---|---:|---:|---:|---:|---:|---:|
| All 10,000 Layouts | 10000 | 7432.2 | 18001.3 | 20233.5 | 12801.3 | 63.27% |
| Exhaustive $D_4$ (2,628) | 2628 | 10480.3 | 18098.6 | 20233.5 | 9753.2 | 48.20% |
| Unconstrained (7,372) | 7372 | 7432.2 | 17983.1 | 19508.2 | 12076.1 | 61.90% |

**Extreme Layouts & Top-25 vs Bottom-25 Characterization:**

| Design | Category | Worth ($\sum a_i$) | $\Delta k_\infty$ (pcm) | Pred $k_\infty$ | Shadow Eff.% | Ortho GT | Touching Pairs | Mean NN (pitch) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Best Overall (= Best $D_4$) | `octant_symmetric` | 0.113866 | 20233.5 | 1.20545 | 94.52% | 16/16 | 0 | 3.152 |
| Worst $D_4$ | `octant_symmetric` | 0.058979 | 10480.3 | 1.30299 | 54.63% | 0/16 | 16 | 1.000 |
| Worst Overall (Corner Cluster) | `unconstrained_clustered` | 0.041825 | 7432.2 | 1.33347 | 37.84% | 2/16 | 23 | 1.000 |
| Top-25 Overall Mean (all $D_4$) | mean | 0.112559 | 20001.2 | — | 94.06% | 12.64/16 | 0.00 | 3.095 |
| Bottom-25 Overall Mean | mean | 0.043981 | 7815.1 | — | 39.72% | 2.16/16 | 21.48 | 1.000 |
