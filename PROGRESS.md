# Project Progress — Gadolinia Shadowing in a 17×17 PWR

**Repository:** `nf-niloy/gadolinia-shadowing-pwr`  
**Current Phase:** Stage 1 Pilot **COMPLETE (6/6 GO)** | Stage 2 Dataset **COMPLETE (361/361)** | Stage 3A Physics Scaling **COMPLETE** | Stage 3B Benchmarks **COMPLETE** | Stage 3C Ablation & 10k Screening **COMPLETE** | Novelty Audit **COMPLETE** | Manuscript Phases 1–4 **COMPLETE** | Revision Step 1 Zero-OpenMC Audit **COMPLETE** | Revision Step 2 (13 Targeted OpenMC Verification Runs) **COMPLETE**.

---

## 1. Stage 1 Go / No-Go Scorecard

Reference assembly: 2D reflective VERA-style 17×17 PWR lattice (`pin_pitch = 1.26 cm`, `assembly_pitch = 21.50 cm`, 25 water-filled Zircaloy-4 guide/instrument tubes, 264 fuel pins), 4.5 wt% $^{235}\text{U}$, 8 wt% natural $\text{Gd}_2\text{O}_3$ in poisoned pins, **ENDF/B-VIII.0** cross sections at exact Hot-Full-Power temperatures (**900 K** fuel / gadolinia pins; **600 K** moderator water at `0.71 g/cm³` with `c_H_in_H2O`, He gap, and Zircaloy-4 cladding/guide tubes).

| # | Check | Measured (Stage 1) | Go Threshold | Stop / Rethink | Status |
|---|---|---|---|---|---|
| 1 | **Speed (active histories/s)** | **18,166** median (min **15,798**) | $\ge 11{,}000$ | $< 5{,}000$ | **GO** |
| 2 | **Two-group $k_\infty$ vs OpenMC** | **69.3 pcm** (`-69.3 pcm`) | $\le 200\text{ pcm}$ | $> 500\text{ pcm}$ | **GO** |
| 3 | **Real noise per pin (2 seeds)** | **1.50%** (`1.40x` OpenMC reported `1.07%`) | $\le 2.0\%$ | $> 4.0\%$ | **GO** |
| 4 | **Median shadowing / noise (SNR)** | **10.5** (`15.8% / 1.50%`) | $\ge 3.0$ | $< 3.0$ | **GO** |
| 5 | **Clustered minus symmetric $k_\infty$** | **+7,424 pcm** (`+7,423.5 pcm`) | $> 1{,}000\text{ pcm}$ | $< 300\text{ pcm}$ | **GO** |
| 6 | **Fit on 12 pins → error on 24 pins** | **2.07%** vs $\lambda=1$ **8.45%** (**4.08×** better) | $< 3\%$ & $\ge 2\times$ vs $\lambda=1$ | $\lambda=1$ equally good | **GO** |

**Overall Stage 1 Decision: `GO` (6 / 6 passed).** Total compute time for all 5 OpenMC runs (12M active + 5M inactive histories on 8 CPU cores): **15.3 min (920.3 s)**.

---

## 2. Stage 1 Run Summary & Two-Group Constants

### 2.1 Completed OpenMC Runs

| Run | Gd Pins | Active Histories | Seed | $k_\infty \pm 1\sigma$ | $\sum a_i$ | $f_{\text{epi}}$ ($>0.625\text{ eV}$) | Speed (hist/s) | Wall (s) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `clean` | 0 | 4,000,000 | 42 | `1.40779 +/- 46.3 pcm` | — | — | 15,798 | 296.7 |
| `gd12` | 12 | 2,000,000 | 101 | `1.27341 +/- 63.1 pcm` | `0.07631` | `14.46%` | 19,849 | 148.9 |
| `gd24_sym` | 24 | 2,000,000 | 201 | `1.13214 +/- 68.2 pcm` | `0.15580` | `14.27%` | 18,166 | 156.2 |
| `gd24_clustered_seed1` | 24 | 2,000,000 | 1001 | `1.20723 +/- 69.4 pcm` | `0.11465` | `17.52%` | 17,572 | 167.5 |
| `gd24_clustered_seed2` | 24 | 2,000,000 | 2002 | `1.20552 +/- 67.6 pcm` | `0.11447` | `17.55%` | 19,488 | 151.0 |

### 2.2 Clean-Lattice Two-Group Constants (`0.625 eV` cutoff, ENDF/B-VIII.0 HFP)

- $D_1 = 1.1049\text{ cm}$, $D_2 = 0.3602\text{ cm}$
- $\Sigma_{a1} = 0.010411\text{ cm}^{-1}$ (reduced for $(n,2n)$; raw `0.010450`), $\Sigma_{a2} = 0.101836\text{ cm}^{-1}$
- $\Sigma_{12} = 0.016509\text{ cm}^{-1}$, $\Sigma_{21} = 0.001989\text{ cm}^{-1}$
- $\Sigma_{r1} = 0.026921\text{ cm}^{-1}$, $\Sigma_{r2} = 0.103825\text{ cm}^{-1}$
- $\nu\Sigma_{f1} = 0.008543\text{ cm}^{-1}$, $\nu\Sigma_{f2} = 0.181694\text{ cm}^{-1}$
- $k_{0,\text{2g}} = 1.40710$ (`-69.3 pcm` vs OpenMC `1.40779`; without $(n,2n)$ reduction: `1.40503`, `-276 pcm`)
- Parameter-free thermal worth $w = 1.7770$; exact flat-mode kernel $H_{ij}^{(0,0)} = \Sigma_{r1}/\Sigma_{12} = 1.6306$

---

## 3. Key Physics Findings

1. **Two-parameter physics model generalizes cleanly from 12 to 24 pins:**
   - Fitting $(s_0, \lambda)$ on `gd12` **only** gives $s_0 = 0.007271$, $\lambda = 0.7497$ (`0.98%` training RMS vs `4.00%` for $\lambda = 1$ and `13.26%` for independent pins).
   - Zero-refit predictions on unseen 24-pin layouts achieve **1.42%** RMS on `gd24_sym` (vs `1.80%` for $\lambda = 1$), **2.56%** RMS on `gd24_clustered` (vs `11.82%` for $\lambda = 1$ and `40.14%` independent), and **2.07%** combined across all 48 test pins (**4.08×** lower error than unfitted $\lambda = 1$ at `8.45%`).
2. **Unfitted two-group importance $w$ tracks extreme reactivity swings:**
   - With zero fitting of $w = 1.7770$, $k_\infty = k_0 - w\sum a_i$ predicts `gd24_sym` within **-233.8 pcm** (`1.12980` vs `1.13214`) and `gd24_clustered` within **+161.3 pcm** (`1.20799` vs `1.20638`), capturing the massive **+7,423.5 pcm** clustering worth swing (predicted `+7,818.7 pcm`).
3. **Empirical Monte Carlo noise inflation matches theory:**
   - Repeating `gd24_clustered` with two independent seeds yields **1.50%** real per-pin noise vs `1.07%` OpenMC-reported standard deviation (**1.40×** inter-batch correlation inflation), giving an SNR of **10.5** (`15.8%` median shadowing / `1.50%` noise).
4. **Structured residual physics for Stage 2 (guide-tube moderation & spectral hardening):**
   - **10 / 10** largest residuals across the 48 unseen 24-pin predictions sit Moore-adjacent to water guide tubes (**5 / 10** orthogonally adjacent), showing a consistent negative bias ($a_{\text{pred}} < a_{\text{MC}}$) inside clusters where adjacent water guide tubes supply extra local thermal moderation not captured by the spatially homogenized kernel $H_{ij}$.
   - **Spectral hardening in clusters:** the epithermal Gd absorption share $f_{\text{epi}}$ ($E > 0.625\text{ eV}$) increases from **14.46%** (`gd12`) / **14.27%** (`gd24_sym`) to **17.54%** in `gd24_clustered`. On `gd12`, $\lambda_{\text{fit}} = 0.7497$ vs the blueprint's 294 K scaling $0.93(1 - f)^2 = 0.6804$, suggesting potential temperature/condition sensitivity and local hardening effects to investigate in Stage 2.

---

## 4. Environment, Paths, and Artifact Locations

### Compute Environment (Strictly Colab Pro for Physics)
- **Runtime:** Google Colab Pro High-RAM CPU (`8` logical cores, `54.75 GB` RAM, GPU OFF)
- **OpenMC Environment:** `/content/openmc_env` (`OpenMC 0.16.0`, OpenMP `nompi` build via `micromamba`; OpenMC is **never** installed locally)
- **Local SSD Cross-Sections (unpacked once per VM):** `/content/xs_data/endfb-viii.0-hdf5/cross_sections.xml`

### Google Drive Persistence (`/content/drive/MyDrive/gd_shadowing/`)
- Cached XS archive & manifest: `xs_data/endfb-viii.0-hdf5.tar.xz` (`3.38 GB`), `xs_data/workspace_info.json`
- Synced Colab scripts: `scripts/run_stage1.py`, `scripts/analyze_stage1.py`
- Stage 1 full JSON checkpoints (5 runs + summary): `pilot_runs/{clean,gd12,gd24_sym,gd24_clustered_seed1,gd24_clustered_seed2,stage1_analysis}.json`
- Stage 1 smoke-test checkpoints: `pilot_runs/smoke_test/{clean,gd12}.json`

### Local Git Repository (`D:\gadolinia-shadowing-pwr`)
- `docs/derivation.md` — Two-group diffusion shadowing derivation, exact $m=n=0$ flat mode, and $w$ worth formula
- `scripts/run_stage1.py` — Resume-safe Stage 1 OpenMC runner (HFP 900 K / 600 K, ENDF/B-VIII.0)
- `scripts/analyze_stage1.py` — 12-pin fit, 24-pin evaluation, guide-tube residual diagnostic, and 6 Go/No-Go checks
- `results/stage1_analysis.json` — Lightweight Stage 1 summary metrics and 48-pin residuals (`15.6 KB`)
- `scripts/generate_manifest.py` — Deterministic Stage 2 manifest generator (D4-symmetry deduplicated, seed-locked)
- `scripts/run_stage2.py` — Batch-safe Stage 2 OpenMC runner (`--block`, `--start`, `--end`, `--mode smoke|full`, atomic JSON checkpoints + `[SKIP]`)
- `scripts/dataset_status.py` — Lightweight completion & ETA tracker per block, subblock, and chunk
- `results/dataset_manifest.json` — Seed-locked Stage 2 manifest (`361` entries / `360` new runs; `sha256=f3ad52ccb495bf29`)
- `scripts/compile_dataset.py` — Stage 3A strict 361-run audit & consolidation into Drive `dataset/compiled_dataset.json`
- `scripts/analyze_stage3a.py` — Stage 3A MC noise floor, 12-regime physics scaling, Test A extrapolation, residual audit, and publication figures
- `results/stage3a_physics_summary.json` — Lightweight Stage 3A summary JSON (`77.1 KB`)
- `scripts/run_stage3b_benchmarks.py` — Stage 3B zero-leakage Physics vs Pure ML/GNN/GP vs Hybrid Physics+ML benchmark suite and figure generator
- `results/stage3b_benchmark_summary.json` — Stage 3B full benchmark metrics JSON (`206.6 KB`)
- `.gitignore` — Excludes `*.h5`, `summary.h5`, `*.tar.xz`, `*.xml`, `*.log`, `__pycache__/`, `.venv/`, and `docs/*.pdf`

---

## 5. Stage 2 Dataset Design & Smoke Test (Ready for Manual Execution)

- **Manifest (`master_seed = 20260420`, `manifest_sha256 = 24337761ae6e`):** **361 entries / 360 new OpenMC runs** (`6` new clean @ 4M active + `354` poisoned @ 2M active = **732M active histories**; **11.30 h** active @ 18k hist/s, **~13.22 h** total wall-clock est on 8 cores).
  - **Block A (Nominal HFP: 4.5% U-235, 8 wt% $\text{Gd}_2\text{O}_3$, `0.71 g/cm³` $\text{H}_2\text{O}$, 0 ppm B):** `1` reused clean (`A0_clean_nominal` from Stage 1 `pilot_runs/clean.json`) + `200` Train/CV pool ($N \in \{1, 2, 4, 6, 8, 12\}$: 12 single probes, 24 pair-distance/GT-straddle/GT-matched probes, 164 multi-pin symmetric/clustered/random/GT-controlled, stratified 5-fold CV = 40/fold) + `36` Extrapolation Test A ($N \in \{16, 20, 24\}$) + `8` duplicate-seed noise-floor runs ($N \in \{1,2,4,8,12,16,20,24\}$) = **244 new runs** (~8.81 h wall).
  - **Block B (Physics & OOD Condition / Absorber Sweep — Tests B & C):** 11 regimes (`Gd2O3` 2/4/12 wt%, soluble boron 600/1200 ppm, water density `0.45/0.65/0.76 g/cm³`, enrichment `3.0 wt%`, Test C `UO2 + 6 wt% Er2O3` at 900 K, Test C non-fissile `Al2O3 + 2 wt% B4C` at 600 K), each with 10 poisoned runs (5 cross-condition anchors + 5 condition-specific layouts) plus 6 new 4M clean runs where host lattice changes = **116 new runs** (~4.41 h wall).
- **Stage 2 Verification (PASS):**
  - Material/XML dry-run: **19 / 19** distinct condition & clean models exported cleanly on Colab (ENDF/B-VIII.0, 900 K / 600 K).
  - 2-case 10k-history smoke test (`dataset/smoke_test/`): `A3_n12_rand_01_stage1_gd12` ($k_\infty = 1.25256$, $\sum a_i = 0.08221$, $f_{\text{epi}} = 13.67\%$) vs `B05_boron1200_n12_anchor_stage1` ($k_\infty = 1.16767$, $\sum a_i = 0.07112$, $f_{\text{epi}} = 14.85\%$) — perturbed shift $\Delta k_\infty = -8{,}490\text{ pcm}$, $\Delta \sum a_i = -13.5\%$, $\Delta f_{\text{epi}} = +1.18\text{ pp}$; resume-safe `[SKIP]` verified **2/2 in 0.0 s**.
- **Manual Colab Execution Plan (Cells 8–13):** 6 resume-safe chunks of 52–64 runs (~1.95–2.46 h each) plus 1-line status check in Cell 7 — **ALL 360/360 NEW RUNS COMPLETE** (`15.89 h` total OpenMC wall time, median speed `16,888 hist/s`).

---

## 6. Stage 3A: Dataset Audit, Consolidation & Physics Scaling Analysis (COMPLETE)

### 6.1 Dataset Audit & Consolidation (`scripts/compile_dataset.py`)
- **Integrity:** **361 / 361** manifest entries present and verified (`7` clean runs + `354` poisoned runs, `3,496` absorber pins total), **0 errors, 0 warnings**, zero NaN/Inf values, exact manifest metadata/pin/seed agreement, exact guide-tube adjacency verification across all 3,496 pins, `k_inf` in `[1.00723, 1.41953]`, and `f_epi` in `[0.0545, 0.3010]`.
- **Two-group clean-lattice agreement across all 7 clean runs (`0.625 eV` cutoff, $(n,2n)$-reduced):** `A0_clean_nominal` (`-69.3 pcm`), `B04_boron600_clean` (`-80.7 pcm`), `B05_boron1200_clean` (`-50.9 pcm`), `B06_rho045_clean` (`+48.1 pcm`), `B07_rho065_clean` (`+20.0 pcm`), `B08_rho076_clean` (`+31.5 pcm`), `B09_enr3pct_clean` (`-33.7 pcm`) — all within `±81 pcm`.
- **Compiled artifact on Drive:** `/content/drive/MyDrive/gd_shadowing/dataset/compiled_dataset.json` (`8.34 MB`, reloads in `0.46 s`).

### 6.2 True Monte Carlo Noise Floor (`A5_noise_dups`, 8 Duplicate-Seed Pairs, 87 Paired Pins)
- **Pooled single-run per-pin RMS% noise:** **`1.160%`** vs OpenMC reported **`0.989%`** (**`1.17×`** empirical inter-batch correlation inflation; per-pair range `0.697%` at $N=2$ to `1.453%` at clustered $N=16$).
- **Pooled single-run $k_\infty$ RMS spread:** **`42.8 pcm`** vs OpenMC reported **`65.4 pcm`** (`0.65×` ratio; median $|\Delta k_\infty| = 50.4\text{ pcm}$, max `117.8 pcm` at $N=2$, $|z_k| \le 1.30$ across all 8 pairs).

### 6.3 Full 12-Regime Physics Model & $\lambda$ Scaling (`scripts/analyze_stage3a.py`)

| Regime | $f_{\text{epi}}$ | $(1 - f_{\text{epi}})^2$ | $s_0$ | $\lambda_{\text{fit}}$ | Fit RMS% | $\lambda=1$ RMS% | Indep RMS% | vs $\lambda=1$ | $k_\infty$ RMS (pcm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal HFP (`train_cv`, 200 runs) | 0.1494 | 0.7236 | 0.007250 | 0.7097 | **1.91%** | 8.11% | 28.34% | 4.25× | 98.2 |
| B01: 2 wt% $\text{Gd}_2\text{O}_3$ | 0.0617 | 0.8803 | 0.005509 | 0.8369 | **2.10%** | 4.01% | 20.06% | 1.91× | 133.9 |
| B02: 4 wt% $\text{Gd}_2\text{O}_3$ | 0.0994 | 0.8111 | 0.006314 | 0.7554 | **1.85%** | 6.68% | 26.14% | 3.60× | 108.5 |
| B03: 12 wt% $\text{Gd}_2\text{O}_3$ | 0.1934 | 0.6506 | 0.007804 | 0.6701 | **1.78%** | 10.02% | 25.00% | 5.62× | 303.4 |
| B04: 600 ppm B | 0.1611 | 0.7037 | 0.006855 | 0.6979 | **1.68%** | 8.30% | 22.58% | 4.94× | 113.8 |
| B05: 1200 ppm B | 0.1668 | 0.6941 | 0.006579 | 0.7218 | **1.89%** | 7.66% | 23.96% | 4.06× | 258.7 |
| B06: $\text{H}_2\text{O}$ 0.45 g/cm³ | 0.2197 | 0.6089 | 0.006689 | 0.6535 | **1.84%** | 8.88% | 19.05% | 4.82× | 364.8 |
| B07: $\text{H}_2\text{O}$ 0.65 g/cm³ | 0.1627 | 0.7011 | 0.007153 | 0.6919 | **1.64%** | 7.52% | 19.23% | 4.58× | 191.9 |
| B08: $\text{H}_2\text{O}$ 0.76 g/cm³ | 0.1465 | 0.7284 | 0.007275 | 0.7146 | **1.94%** | 8.59% | 26.98% | 4.42× | 92.6 |
| B09: 3.0 wt% $^{235}\text{U}$ | 0.1309 | 0.7553 | 0.009576 | 0.7863 | **2.22%** | 7.54% | 32.75% | 3.39× | 140.9 |
| B10: 6 wt% $\text{Er}_2\text{O}_3$ | 0.2640 | 0.5417 | 0.002619 | 0.6350 | **1.71%** | 5.76% | 12.32% | 3.37× | 224.4 |
| B11: 2 wt% $\text{B}_4\text{C}$ ($\text{Al}_2\text{O}_3$) | 0.2276 | 0.5966 | 0.005806 | 0.4369 | **1.48%** | 12.72% | 11.73% | 8.61× | 1085.0 |

- **$\lambda \approx c(1 - f_{\text{epi}})^2$ scaling test:**
  - **All 12 regimes (origin):** $c = 0.9872$, $R^2 = 0.5960$, RMSE = `0.0597` (vs blueprint $0.93$: $R^2 = 0.4114$, RMSE = `0.0721`).
  - **10 $\text{Gd}_2\text{O}_3$ regimes:** origin $c = 0.9941$ ($R^2 = 0.6582$, RMSE = `0.0307`); affine $\lambda = 0.2391 + 0.6679(1 - f_{\text{epi}})^2$ achieves **$R^2 = 0.8671$** (RMSE = `0.0191`). Across all 11 fissile-absorber regimes (incl. $\text{Er}_2\text{O}_3$), affine gives **$R^2 = 0.8752$**.
  - **Outlier physics (Test C):** `B11` ($\text{Al}_2\text{O}_3\text{-B}_4\text{C}$) deviates sharply downward (`-0.1520` residual; $\lambda=0.4369$; unfitted-$w$ $k_\infty$ bias `-903.4 pcm`) because replacing fissile $\text{UO}_2$ with a non-fissile rod removes local fission sources concurrently with thermal absorption. `B10` ($\text{Er}_2\text{O}_3$) deviates upward (`+0.1002` above origin, but sits cleanly on the 11-fissile affine trend) due to its gray-absorber strength ($s_0 = 0.002619$) and low-lying $^{167}\text{Er}$ resonances straddling `0.625 eV`.

### 6.4 Block A Pure-Physics Extrapolation (Fitted Strictly on `train_cv` $N \le 12$)
- **Parameters (`train_cv`, 200 runs, 1,380 pins):** $s_0 = 0.007250$, $\lambda = 0.7097$ (full 236-run Block A ref: $s_0 = 0.007246$, $\lambda = 0.7113$ — confirming zero overfitting).
- **Zero-refit Test A ($N \in \{16, 20, 24\}$, 36 runs, 720 pins):** **`2.18%`** per-pin RMS (`+0.22%` bias) vs `10.72%` for $\lambda=1$ (**`4.93×` better**) and `45.66%` independent; unfitted-$w$ $k_\infty$ RMS = `242.8 pcm` (`-206.8 pcm` bias).
  - By layout family on Test A: **Symmetric `1.55%`** (vs `3.96%` $\lambda=1$), **Random `1.86%`** (vs `4.62%`), **Clustered `2.89%`** (vs `17.54%` $\lambda=1$ [**`6.08×` better**], `74.99%` independent).
  - By pin count on Test A: $N=16$: `2.04%`, $N=20$: `2.39%`, $N=24$: `2.08%`.

### 6.5 Guide-Tube Heterogeneity & Spectral Hardening Residual Audit
- **Guide-tube adjacency (homogenized kernel residual $e = (a_{\text{pred}}-a_{\text{MC}})/a_{\text{MC}}$):**
  - **Block A combined ($n=2,100$ pins):** Orthogonal GT (`-0.24%` bias, `1.86%` RMS) and Diagonal-only GT (`-0.46%` bias, `1.85%` RMS) vs Non-adjacent (`+0.76%` bias, `2.25%` RMS; on Test A alone `+1.27%` bias, `2.56%` RMS) — a systematic `~1.0–1.6 pp` water-moderation bias swing.
  - **Block B all 11 regimes ($n=1,309$ pins):** Orthogonal GT (`+0.13%` bias, `1.75%` RMS), Diagonal-only GT (`-0.48%` bias, `1.69%` RMS), Non-adjacent (`+0.51%` bias, `2.22%` RMS).
- **Cluster density & local spectral hardening:** Residual magnitude $|e|$ escalates sharply with local absorber crowding and pin-level epithermal share $f_{\text{epi,pin}}$:
  - Block A touching absorber neighbors: `0` neighbors → **`1.49%`** RMS (near MC noise floor), `1` → `1.91%`, `2` → `2.74%`, `3+` → **`3.24%`** RMS (`r(|e|, \text{shadow\_dep}) = +0.427`, `r(|e|, f_{\text{epi,pin}}) = +0.386`).
  - Block A $f_{\text{epi,pin}}$ quartiles: Q1 (`11.9%–13.6%`) `1.30%` RMS → Q4 (`17.3%–33.1%`) `2.90%` RMS (same monotonic pattern in Block B within-regime $\Delta f_{\text{epi,pin}}$: Q1 `1.32%` → Q4 `2.40%` RMS).
- **Stage 3A Figures on Drive (`/content/drive/MyDrive/gd_shadowing/figures/stage3a/`):** `fig1_lambda_scaling.{svg,png}`, `fig2_blockA_physics_vs_N.{svg,png}`, `fig3_gt_and_spectral_residuals.{svg,png}` (300 DPI PNG + vector SVG).

---

## 7. Stage 3B: Physics vs Pure ML (GBDT / MLP / GNN / GP) vs Hybrid Physics+ML Benchmarks (COMPLETE)

Strict zero-leakage benchmark suite (`scripts/run_stage3b_benchmarks.py`, 3 seeds `[42, 102, 202]`, trained strictly on Block A `train_cv` $N \le 12$, 200 runs / 1,380 pins; zero hyperparameter tuning or scaling on Test A, Test B, or Test C).

### 7.1 Eval 1 (In-Dist 5-Fold CV, $N \le 12$) & Eval 2 (Zero-Refit Test A Extrapolation, $N \in \{16, 20, 24\}$)

MC noise floor: **`1.16%`** per-pin RMS, **`42.8 pcm`** assembly $k_\infty$ RMS.

| Model | CV Pin RMS% | CV Max% | CV $k_\infty$ (pcm) | Test A All% | Test A Sym% | Test A Rand% | Test A Clus% | Test A $k_\infty$ (pcm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1: Pure Physics (2-param)** | `1.92` | 7.19% | 98.6 | `2.18` | 1.55% | 1.86% | 2.89% | 242.8 |
| **M2a: Pure GBDT** | `2.84 ± 0.02` | 18.99% | 127.8 | `6.62 ± 0.10` | 3.17% | 3.51% | 10.44% | 511.1 |
| **M2b: Pure MLP** | `3.35 ± 0.07` | 18.05% | 135.6 | `9.67 ± 1.78` | 3.79% | 5.53% | 15.29% | 902.3 |
| **M3: Pure GNN (MPNN)** | `3.65 ± 0.14` | 20.74% | 172.3 | `7.84 ± 0.31` | 6.12% | 5.75% | 10.27% | 961.5 |
| **M4: Pure GP (Matérn-2.5)** | `2.46` | 10.92% | 115.8 | `7.42` | 4.71% | 4.43% | 11.10% | 874.1 |
| **M5a: Hybrid Physics+Ridge** | **`1.60`** | **6.16%** | 101.8 | `2.03` | 1.60% | 1.83% | 2.54% | 349.7 |
| **M5b: Hybrid Physics+GBDT** | `1.62 ± 0.00` | 6.63% | **98.7** | **`1.96 ± 0.01`** | **1.46%** | **1.74%** | **2.53%** | 299.5 |
| **M5c: Hybrid Physics+GNN** | `1.75 ± 0.03` | 7.05% | 101.8 | `2.37 ± 0.11` | 1.63% | 1.72% | 3.34% | **196.2** |

- **Key Finding (Extrapolation & Locality):** Pure ML/GNN/GP collapse on larger $N$ and clusters (`6.62%–9.67%` overall, `10.27%–15.29%` clustered, `511–962 pcm` $k_\infty$). Strictly local, dimensionless residual models (**Hybrid-GBDT `1.96%`**, **Hybrid-Ridge `2.03%`**) cut excess variance above the `1.16%` MC noise floor by `~48%` in CV and beat Pure Physics (`2.18%`) across every Test A family (Symmetric, Random, Clustered). By contrast, **Hybrid-GNN** improves CV (`1.75%`) and achieves the best Test A $k_\infty$ RMS (`196.2 pcm`), but its unbounded sum-aggregation experiences mild degree-shift on $N=24$ clusters (`3.34%`) — confirming that once the physics kernel handles global $N$-body coupling, the residual model should remain strictly local.

### 7.2 Eval 3: Sample Efficiency on Test A (Pin RMS% Mean ± Std Across 3 Subsets)

| Model | $n=1$ | $n=3$ | $n=10$ | $n=25$ | $n=50$ | $n=100$ | $n=200$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: Pure Physics** | 3.82 ± 1.08 | 2.34 ± 0.18 | 2.20 ± 0.01 | 2.20 ± 0.02 | 2.18 ± 0.01 | 2.18 ± 0.01 | 2.18 ± 0.00 |
| **M2a: Pure GBDT** | 50.41 ± 15.75 | 33.95 ± 6.31 | 30.04 ± 5.76 | 17.70 ± 4.70 | 12.96 ± 5.03 | 8.11 ± 0.34 | 6.62 ± 0.10 |
| **M2b: Pure MLP** | 52.34 ± 23.38 | 42.13 ± 16.42 | 30.59 ± 5.06 | 20.40 ± 6.35 | 11.45 ± 0.83 | 10.38 ± 2.48 | 9.67 ± 1.78 |
| **M3: Pure GNN** | 48.17 ± 12.72 | 36.77 ± 14.86 | 30.45 ± 4.09 | 20.96 ± 3.18 | 13.41 ± 3.85 | 9.36 ± 1.53 | 7.84 ± 0.31 |
| **M4: Pure GP** | 56.35 ± 12.10 | 39.45 ± 21.59 | 28.76 ± 13.48 | 28.93 ± 5.30 | 8.55 ± 0.60 | 8.78 ± 0.65 | 7.42 ± 0.00 |
| **M5a: Hybrid-Ridge** | **3.67 ± 0.92** | 2.39 ± 0.34 | **2.01 ± 0.10** | **1.94 ± 0.11** | **2.09 ± 0.12** | 2.08 ± 0.05 | 2.03 ± 0.00 |
| **M5b: Hybrid-GBDT** | 4.03 ± 1.24 | **2.29 ± 0.05** | 2.14 ± 0.10 | 2.16 ± 0.09 | 2.11 ± 0.04 | **2.06 ± 0.04** | **1.96 ± 0.01** |
| **M5c: Hybrid-GNN** | 4.08 ± 1.30 | 2.83 ± 0.46 | 2.75 ± 0.19 | 3.29 ± 0.51 | 3.28 ± 0.20 | 2.60 ± 0.17 | 2.37 ± 0.11 |

- **~100× Data Efficiency:** At **$n=1$** layout, Pure Physics (`3.82%`) and Hybrid-Ridge (`3.67%`) already outperform every Pure ML/GNN/GP model trained on all **$n=200$** layouts (`6.62%–9.67%`). By **$n=3$**, Physics (`2.34%`) and Hybrid-GBDT (`2.29%`) converge within `~0.3 pp` of full-dataset accuracy.

### 7.3 Eval 4: OOD Regime Transfer Across All 11 Regimes (B01–B11, 9 Held-Out Runs / Regime)

- **Zero-Shot on Host-Lattice Perturbations (B04–B09, 0 target poisoned runs):** Clean-lattice two-group $\bar{\phi}_2$-scaling ($s_0 = s_{0,\text{nom}}\,\bar{\phi}_2/\bar{\phi}_{2,\text{nom}}$) transfers zero-shot with **`3.68%`** mean RMS for Pure Physics (`1.81%` B04, `2.09%` B05, `2.22%` B07, `2.17%` B08, `6.78%` B09) and **`3.71%`** for Hybrid-GBDT (`1.78%` B04, `1.95%` B07, `6.45%` B06), versus `8.62%` Pure GBDT and `10.83%` Pure GNN. Absorber composition changes (B01–B03, B10 $\text{Er}_2\text{O}_3$, B11 $\text{B}_4\text{C}$) are naturally blind to the new absorber's $s_0$ at zero-shot (`7%–138%`).
- **1-Shot Anchor Recalibration (single 12-pin anchor `*_n12_anchor_stage1`; residual ML/GNN kept 100% FROZEN):**
  - **Test B (all 9 regimes):** **Hybrid-GBDT `2.01%`** (`1.99%` with 1-param affine-$\lambda$; `207 pcm` $k_\infty$) < Hybrid-Ridge `2.13%` < Pure Physics `2.29%` (`2.17%` affine-$\lambda$) < Hybrid-GNN `2.56%` $\ll$ Pure GBDT `5.20%` < Pure GP `5.79%` < Pure MLP `7.38%` < Pure GNN `7.68%`.
  - **Test C (B10 $\text{Er}_2\text{O}_3$ & B11 non-fissile $\text{B}_4\text{C}$):** **Hybrid-GBDT `1.94%`** (`2.17%` Erbia, `1.70%` $\text{B}_4\text{C}$) < Pure Physics `2.02%` (`2.41%`, `1.64%`) < Hybrid-Ridge `2.36%` < Hybrid-GNN `2.58%` $\ll$ Pure MLP `10.71%`, Pure GBDT `11.49%`, Pure GNN `12.09%`, Pure GP `14.09%` (**6×–7× improvement** over Pure ML/GNN/GP).
  - **All 11 OOD regimes combined (1-shot 2-param):** **Hybrid-GBDT `2.00%` (`291 pcm`)** beats Pure Physics (`2.24%`, `293 pcm`) and Hybrid-Ridge (`2.17%`, `314 pcm`) with zero ML retraining, outperforming 1-shot-scaled Pure ML/GNN/GP (`6.34%–8.48%`, `447–760 pcm`) by **3.2×–4.2×**.
- **Stage 3B Figures on Drive (`/content/drive/MyDrive/gd_shadowing/figures/stage3b/`):** `fig1_sample_efficiency.{svg,png}`, `fig2_extrapolation_breakdown.{svg,png}`, `fig3_ood_regime_transfer.{svg,png}` (300 DPI PNG + vector SVG).

---

## 8. Stage 3C: Hybrid Residual Ablation & Fast 10,000-Layout Screening Benchmark (COMPLETE)

Zero new OpenMC runs. Executed strictly under the locked Stage 3B zero-leakage protocol (`scripts/run_stage3c_ablation_screening.py`, importing Stage 3B kernel/preprocessing directly; vectorized 264-pin evaluation verified to `0.00e+00` max abs error vs Stage 3B on Test A; 3 seeds `[42, 102, 202]`).

### 8.1 Hybrid Residual Feature Ablation (A0–A3) & Permutation Importance (A4)

MC noise floor: **`1.16%`** per-pin RMS. All residual weights trained strictly on Block A `train_cv` ($N \le 12$, 200 runs) and kept 100% frozen for Test A and 1-shot OOD (11 regimes).

| Feature Subset | Model | Feats | 5-Fold CV | Test A All | Test A Clus | All-11 OOD (1-Shot) |
|---|---|---:|---:|---:|---:|---:|
| **A0: Pure Physics** | Physics | 0 | 1.92% | 2.18% | 2.89% | 2.24% |
| **A1: GT adjacency only** | Ridge | 5 | 1.86% | 2.06% | 2.74% | 2.17% |
| **A1: GT adjacency only** | GBDT | 5 | 1.86% | 2.06% | 2.75% | 2.17% |
| **A2: Cluster / shadowing only** | Ridge | 8 | 1.63% | 2.00% | **2.51%** | 2.18% |
| **A2: Cluster / shadowing only** | GBDT | 8 | 1.64% | 2.02% | 2.64% | **2.00%** |
| **A3: Full local Hybrid (GT + Cluster)** | Ridge | 16 | **1.60%** | 2.03% | 2.54% | 2.17% |
| **A3: Full local Hybrid (GT + Cluster)** | GBDT | 16 | 1.62% | **1.96%** | 2.53% | **2.00%** |

- **A4 Permutation Feature Importance (Hybrid-GBDT, 30 repeats, $\Delta$ Pin RMS%):**
  - **By feature group:** Cluster / shadowing (`8f`: CV `+0.272 ± 0.015 pp`, Test A `+0.240 ± 0.019 pp`) > GT × shadowing interactions (`2f`: CV `+0.093 ± 0.011 pp`, Test A `+0.145 ± 0.018 pp`) > Boundary distance (`1f`: CV `+0.036 pp`, Test A `+0.059 pp`) > Pure GT adjacency (`5f`: CV `+0.020 pp`, Test A `+0.016 pp`).
  - **Top individual features:** `n_r2_abs` (`+0.386 pp` CV / `+0.537 pp` Test A, gain `0.225`), `touch_abs_x_shad_dep` (`+0.113 / +0.180 pp`), `ortho_gt_x_shad_dep` (`+0.074 / +0.103 pp`), `local_shad_frac` (`+0.043 / +0.022 pp`), `n_touch_abs` (`+0.042 / +0.095 pp`), and `dist_edge_norm` (`+0.035 / +0.060 pp`).
  - **Physical takeaway:** Local absorber crowding / spectral hardening accounts for the largest residual reduction (`A0 → A2`), while guide-tube water moderation acts synergistically—especially via `ortho_gt_x_shad_dep`—to yield the best overall extrapolation and OOD balance (`A3` GBDT: `1.96%` Test A, `2.53%` Clustered, `2.00%` All-11 OOD).

### 8.2 Test A Layout Ranking Fidelity (36 Layouts; Fixed-$N$ Mean Across $N \in \{16, 20, 24\}$)

| Model | Pooled $\rho(W)$ | Pooled Top-5 ($W$) | Pooled $\rho(k_\infty)$ | Fixed-$N$ $\rho(W)$ | Fixed-$N$ Top-5 ($W$) | Fixed-$N$ Top-1 Regret ($W$ / $k_\infty$) |
|---|---:|---:|---:|---:|---:|---:|
| **M1: Pure Physics** | **0.9995** | **5.0/5** | 0.9990 | **0.9977** | **5.00/5** | **0.00% / 0.0 pcm** |
| **M5a: Hybrid-Ridge** | **0.9995** | **5.0/5** | **0.9995** | **0.9977** | **5.00/5** | **0.00% / 0.0 pcm** |
| **M5b: Hybrid-GBDT** | **0.9995** | **5.0/5** | **0.9995** | **0.9977** | **5.00/5** | **0.00% / 0.0 pcm** |
| **M2a: Pure GBDT** | 0.9912 | 5.0/5 | 0.9915 | 0.9852 | 5.00/5 | 0.00% / 0.0 pcm |
| **M3: Pure GNN** | 0.9880 | 4.3/5 | 0.9886 | 0.9448 | 4.56/5 | 0.99% / 218.4 pcm |
| **M4: Pure GP** | 0.9889 | 4.0/5 | 0.9897 | 0.9627 | 4.00/5 | 0.00% / 0.0 pcm |

- Physics and Hybrid models achieve exact `1.0000` Spearman $\rho$ within $N=16$ and $N=24$ (`0.9930` within $N=20$), `5/5` Top-5 hits, and `0.0 pcm` Top-1 regret, whereas Pure GNN drops to `0.9448` fixed-$N$ $\rho$ (`218.4 pcm` regret) and Pure GP misses 1 of the Top-5 layouts on every $N$.

### 8.3 Fast 10,000-Layout $N=16$ Screening & Throughput Benchmark

Screened 10,000 unique valid $N=16$ layouts respecting all 25 guide-tube exclusions: the **exhaustive 2,628 octant-symmetric ($D_4$) designs** (`C(27,2) + 27·C(12,2) + C(12,4)`) plus **7,372 unconstrained candidates** (`5,372` uniform random, `1,000` clustered, `1,000` dispersed).

- **Wall-Clock Throughput (Colab 2-vCPU) vs Stage 2 OpenMC (`156 s/run` on 8-core High-RAM CPU → `433.3 h` / `18.06 days` for 10,000 runs):**
  - **Pure Physics (batched 10k):** **`0.126 s`** (`0.0126 ms/layout`, **`12.4 × 10⁶×`** speedup; unbatched sequential Python loop: `0.0693 ms/layout`).
  - **Hybrid-GBDT 1-seed (10k):** **`0.648 s`** (`0.0648 ms/layout`, **`2.41 × 10⁶×`** speedup).
  - **Hybrid-GBDT 3-seed ensemble (10k):** **`1.257 s`** (`0.1257 ms/layout`, **`1.24 × 10⁶×`** speedup).
  - Cross-model agreement across all 10,000 layouts: Pure Physics vs Hybrid-GBDT Spearman $\rho = \mathbf{0.9988}$ (`49/50` Top-50 overlap).
- **Predicted $N=16$ Shadowing Envelope & Extreme Layouts:**
  - **All 10,000 layouts:** Total Gd worth `0.04183 – 0.11387` (`63.3%` of max / `172.2%` of min), reactivity worth $\Delta k_\infty$ **`7,432 – 20,234 pcm`** (**`12,801 pcm`** spread).
  - **Exhaustive 2,628 octant-symmetric ($D_4$):** $\Delta k_\infty$ **`10,480 – 20,234 pcm`** (`9,753 pcm` spread, `48.2%` of max).
  - **Top-ranked (global min-shadowing — octant-symmetric $D_4$):** $\Delta k_\infty = \mathbf{20,233.5\text{ pcm}}$ ($k_\infty = 1.20545$, **`94.52%`** shadowing efficiency), **`16/16`** orthogonal GT-adjacent pins, **`0`** touching pairs, `3.15`-pitch mean NN spacing (all 25 of the Top-25 overall layouts are octant-symmetric $D_4$ with `0` touching/Moore pairs and `16/16` Moore GT adjacency).
  - **Worst-ranked (global max-shadowing — compact 4×4 corner cluster):** $\Delta k_\infty = \mathbf{7,432.2\text{ pcm}}$ ($k_\infty = 1.33347$, **`37.84%`** shadowing efficiency), `2/16` ortho GT pins, **`23`** touching pairs, `1.00`-pitch mean NN spacing.
- **Stage 3C Figure on Drive (`/content/drive/MyDrive/gd_shadowing/figures/stage3c/`):** `fig1_ablation_and_screening.{svg,png}` (`3055×1563` 300-DPI PNG + vector SVG, visually verified).

---

## 9. Pre-Submission Novelty Audit & Manuscript Drafting (Phases 1 & 2 COMPLETE)

- **Novelty, Scoop & Literature Positioning Audit (`results/novelty_audit_report.md`):** 5-track search audit (cutoff December 2026) + independent Crossref/arXiv verification pass confirmed **zero exact scoops** across all 5 core claims and selected ***Annals of Nuclear Energy* (Elsevier)** as primary target journal.
- **Manuscript Phase 1 (`75f1212`):** Programmatically generated `manuscript/locked_metrics.md` (`generate_locked_metrics.py`), 28-entry verified `manuscript/references.bib`, and complete `elsarticle` table/figure scaffold.
- **Manuscript Phase 2 (Full Journal Prose, Vector PDFs & Static Consistency Audit):**
  - `manuscript/main.tex`: Full publication-grade *Annals of Nuclear Energy* manuscript (~7,711 total words excluding tables/equations; 212-word abstract $\le 250$; 1,020-word Introduction; 5 verified Elsevier highlights `[79, 81, 81, 83, 84]` chars $\le 85$; complete two-group Green's function derivation in 13 numbered equations; full Section 3 methodology & Section 4.1–4.5 results/discussion; Section 5 limitations & Section 6 conclusions; Elsevier back-matter).
  - **Static & Consistency Audit (100% PASS):** `28/28` BibTeX entries cited (`0` missing, `0` uncited), `51` labels / `32` refs (`0` missing), `54/54` balanced environments, `0` brace imbalance, `0` unescaped `&`/`_`, `0` stray backticks, `0` TODO/blueprint strings, `0` table column mismatches across all 7 tables, `78/78` key locked metrics verified verbatim, and all **5/5 novelty-audit framing safeguards** verified in prose.
  - **Vector PDF Figures (Colab `rsvg-convert`):** All 7 vector `.pdf` figures exported cleanly to Google Drive `/content/drive/MyDrive/gd_shadowing/figures/manuscript_pdf/` totaling **764.0 KB (0.75 MB)** (`stage3a_fig1` 52.1 KB, `stage3a_fig2` 51.9 KB, `stage3a_fig3` 322.2 KB, `stage3b_fig1` 34.6 KB, `stage3b_fig2` 56.9 KB, `stage3b_fig3` 63.5 KB, `stage3c_fig1` 182.8 KB).

---

## 10. Revision Step 1: Zero-OpenMC Statistical, Baseline & Physics-Consistency Audit (COMPLETE)

Executed `scripts/run_revision_step1_audit.py` on Colab CPU (`256.1 s`, zero new OpenMC runs, zero leakage; saved to `results/revision_step1_audit.json`, `192.2 KB`, 10,000 bootstrap replicates `seed=20260501`):

- **M1 — LORO $\lambda(f_{\text{epi}})$ Scaling & Parameter Uncertainties:**
  - Across **11 fissile regimes**: $\lambda = 0.2902 + 0.6002(1-f_{\text{epi}})^2$, bootstrap 95% CIs `a: [0.1687, 0.3915]` (strictly $>0$), `b: [0.4432, 0.7684]`; **LORO $R^2 = 0.8000$** (RMSE `0.0251`, vs through-origin LORO $R^2 = 0.3749$). Across **10 Gd regimes**: `a = 0.2391 [0.0973, 0.3610]`, `b = 0.6679 [0.4890, 0.8776]`; **LORO $R^2 = 0.8048$** (RMSE `0.0232`, vs origin LORO $R^2 = 0.5724$).
  - Strictly **LORO 1-param affine** OOD transfer (using target anchor $f_{\text{epi}}$, explicitly 1-shot not zero-shot): `gd10_loro` yields Test B `2.21%` (Pure Physics) / `2.03%` (Hybrid-GBDT), Test C `3.87%` / `3.64%`, All-11 `2.51%` / `2.32%` (`fissile11_loro`: Test B `2.23%` / `2.02%`, All-11 `2.55%` / `2.34%`).
  - Jacobian Gauss-Newton and layout-clustered SEs & $(s_0, \lambda)$ correlations (`+0.558` to `+0.727`) tabulated for all 12 regimes (nominal: $s_0 = 0.007250 \pm 0.000005$ GN / `0.000006` clustered; $\lambda = 0.7097 \pm 0.0017$ GN / `0.0024` clustered).
- **M2 — Stronger Baselines & Matched 1-Shot Capacity:**
  - **Empirical free-decay-length kernels:** Naive min-image $\exp(-d_{\text{refl}}/L_{\text{eff}})$ (3–4 params) fails (`12.12%–12.18%` CV, `17.30%–17.42%` Test A); even a strong 4-parameter **full 36-image reflective sum + signed flat-mode $c_0$** ($L_{\text{eff}}=1.698\text{ cm}$, $c_0=-0.0109$) reaches only `2.58%` CV / `4.14%` Test A (`5.99%` Clustered, `462.7 pcm`) — nearly **2× worse** than the exact 2-parameter two-group Green's kernel (`1.92%` CV / `2.18%` Test A / `2.89%` Clustered / `242.8 pcm`).
  - **Direct Pure GBDT + Kernel Features control (no multiplicative residual):** CV `1.68%` (`log_a`, pure HP), but Test A degrades to `2.99%` (`4.58%` Clustered) and 1-shot frozen OOD collapses to `4.98%` All-11 (`13.70%` Test C; `5.33%` / `6.83%` even with +2-param log-linear recalibration), proving the multiplicative residual form $\hat a_i = a_{i,\text{phys}}(1+\hat r_i)$ is structurally essential.
  - **Matched 2-param log-linear 1-shot recalibration for Pure ML/GNN/GP:** Improves Pure GBDT (`6.34% → 5.14%` All-11, Test C `11.49% → 6.57%`) and Pure GP (`7.30% → 5.37%`, Test C `14.09% → 6.11%`), but every Pure ML/GNN/GP model (`5.14%–8.16%`, `456–839 pcm`) remains **2.6×–4.1× worse** than 100%-frozen Hybrid-GBDT (`2.00%`, `291 pcm`).
- **M3 — Layout-Level Paired Cluster Bootstrap (10,000 reps), Signed Bias & Worst-Pin Errors:**
  - **`Hybrid-GBDT - Pure Physics`:** CV `-0.296 pp [-0.369, -0.223]` ($p=1.0\times10^{-4}$), Test A All `-0.214 pp [-0.350, -0.064]` ($p=0.0102$), Test A Clustered `-0.354 pp [-0.646, -0.017]` ($p=0.0532$), All-11 OOD 1-shot `-0.241 pp [-0.372, -0.120]` ($p=9.0\times10^{-4}$).
  - **`Hybrid-Ridge - Pure Physics`:** Significant on CV (`-0.314 pp`, $p=1.0\times10^{-4}$), **not** significant on Test A All (`-0.146 pp [-0.347, +0.068]`, $p=0.209$), Test A Clustered (`p=0.191`), or All-11 OOD (`p=0.558`).
  - **`Hybrid-GBDT - Hybrid-GNN`:** Significant on Test A All (`-0.211 pp [-0.390, -0.046]`, $p=0.028$), Test A Clustered (`-0.548 pp [-0.853, -0.297]`, $p=7.0\times10^{-4}$), and All-11 OOD (`-0.453 pp [-0.603, -0.246]`, $p=1.0\times10^{-4}$).
  - **Signed $\sum a_i$ bias & unfitted-$w_{2\text{G}}$ cancellation on Test A:** Exact-$a$ unfitted-$w_{2\text{G}}$ bias is `-168.2 pcm` (`184.9 pcm` RMS). Pure Physics (`+0.060%` $\sum a_i$ bias → `-38.6 pcm`, total `-206.8 pcm`), Hybrid-GBDT (`+0.550%` → `-106.3 pcm`, total `-274.5 pcm` / `299.5 pcm` RMS), Hybrid-Ridge (`+0.814%` → `-153.8 pcm`, total `-322.1 pcm` / `349.7 pcm` RMS), whereas Hybrid-GNN (`-0.427%` → `+53.9 pcm`) partially cancels `-168.2 pcm` to `-114.3 pcm` (`196.2 pcm` RMS). Worst-pin Test A max error: Hybrid-Ridge `6.92%`, Hybrid-GBDT `7.08%`, Pure Physics `8.59%`, Hybrid-GNN `10.14%`, vs Pure ML/GNN/GP `30.62%–46.62%`.
- **M5 & M7 — Reactivity ($\Delta\rho$) Accounting & Physics Consistency:**
  - **10,000-layout $N=16$ envelope:** All 10k $\Delta k_\infty \in [7{,}432.2, 20{,}233.5]\text{ pcm}$ (spread `12,801.3`) and true reactivity $\Delta\rho = (1/k_\infty - 1/k_0)\times 10^5 \in [3{,}959.1, 11{,}922.9]\text{ pcm}$ (spread **`7,963.8 pcm`**); exhaustive 2,628 $D_4$: $\Delta k_\infty$ spread `9,753.2 pcm`, $\Delta\rho \in [5{,}713.4, 11{,}922.9]\text{ pcm}$ (spread **`6,209.5 pcm`**). Block A $N=24$ Stage 1 pair: $\Delta k_\infty = +7,558.6\text{ pcm}$, $\Delta\rho = +5,531.2\text{ pcm}$ (Block A $N=24$ mean: $\Delta k_\infty = +11,453.3\text{ pcm}$, $\Delta\rho = +7,991.1\text{ pcm}$).
  - **Mode-cutoff & form-factor invariance:** Converged to `<0.001 pp` by $M=60$ (`M=60` vs `80` vs `100`: CV `1.915%`, Test A `2.176%–2.177%`); disk $2J_1(qr)/(qr)$ vs surface-ring $J_0(qr)$ shifts CV/Test A by `<=0.012 pp`.
  - **Positivity & conditioning:** Strictly positive-definite and well-conditioned across all 354 poisoned runs ($\lambda_{\min} = 0.7920$, $\kappa_{\max} = 3.50$, $\min a_i = 0.00150$) and all 10,000 screened $N=16$ layouts ($\lambda_{\min} = 0.8028$, $\kappa_{\max} = 3.46$, $\min a_{i,\text{hyb}} = 0.00185$).
  - **Clean $p_i$ spread & 2G worth split:** Nominal 264-pin $p_i \in [0.9239, 1.0745]$ (`std = 0.0418`, `CV = 4.18%`). Exact 2×2 flat-mode fast/epithermal worth is $w_1 = k_{0,2\text{G}} = 1.4071$ vs thermal $w_2 = 1.7770$ (`ratio = 0.7919`); using $w_1$ for Gd epithermal absorptions overshoots Test A bias from `-168.3` to `+459.5 pcm` because Gd resonances (1–30 eV) sit below $^{238}\text{U}$ capture (whereas $w_1+w_2$ improves $^{167}\text{Er}$ `219.1 → 114.7 pcm` and $1/v$ $^{10}\text{B}$ `1095.7 → 494.9 pcm`).
- **M8 — Noise Floor 95% CIs & Propagated EVR%:**
  - Pooled `1.1602%` pin noise floor: $\chi^2(\text{df}=87)$ CI `[1.0105%, 1.3624%]`, pin-bootstrap `[0.9792%, 1.3350%]`, pair-clustered bootstrap `[0.9515%, 1.3300%]` (inflation `1.1735×`, pair-clustered CI `[1.0166, 1.2860]`).
  - Propagated excess-variance reduction (pair-clustered 95% CI): CV Hybrid-Ridge `47.5% [40.0%, 58.1%]`, CV Hybrid-GBDT `45.1% [37.9%, 55.1%]`, Test A Hybrid-GBDT `26.1% [23.1%, 29.8%]`.

---

## 11. Revision Step 2: 13 Targeted OpenMC Verification Runs — M4 & M6 (COMPLETE)

Executed `scripts/run_revision_step2_openmc.py` on Colab Pro 8-core High-RAM CPU (OpenMC 0.16.0, ENDF/B-VIII.0, identical Stage 2 settings: `20,000` particles/batch, `30` inactive, `100` active = `2M` active histories/run; `26M` new active histories, `2,014.8 s` / `33.6 min` OpenMC wall time, `155.0 s/run` mean). All 13 raw JSON checkpoints saved to `/content/drive/MyDrive/gd_shadowing/dataset/revision_step2/`, summary saved to `results/revision_step2_openmc_verify.json` (`44.5 KB`, SHA-256 verified):

### 11.1 Part A (M4): 6 Nominal HFP 8% Gd ($N=16$) Screening Extremes & Top-End Verification

| Run ID | Role | MC $k_\infty \pm 1\sigma$ | MC $\sum a_i$ | Phys Pin% | Hyb Pin% | MC $\Delta k_\infty$ (pcm) | Hyb $\Delta k_\infty$ (err) | MC $\Delta\rho$ (pcm) | Hyb $\Delta\rho$ (err) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `V01_screen_top1_D4` | Rank #1 (Best $D_4$) | `1.20651 ± 65.3` | `0.11309` | 1.46% | **1.35%** | 20,128.2 | 20,233.5 (`+105.3`) | 11,850.5 | 11,922.9 (`+72.4`) |
| `V02_screen_top2_D4` | Rank #2 ($D_4$) | `1.20760 ± 62.5` | `0.11321` | 1.48% | **1.43%** | 20,018.7 | 20,216.0 (`+197.2`) | 11,775.4 | 11,910.9 (`+135.5`) |
| `V03_screen_top3_D4` | Rank #3 ($D_4$) | `1.20831 ± 59.3` | `0.11295` | 1.47% | **1.34%** | 19,947.9 | 20,206.8 (`+258.9`) | 11,726.8 | 11,904.6 (`+177.7`) |
| `V04_screen_best_nonD4` | Best non-$D_4$ (unc.) | `1.21356 ± 64.5` | `0.10923` | 1.37% | **1.34%** | 19,422.6 | 19,508.2 (`+85.6`) | 11,368.6 | 11,426.8 (`+58.2`) |
| `V05_screen_worst_D4` | Worst $D_4$ | `1.30174 ± 71.3` | `0.05987` | 3.36% | **2.59%** | 10,604.5 | 10,480.8 (`-123.7`) | 5,786.7 | 5,713.7 (`-73.0`) |
| `V06_screen_worst_cluster` | Worst 4×4 corner | `1.33610 ± 64.3` | `0.04196` | 2.95% | **2.27%** | 7,168.9 | 7,432.0 (`+263.1`) | 3,811.3 | 3,959.0 (`+147.7`) |

- **Pooled accuracy (6 layouts, 96 pins):** Hybrid-GBDT beats Pure Physics on **6/6 layouts** — pooled Pin RMS **`1.79%`** vs `2.17%`, $\Delta\rho$ RMS **`119.5 pcm`** (`186.6 pcm` $k_\infty$) vs `125.0 pcm` (`187.9 pcm`).
- **Envelope validation (`V01 - V06`):** OpenMC truth $\Delta k_\infty$ spread **`12,959.3 pcm`** vs Hybrid-GBDT **`12,801.5 pcm`** (`-1.2%`); true reactivity $\Delta\rho$ spread **`8,039.2 pcm`** vs **`7,963.9 pcm`** (`-0.94%`).
- **Exact ranking & top-end discrimination:** Exact `6/6` monotonic $k_\infty$ ordering (`V01 < V02 < V03 < V04 < V05 < V06`, $\rho(k_\infty) = 1.0000$; $\rho(W) = 0.9429$ Hybrid-GBDT vs `0.8286` Physics due to `V01`/`V02` $\sum a_i$ differing by only `-0.11%`, inside MC noise). Top-3 $D_4$ layouts (`V01`–`V03`) form a near-degenerate optimum plateau (`71–180 pcm`, `0.82–2.04σ`), while all three decisively beat the best unconstrained non-$D_4$ design (`V04`) by **`+525` to `+705 pcm`** (`+5.99σ` to `+7.68σ`; `V01 - V04` $\Delta\rho = +481.9\text{ pcm}$ MC vs `+496.1 pcm` Hybrid-GBDT).

### 11.2 Part B (M6): Causal Fissile-$^{10}\text{B}$ Control & Non-Fissile 5.0 wt% $\text{B}_4\text{C}$ (7 Runs)

Material parity verified to machine precision (`B10` rel diff `0.00e+00`, `U235` rel diff `0.00e+00`, `5 wt% / 2 wt% B10` ratio `2.5000`).

| Regime | Runs | $f_{\text{epi}}$ | $(1-f_{\text{epi}})^2$ | $s_0$ | $\lambda \pm \text{SE}_{\text{GN}}$ | Eq. (18) $\lambda$ | Resid vs Eq. (18) | Fit Pin% | Exact-$a$ $w_2$ bias (pcm) | Exact-$a$ $w_1+w_2$ bias (pcm) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **B1: Fissile $\text{UO}_2 + \text{matched }^{10}\text{B}$ (900 K)** | 4 | 0.2482 | 0.5652 | 0.004997 | **`0.6704 ± 0.0068`** | 0.6294 | **`+0.0410`** (`+1.6σ`) | **1.06%** | **`-79.6`** | `+531.8` |
| **B11 ref: Non-fissile $\text{Al}_2\text{O}_3 + 2\text{ wt\% B}_4\text{C}$ (matched-4)** | 4 | 0.2269 | 0.5977 | 0.005825 | `0.4456 ± 0.0073` | 0.6490 | **`-0.2033`** (`-8.1σ`) | 1.39% | **`-1,217.4`** | `-544.5` |
| **B11 ref: Non-fissile $\text{Al}_2\text{O}_3 + 2\text{ wt\% B}_4\text{C}$ (all-10)** | 10 | 0.2276 | 0.5966 | 0.005806 | `0.4369 ± 0.0054` | 0.6482 | `-0.2114` (`-8.4σ`) | 1.48% | `-907.5` | `-393.7` |
| **B2: Non-fissile $\text{Al}_2\text{O}_3 + 5\text{ wt\% B}_4\text{C}$ (600 K)** | 3 | 0.3352 | 0.4420 | 0.008794 | `0.5287 ± 0.0078` | 0.5555 | `-0.0268` (`-1.1σ`) | 1.99% | **`-1,990.6`** | `-213.2` |
| **B11 ref: Non-fissile $\text{Al}_2\text{O}_3 + 2\text{ wt\% B}_4\text{C}$ (matched-3)** | 3 | 0.2272 | 0.5971 | 0.005830 | `0.4464 ± 0.0072` | 0.6486 | `-0.2022` (`-8.1σ`) | 1.37% | `-1,590.7` | `-722.5` |

- **Causal Proof (B1 vs B11 matched-4):** Keeping the **exact same $^{10}\text{B}$/$\text{B}_4\text{C}$ atom density** (`6.3936e-4 atom/b-cm`) and pellet radius while restoring the fissile 4.5 wt% $\text{UO}_2$ matrix causes $\lambda$ to jump by **`\Delta\lambda = +0.2248`** (`0.4456 -> 0.6704`, back onto the fissile Eq. (18) scaling band at `+0.0410` residual, `1.06%` fit RMS at the MC floor) and collapses the unfitted-$w_2$ $k_\infty$ bias by **`+1,137.8 pcm`** (`-1,217.4 -> -79.6 pcm`). This causally proves that `B11`'s breakdown arises from **local fission-source removal**, not $^{10}\text{B}$'s $1/v$ capture cross section.
- **Loading Dependence of Non-Fissile $\text{B}_4\text{C}$ (B2: 5.0 wt% vs B11: 2.0 wt%):** Raising $\text{B}_4\text{C}$ loading `2.5×` deepens the unfitted-$w_2$ $k_\infty$ bias (`-1,590.7 -> -1,990.6 pcm`), raises $s_0$ by `+51%` (`0.00583 -> 0.00879`), hardens $f_{\text{epi}}$ (`0.227 -> 0.335`), and raises $\lambda$ from `0.446` to `0.529` (still well below fissile `0.670` and nominal `0.710`, reflecting the competition between a fixed per-pin fission-source hole and a stronger absorption sink).
- **1-Shot Anchor Transfer (`n12_anchor`):** On `B1` (`fissile_B10`), Pure Physics achieves **`1.17%`** held-out Pin RMS (at the MC noise floor) vs `1.94%` Frozen Hybrid-GBDT; on `B2` (`5% B4C`, extreme $f_{\text{epi}} = 0.335$), Pure Physics achieves `2.31%` vs `3.28%` Frozen Hybrid-GBDT (confirming that once an unseen absorber has negligible residual structure or extreme black-rod spectral hardening far beyond the training range, 2-param Physics alone already operates near optimal accuracy).

---

## 12. Revision Step 3: Final Referee-Hardened Manuscript, Figure Polish & Overleaf Package (COMPLETE)

Closed all remaining Q1 referee items (`M1–M9`, `m1–m8`, `w1–w8`) across `manuscript/scripts/generate_locked_metrics.py`, `manuscript/locked_metrics.md`, `manuscript/scripts/export_manuscript_figures.py`, `manuscript/main.tex`, and `manuscript_overleaf.zip`:

- **Single Source of Truth (`manuscript/locked_metrics.md`):** Regenerated programmatically from all 5 locked JSONs (`stage3{a,b,c}_*.json`, `revision_step1_audit.json`, `revision_step2_openmc_verify.json`) locking the complete **374-run, 762M-history** OpenMC benchmark (`435 lines`).
- **Polished Native Matplotlib Vector PDFs (8/8 Visually Audited via `pdftoppm -png -r 150`):**
  - `graphical_abstract.pdf`: Fixed `MC 1.16%` spacing; Step 3 plotted in true reactivity $\Delta\rho$ (`8.0k pcm Δρ`, `12.8k Δk∞`).
  - `stage3a_fig1_lambda_scaling.pdf`: Removed undocumented `294 K ref. 0.930` line; overlaid causal fissile `UO2+10B` (`B1`, $\Delta\lambda = +0.225$) and `5% B4C` (`B2`); legend reports LORO $R^2 = 0.800$; Panel `b` shows residuals against the 11-fissile affine law.
  - `stage3a_fig2_blockA_physics_vs_N.pdf` & `stage3b_fig{1,3}`: Stripped internal jargon (`A5`, `train_cv`) and unified `Hybrid-Ridge` / `Hybrid-GBDT` / `Hybrid-GNN` naming.
  - `stage3a_fig3_gt_and_spectral_residuals.pdf`: Fixed full-precision nominal refit so panel `a` biases (`-0.24%`, `-0.46%`, `+0.76%` for A; `+0.13%`, `-0.48%`, `+0.51%` for B) match `locked_metrics.md` and `main.tex` to `0.00%`.
  - `stage3c_fig1_ablation_and_screening.pdf`: Panel `b` plotted in true reactivity $\Delta\rho$ with OpenMC-verified `V01` (`11,851 pcm`) and `V06` (`3,811 pcm`) diamond markers and `8,039 pcm` spread.
- **Manuscript (`manuscript/main.tex`, Elsevier `5p,times,twocolumn`):**
  - Integrated M1–M9 and m1–m8: LORO $R^2$ (`0.800`/`0.805`) & bootstrap CIs, Table 2 $(s_0,\lambda)$ SEs & correlations, strictly LORO Table 6 OOD rows, Controls C1 (4-param 36-image empirical exp. kernel) & C2 (Direct GBDT + 16 kernel features), matched 2-param log-linear 1-shot Pure ML, layout-level paired cluster bootstrap Table 5, exact Test A unfitted-$w_{2\text{G}}$ signed-bias breakdown & worst-pin max errors, OpenMC verification Table 9 (`V01–V06`), causal fissile-$^{10}\text{B}$ (`B1`) & 5 wt% $\text{B}_4\text{C}$ (`B2`) results, 5 physics-consistency checks, noise-floor & EVR% CIs, strict $\Delta\rho$ vs $\Delta k_\infty$ accounting, fast-group downscatter fraction terminology, and compact Model/Feature Specification Table 1.
  - **Static Audit (100% PASS):** 223-word abstract ($\le 250$), 5 highlights `[76, 75, 80, 77, 79]` chars ($\le 85$), `28/28` verified citations (`0` undefined/`0` uncited), `0` undefined cross-references, `10/10` top-captioned `table*` floats, `8/8` vector PDF figures, `\raggedbottom`, `\FloatBarrier` before Limitations & References, `0` internal jargon hits, `0` stray backticks.
- **Turnkey Overleaf Archive:** Rebuilt `manuscript_overleaf.zip` (`406.7 KB`, gitignored) containing `main.tex`, `references.bib`, and all 8 native vector PDFs at zip root.

---

## 13. Revision Step 4 — Final Zero-OpenMC Controls, Statistical Reconciliation & Manuscript Polish (COMPLETE)

Executed `scripts/run_revision_step4_controls.py` on Colab CPU (`results/revision_step4_controls.json`, `82,344 bytes`, SHA-256 `24c60b99...`) with zero new OpenMC simulations, updated `manuscript/scripts/generate_locked_metrics.py` & `manuscript/locked_metrics.md` (`514 lines`), and applied final surgical polish to `manuscript/main.tex`:

- **Table 4 vs. Table 5 Reconciliation & Holm--Bonferroni (`N2`, `N3`):**
  - Reported 3-seed ensemble pin RMS% alongside 3-seed mean $\pm$ std in Table 4 (`Hybrid-GNN`: CV `1.75 ± 0.03 (1.68)%`, Test A `2.37 ± 0.11 (2.17)%`, Clustered `3.34 (3.08)%`; `Hybrid-GBDT`: `1.62 (1.62)%` CV, `1.96 (1.96)%` Test A).
  - Expanded Table 5 to 17 paired layout-cluster bootstrap/permutation comparisons (including `Hybrid-GBDT - Control C2` across CV, Test A All, Test A Clustered, and All-11 OOD frozen/`+1p scale`) with Holm--Bonferroni $p_{\text{adj}}$ and `< 1.0e-4` floor reporting. Hybrid-GBDT survives 17-test Holm correction against Pure Physics on CV ($p_{\text{adj}}=0.0017$) and OOD ($p_{\text{adj}}=0.0117$), against Hybrid-GNN on Clustered ($p_{\text{adj}}=0.0110$) and OOD ($p_{\text{adj}}=0.0017$), and against Control C2 on Test A All/Clustered/OOD ($p_{\text{adj}} \le 0.0077$); Test A All vs. Pure Physics is $p=0.0088$ ($p_{\text{adj}}=0.0704$) and Test A Clustered ($p=0.0564$, $p_{\text{adj}}=0.282$) is framed as suggestive/borderline.
  - Added joint layout + MC-floor bootstrap 95% CIs for EVR%: CV Hybrid-GBDT `45.1%` (`[35.9%, 57.0%]`), CV Hybrid-Ridge `47.5%` (`[36.9%, 60.2%]`), Test A Hybrid-GBDT `26.1%` (`[8.9%, 39.7%]`), Test A Hybrid-Ridge `18.1%` (`[-11.1%, 36.3%]`).
- **2D Finite-Difference 2G Diffusion Baseline (`M2`, `N5`) & Bessel $K_0$ Kernel (`m1`):**
  - 17×17 pin-cell reflective FD 2G solver (`578` unknowns, same clean 2G constants): 2-param fixed-source 1-solve (`spsolve`) reaches `5.67%` Test A (`8.43%` clustered, `537.1 pcm` $k_\infty$) in `1.484 ms/layout` (`14.84 s`/10k, `80.2×` seq / `117.8×` batched slower than Green's kernel); 2-param `splu` $k$-eigenvalue reaches `10.70%` Test A (`2,302.4 pcm` $w_{2\text{G}}$ / `3,520.4 pcm` direct) in `2.339 ms/layout` (`23.39 s`/10k, `126.3×` / `185.7×` slower).
  - 4-param 36-image reflective Bessel $K_0(d/L_{\text{eff}})+c_0$ ($L_{\text{eff}}=2.452$ cm): `2.29%` CV, `3.36%` Test A (`4.72%` clustered) — better than 1D $\exp$ (`4.14%`), still `1.54×` worse overall (`1.64×` on clusters) than the 2-param analytical 2G Green's kernel (`2.18%` / `2.89%`).
- **Analytical 2G Flat-Mode Fuel-Displacement (`N1`) & Exact $\sum a_i$ Bias Decomposition (`N6`):**
  - Displacing $f=N/264$ of $\text{UO}_2$ raises clean $k_0(f)$ via higher $V_m/V_f$ by `+305.9 pcm` on `B11` all-10 (reducing $w_2$ bias from `-907.5` to `-512.4 pcm`, `43.5%`, and down to **`-24.8 pcm`** when combined with $w_1/w_2$ split worth) and `+493.3 pcm` on `B2` (`-1,990.7` $\to$ `-1,228.1 pcm`). Softened `B1`/`B2` wording, noted 600 K $\to$ 900 K and $^{238}\text{U}$ confounds, and dropped `>22\sigma`.
  - Verified exact Test A identity $-w_{2\text{G}}\,\mathrm{mean}_l(\hat{W}_l - W_l) = -w_{2\text{G}}(\bar{W}\bar{\delta} + \mathrm{Cov}(W_l,\delta_l)) = -w_{2\text{G}}\bar{W}\delta_W$ to `0.00 pcm` residual across all models.
- **Additional Manuscript Polish & Overleaf Archive:**
  - Documented exact 9-run OOD held-out template per Block B regime (`m7`), unified `-168.2 pcm` (`m5`), noted indefinite $\mathbf{H}$ vs. SPD $\mathbf{I}+\lambda\mathbf{S}^{1/2}\mathbf{H}\mathbf{S}^{1/2}$ (`m3`), fixed worst-pin attribution in §4.4 (`m4`: Hybrid-Ridge `6.92%`, Hybrid-GBDT `7.08%`), updated Abstract (`230` words), Highlights (`75–79` chars), Conclusions, and removed promotional phrasing (`w3`).
  - Static audit passed (`28/28` citations, `0` undefined refs, `10/10` top-captioned tables, `8/8` vector PDFs, `0` banned/jargon tokens). Rebuilt `manuscript_overleaf.zip` (`409.7 KB`, gitignored).
