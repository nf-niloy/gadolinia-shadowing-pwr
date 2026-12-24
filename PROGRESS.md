# Project Progress — Gadolinia Shadowing in a 17×17 PWR

**Repository:** `nf-niloy/gadolinia-shadowing-pwr`  
**Current Phase:** Stage 1 Pilot **COMPLETE (6/6 GO)** | Stage 2 Dataset Prep & Smoke Test **COMPLETE (READY FOR MANUAL CHUNK RUNS)**.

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
- `.gitignore` — Excludes `*.h5`, `summary.h5`, `*.tar.xz`, `*.xml`, `*.log`, `__pycache__/`, `.venv/`, and `docs/*.pdf`

---

## 5. Stage 2 Dataset Design & Smoke Test (Ready for Manual Execution)

- **Manifest (`master_seed = 20260420`, `manifest_sha256 = 24337761ae6e`):** **361 entries / 360 new OpenMC runs** (`6` new clean @ 4M active + `354` poisoned @ 2M active = **732M active histories**; **11.30 h** active @ 18k hist/s, **~13.22 h** total wall-clock est on 8 cores).
  - **Block A (Nominal HFP: 4.5% U-235, 8 wt% $\text{Gd}_2\text{O}_3$, `0.71 g/cm³` $\text{H}_2\text{O}$, 0 ppm B):** `1` reused clean (`A0_clean_nominal` from Stage 1 `pilot_runs/clean.json`) + `200` Train/CV pool ($N \in \{1, 2, 4, 6, 8, 12\}$: 12 single probes, 24 pair-distance/GT-straddle/GT-matched probes, 164 multi-pin symmetric/clustered/random/GT-controlled, stratified 5-fold CV = 40/fold) + `36` Extrapolation Test A ($N \in \{16, 20, 24\}$) + `8` duplicate-seed noise-floor runs ($N \in \{1,2,4,8,12,16,20,24\}$) = **244 new runs** (~8.81 h wall).
  - **Block B (Physics & OOD Condition / Absorber Sweep — Tests B & C):** 11 regimes (`Gd2O3` 2/4/12 wt%, soluble boron 600/1200 ppm, water density `0.45/0.65/0.76 g/cm³`, enrichment `3.0 wt%`, Test C `UO2 + 6 wt% Er2O3` at 900 K, Test C non-fissile `Al2O3 + 2 wt% B4C` at 600 K), each with 10 poisoned runs (5 cross-condition anchors + 5 condition-specific layouts) plus 6 new 4M clean runs where host lattice changes = **116 new runs** (~4.41 h wall).
- **Stage 2 Verification (PASS):**
  - Material/XML dry-run: **19 / 19** distinct condition & clean models exported cleanly on Colab (ENDF/B-VIII.0, 900 K / 600 K).
  - 2-case 10k-history smoke test (`dataset/smoke_test/`): `A3_n12_rand_01_stage1_gd12` ($k_\infty = 1.25256$, $\sum a_i = 0.08221$, $f_{\text{epi}} = 13.67\%$) vs `B05_boron1200_n12_anchor_stage1` ($k_\infty = 1.16767$, $\sum a_i = 0.07112$, $f_{\text{epi}} = 14.85\%$) — perturbed shift $\Delta k_\infty = -8{,}490\text{ pcm}$, $\Delta \sum a_i = -13.5\%$, $\Delta f_{\text{epi}} = +1.18\text{ pp}$; resume-safe `[SKIP]` verified **2/2 in 0.0 s**.
- **Manual Colab Execution Plan (Cells 8–13):** 6 resume-safe chunks of 52–64 runs (~1.95–2.46 h each) plus 1-line status check in Cell 7.
