# Manuscript Workspace — *Annals of Nuclear Energy* (`elsarticle`)

This directory contains the complete Elsevier two-column (`final,5p,times,twocolumn`) manuscript for *Annals of Nuclear Energy*, drafted strictly from locked Stage 3A, 3B, and 3C JSON summaries and verified citations.

## Contents

- `main.tex`: Full `elsarticle` (`final,5p,times,twocolumn`, with commented `preprint,11pt,3p,times` toggle) manuscript featuring Page 1 Graphical Abstract, Page 2 Highlights ($\le 85$ chars each), Page 3 Title/Abstract/Keywords + two-column body, column-wrapped equations, 7 full-width `table*` environments (`\resizebox{\textwidth}{!}`), 7 full-width `figure*` environments, and Elsevier back-matter (CRediT, Competing interest, Data availability, Acknowledgements, GenAI declaration).
- `references.bib`: 28 verified BibTeX entries (100% cited, 0 undefined, 0 uncited).
- `locked_metrics.md`: Programmatically generated single source-of-truth metric tables parsed directly from `results/stage3{a,b,c}_*.json`.
- `scripts/generate_locked_metrics.py`: Deterministic stdlib Python script regenerating `locked_metrics.md`.
- `scripts/export_manuscript_figures.py`: Native Matplotlib vector PDF exporter (`pdf.fonttype=42`, `mathtext.fontset='dejavusans'`) generating `graphical_abstract.pdf` and all 7 main figures directly from locked results JSONs and `compiled_dataset.json` (zero ML retraining).

## Vector PDF Figures (`figures/`, gitignored)

All 8 native Matplotlib vector PDFs are stored on Google Drive under `/content/drive/MyDrive/gd_shadowing/figures/manuscript_pdf/` and locally under `manuscript/figures/` (gitignored):

| LaTeX Path in `main.tex` | Exported Native PDF Size |
|---|---:|
| `figures/graphical_abstract.pdf` | 44.4 KB |
| `figures/stage3a_fig1_lambda_scaling.pdf` | 34.4 KB |
| `figures/stage3a_fig2_blockA_physics_vs_N.pdf` | 39.7 KB |
| `figures/stage3a_fig3_gt_and_spectral_residuals.pdf` | 72.4 KB |
| `figures/stage3b_fig1_sample_efficiency.pdf` | 44.5 KB |
| `figures/stage3b_fig2_extrapolation_breakdown.pdf` | 50.2 KB |
| `figures/stage3b_fig3_ood_regime_transfer.pdf` | 42.9 KB |
| `figures/stage3c_fig1_ablation_and_screening.pdf` | 55.7 KB |

## Overleaf Compilation

Overleaf natively includes `elsarticle.cls`, `elsarticle-num.bst`, `microtype`, and `xurl`. Upload the turnkey archive `manuscript_overleaf.zip` (gitignored, containing `main.tex`, `references.bib`, and `figures/*.pdf` at zip root) via **New Project -> Upload Project** and compile with `pdfLaTeX`.
