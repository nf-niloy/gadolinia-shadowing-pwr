# Manuscript Workspace — *Annals of Nuclear Energy* (`elsarticle`)

This directory contains the Phase 1 manuscript scaffold for *Annals of Nuclear Energy* (Elsevier), built strictly from locked Stage 3A, 3B, and 3C JSON summaries and Crossref/arXiv-verified citations.

## Contents

- `main.tex`: Complete `elsarticle` (`preprint,12pt,review` / `5p,twocolumn` toggleable) scaffold containing title, abstract blueprint, verified Elsevier highlights ($\le 85$ characters each), section/subsection blueprints, all 7 pre-populated `booktabs` tables, and all 7 figure environments with draft captions.
- `references.bib`: 28 verified BibTeX entries (22 audited core references + 4 verified framing companions from `results/novelty_audit_report.md` + OpenMC and ENDF/B-VIII.0).
- `locked_metrics.md`: Programmatically generated single source-of-truth metric tables parsed directly from `results/stage3{a,b,c}_*.json`.
- `scripts/generate_locked_metrics.py`: Deterministic stdlib Python script regenerating `locked_metrics.md` with zero manual transcription.

## Figures (`figures/`)

Heavy high-resolution SVG/PNG source figures remain persisted on Google Drive under `/content/drive/MyDrive/gd_shadowing/figures/` to keep the Git repository lightweight. Before compiling on Overleaf (Phase 2/3), export vector `.pdf` versions into `manuscript/figures/` with the following filename mapping:

| LaTeX Path in `main.tex` | Google Drive Source |
|---|---|
| `figures/stage3a_fig1_lambda_scaling.pdf` | `figures/stage3a/fig1_lambda_scaling.{svg,png}` |
| `figures/stage3a_fig2_blockA_physics_vs_N.pdf` | `figures/stage3a/fig2_blockA_physics_vs_N.{svg,png}` |
| `figures/stage3a_fig3_gt_and_spectral_residuals.pdf` | `figures/stage3a/fig3_gt_and_spectral_residuals.{svg,png}` |
| `figures/stage3b_fig1_sample_efficiency.pdf` | `figures/stage3b/fig1_sample_efficiency.{svg,png}` |
| `figures/stage3b_fig2_extrapolation_breakdown.pdf` | `figures/stage3b/fig2_extrapolation_breakdown.{svg,png}` |
| `figures/stage3b_fig3_ood_regime_transfer.pdf` | `figures/stage3b/fig3_ood_regime_transfer.{svg,png}` |
| `figures/stage3c_fig1_ablation_and_screening.pdf` | `figures/stage3c/fig1_ablation_and_screening.{svg,png}` |

## Overleaf Compilation

Overleaf natively includes `elsarticle.cls` and `elsarticle-num.bst`. Upload `main.tex`, `references.bib`, and the `figures/` directory (once exported in Phase 2/3) to compile with `pdfLaTeX`.
