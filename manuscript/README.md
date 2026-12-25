# Manuscript Workspace — *Annals of Nuclear Energy* (`elsarticle`)

This directory contains the complete Phase 2 journal manuscript for *Annals of Nuclear Energy* (Elsevier), drafted strictly from locked Stage 3A, 3B, and 3C JSON summaries and Crossref/arXiv-verified citations.

## Contents

- `main.tex`: Full `elsarticle` (`preprint,12pt,review` / `5p,twocolumn` toggleable) manuscript (~7,711 words; 212-word abstract; 5 verified Elsevier highlights $\le 85$ characters each; complete Sections 1–6 prose incorporating all 5 novelty-audit framing safeguards; 13 numbered equations; 7 pre-populated `booktabs` tables; 7 figure environments with publication captions; and Elsevier back-matter).
- `references.bib`: 28 verified BibTeX entries (100% cited, 0 undefined, 0 uncited).
- `locked_metrics.md`: Programmatically generated single source-of-truth metric tables parsed directly from `results/stage3{a,b,c}_*.json`.
- `scripts/generate_locked_metrics.py`: Deterministic stdlib Python script regenerating `locked_metrics.md` with zero manual transcription.

## Vector PDF Figures (`figures/`)

All 7 publication figures have been converted via `rsvg-convert` from the verified Stage 3A/3B/3C vector SVGs into compact vector PDFs (**764.0 KB / 0.75 MB total**) on Google Drive under `/content/drive/MyDrive/gd_shadowing/figures/manuscript_pdf/`:

| LaTeX Path in `main.tex` | Exported PDF Size | Google Drive Source (`manuscript_pdf/`) |
|---|---:|---|
| `figures/stage3a_fig1_lambda_scaling.pdf` | 52.1 KB | `stage3a_fig1_lambda_scaling.pdf` |
| `figures/stage3a_fig2_blockA_physics_vs_N.pdf` | 51.9 KB | `stage3a_fig2_blockA_physics_vs_N.pdf` |
| `figures/stage3a_fig3_gt_and_spectral_residuals.pdf` | 322.2 KB | `stage3a_fig3_gt_and_spectral_residuals.pdf` |
| `figures/stage3b_fig1_sample_efficiency.pdf` | 34.6 KB | `stage3b_fig1_sample_efficiency.pdf` |
| `figures/stage3b_fig2_extrapolation_breakdown.pdf` | 56.9 KB | `stage3b_fig2_extrapolation_breakdown.pdf` |
| `figures/stage3b_fig3_ood_regime_transfer.pdf` | 63.5 KB | `stage3b_fig3_ood_regime_transfer.pdf` |
| `figures/stage3c_fig1_ablation_and_screening.pdf` | 182.8 KB | `stage3c_fig1_ablation_and_screening.pdf` |

## Overleaf Compilation

Overleaf natively includes `elsarticle.cls` and `elsarticle-num.bst`. Upload `main.tex`, `references.bib`, and the 7 PDFs from Google Drive `figures/manuscript_pdf/` inside a `figures/` folder to compile with `pdfLaTeX`.
