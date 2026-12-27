#!/usr/bin/env python3
"""
Export all 8 publication-grade native Matplotlib vector PDFs for the
Annals of Nuclear Energy (Elsevier) manuscript:
  1. graphical_abstract.pdf
  2. stage3a_fig1_lambda_scaling.pdf
  3. stage3a_fig2_blockA_physics_vs_N.pdf
  4. stage3a_fig3_gt_and_spectral_residuals.pdf
  5. stage3b_fig1_sample_efficiency.pdf
  6. stage3b_fig2_extrapolation_breakdown.pdf
  7. stage3b_fig3_ood_regime_transfer.pdf
  8. stage3c_fig1_ablation_and_screening.pdf

Strict constraints:
  - Native Matplotlib PDF export only (pdf.fonttype=42, mathtext.fontset='dejavusans',
    no rsvg-convert, no Unicode superscript/subscript tofu glyphs).
  - Loads locked results/stage3{a,b,c}_*.json and dataset/compiled_dataset.json.
  - Zero ML benchmark retraining (only lightweight physics evaluation for Fig 3 pin
    records and Stage 3C --figures-only 10k histogram reconstruction).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
from scipy.stats import pearsonr


MC_NOISE_FLOOR_PCT = 1.160
MC_K_NOISE_PCM = 42.8


def set_native_pdf_style(base_font: float = 8.8) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "font.size": base_font,
        "axes.labelsize": base_font + 0.5,
        "axes.titlesize": base_font + 0.8,
        "axes.titleweight": "bold",
        "xtick.labelsize": base_font - 0.5,
        "ytick.labelsize": base_font - 0.5,
        "legend.fontsize": base_font - 1.1,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_native_pdf(fig: plt.Figure, out_dir: str, filename: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# =============================================================================
# 1. Graphical Abstract (Elsevier minimalist 3-step horizontal graphic)
# =============================================================================
def export_graphical_abstract(
    s3c: dict,
    fuel_pins: Sequence[Sequence[int]],
    guide_tubes: Sequence[Sequence[int]],
    out_dir: str,
) -> str:
    set_native_pdf_style(base_font=8.5)
    fig = plt.figure(figsize=(7.6, 2.65), dpi=300)
    fig.patch.set_facecolor("white")

    # Background canvas axes for step headers, arrows, and subtitles
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    steps = [
        {
            "x": 0.025, "w": 0.285,
            "title": "1. 2G Green's kernel",
            "sub": "2.18% Test A (2 params)",
            "pill_fc": "#EBF1F6", "pill_ec": "#C9D8E6", "fg": "#1E3A5F",
        },
        {
            "x": 0.358, "w": 0.285,
            "title": "2. Local residual ML",
            "sub": "1.96% Test A  |  2.00% OOD",
            "pill_fc": "#E6F4F1", "pill_ec": "#B8DDD6", "fg": "#1B6B68",
        },
        {
            "x": 0.690, "w": 0.285,
            "title": r"3. $10^6\times$ $D_4$ screening",
            "sub": "10,000 layouts in 1.26 s",
            "pill_fc": "#FBECE7", "pill_ec": "#E8C3B5", "fg": "#B34722",
        },
    ]

    for st in steps:
        cx = st["x"] + st["w"] / 2.0
        # Top pill header
        pill = FancyBboxPatch(
            (st["x"] + 0.008, 0.815), st["w"] - 0.016, 0.135,
            boxstyle="round,pad=0.012,rounding_size=0.028",
            facecolor=st["pill_fc"], edgecolor=st["pill_ec"], linewidth=0.9,
        )
        ax_bg.add_patch(pill)
        ax_bg.text(
            cx, 0.882, st["title"],
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=st["fg"],
        )
        # Bottom metric subtitle
        ax_bg.text(
            cx, 0.075, st["sub"],
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=st["fg"],
        )

    # Crisp vector arrows between steps
    for x0, x1 in [(0.314, 0.352), (0.647, 0.684)]:
        arr = FancyArrowPatch(
            (x0, 0.48), (x1, 0.48),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color="#5A6572", linewidth=1.25,
        )
        ax_bg.add_patch(arr)

    # --- Step 1 visual: Stylized 17x17 PWR grid with D4 Gd pins + flux halos ---
    ax1 = fig.add_axes([0.070, 0.175, 0.195, 0.590])
    ax1.set_xlim(-0.8, 16.8)
    ax1.set_ylim(16.8, -0.8)
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.85)
        sp.set_color("#8A99A8")

    best_rc = s3c["task2b_10k_screening"]["extremes"]["best_octant_symmetric"]["pins_rc"]
    ax1.scatter(
        [c for _, c in fuel_pins], [r for r, _ in fuel_pins],
        s=4.5, color="#E3E8EE", marker="s", linewidths=0, zorder=1,
    )
    ax1.scatter(
        [c for _, c in guide_tubes], [r for r, _ in guide_tubes],
        s=11.0, color="white", edgecolor="#607080", marker="o", linewidths=0.7, zorder=2,
    )
    # Soft thermal flux depression halos around Gd pins
    for r, c in best_rc:
        ax1.add_patch(Circle((c, r), radius=1.45, facecolor="#5D8BB8", edgecolor="none", alpha=0.18, zorder=2.5))
    ax1.scatter(
        [c for _, c in best_rc], [r for r, _ in best_rc],
        s=22.0, color="#1E3A5F", edgecolor="white", marker="o", linewidths=0.55, zorder=4,
    )

    # --- Step 2 visual: Compact comparison bars (Extrapolation pin RMS%) ---
    ax2 = fig.add_axes([0.376, 0.235, 0.252, 0.505])
    cats = ["Pure\nML", "Hyb.\nGNN", "Pure\nPhys", "Hyb.\nGBDT"]
    vals = [6.62, 2.37, 2.18, 1.96]
    cols = ["#C85A32", "#7C8FA1", "#1E3A5F", "#1F7A78"]
    xpos = np.arange(len(cats))
    ax2.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax2.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=0.95, zorder=2)
    bars = ax2.bar(xpos, vals, width=0.54, color=cols, edgecolor="white", lw=0.6, zorder=3)
    for b, v in zip(bars, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2.0, v + 0.28, f"{v:.2f}%",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#222C36",
        )
    ax2.text(
        3.52, MC_NOISE_FLOOR_PCT, "MC\n1.16%",
        ha="left", va="center", fontsize=5.8, color="#4D5D6C", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
    )
    ax2.set_xlim(-0.55, 4.45)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(cats, fontsize=6.6)
    ax2.set_yticks([])
    ax2.set_ylim(0.0, 8.3)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color("#8A99A8")
    ax2.tick_params(axis="x", length=0, pad=3)

    # --- Step 3 visual: Stylized true reactivity envelope (Delta rho) & D4 peak ---
    ax3 = fig.add_axes([0.713, 0.235, 0.244, 0.505])
    xg = np.linspace(3.4, 12.4, 300)
    # Stylized envelope in true reactivity Delta rho (pcm): clustered tail (3.8k) -> random (10.4k) -> D4 peak (11.9k)
    y_clus = 0.28 * np.exp(-0.5 * ((xg - 6.0) / 1.10) ** 2)
    y_bulk = 0.72 * np.exp(-0.5 * ((xg - 10.1) / 0.80) ** 2)
    y_d4 = 0.96 * np.exp(-0.5 * ((xg - 11.35) / 0.38) ** 2)
    ax3.fill_between(xg, 0, y_clus, color="#C85A32", alpha=0.35, zorder=2)
    ax3.plot(xg, y_clus, color="#C85A32", lw=1.0, zorder=3)
    ax3.fill_between(xg, 0, y_bulk, color="#7C8FA1", alpha=0.32, zorder=3)
    ax3.plot(xg, y_bulk, color="#5A6B7D", lw=1.0, zorder=4)
    ax3.fill_between(xg, 0, y_d4, color="#1F7A78", alpha=0.45, zorder=4)
    ax3.plot(xg, y_d4, color="#1B6B68", lw=1.2, zorder=5)

    ax3.axvline(3.96, ymin=0.0, ymax=0.70, color="#B34722", ls="--", lw=0.95, zorder=6)
    ax3.axvline(11.92, ymin=0.0, ymax=0.86, color="#1B6B68", ls="--", lw=0.95, zorder=6)
    span_arr = FancyArrowPatch(
        (4.06, 0.66), (11.82, 0.66),
        arrowstyle="<->,head_length=3.4,head_width=2.1",
        color="#222C36", lw=0.85, zorder=7,
    )
    ax3.add_patch(span_arr)
    ax3.text(
        7.94, 0.72, r"8.0k pcm $\Delta\rho$",
        ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#222C36",
    )
    ax3.text(
        7.94, 0.56, r"(12.8k $\Delta k_\infty$)",
        ha="center", va="top", fontsize=5.8, color="#4D5D6C",
    )
    ax3.text(4.10, 0.04, "4.0k", ha="left", va="bottom", fontsize=6.1, color="#9C2D12", fontweight="bold")
    ax3.text(11.82, 0.94, r"$D_4$ 11.9k", ha="right", va="bottom", fontsize=6.3, color="#155432", fontweight="bold")

    ax3.set_xlim(3.3, 12.5)
    ax3.set_ylim(0.0, 1.16)
    ax3.set_xticks([4, 8, 12])
    ax3.set_xticklabels(["4k", "8k", "12k"], fontsize=6.5)
    ax3.set_xlabel(r"Reactivity worth $\Delta\rho$ (pcm)", fontsize=6.7, labelpad=1.5)
    ax3.set_yticks([])
    ax3.spines["left"].set_visible(False)
    ax3.spines["bottom"].set_color("#8A99A8")
    ax3.tick_params(axis="x", length=2.5, pad=2)

    return save_native_pdf(fig, out_dir, "graphical_abstract.pdf")


# =============================================================================
# 2. Stage 3A Figures (1, 2, 3) — Native Matplotlib PDFs
# =============================================================================
def export_stage3a_fig1(s3a: dict, r1: dict, r2: dict, out_dir: str) -> str:
    set_native_pdf_style(base_font=9.0)
    regime_rows = s3a["regimes_12"]
    scaling_fiss11 = s3a["lambda_scaling"]["fissile_11_regimes"]
    loro_f11 = r1["M1_loro_lambda_and_uncertainty"]["loro_11_fissile"]
    pb = r2["part_b_causal_b4c_verification"]
    b1 = pb["B1_fissile_UO2_matchedB10"]
    b2 = pb["B2_nonfissile_Al2O3_5wtB4C"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.9), gridspec_kw={"width_ratios": [1.40, 1.0], "wspace": 0.30}
    )

    cat_style = {
        "Nominal":       ("#1E3A5F", "D", 70),
        "Gd wt%":        ("#1F7A78", "o", 58),
        "Soluble B":     ("#3A8DA8", "s", 56),
        "H2O density":   ("#C98A2E", "^", 64),
        "Enrichment":    ("#6D4C7D", "P", 70),
        "Alt. absorber": ("#C85A32", "*", 130),
    }

    x_min, x_max = 0.40, 0.94
    x_line = np.linspace(x_min, x_max, 200)

    a_f = scaling_fiss11["affine_fit"]["intercept"]
    b_f = scaling_fiss11["affine_fit"]["slope"]
    r2_f = scaling_fiss11["affine_fit"]["r2"]
    loro_r2_f = loro_f11["loro_affine"]["r2"]
    c_f = scaling_fiss11["origin_fit"]["prefactor_c"]
    loro_r2_o = loro_f11["loro_origin"]["r2"]

    ax1.plot(
        x_line, a_f + b_f * x_line, color="#1F7A78", lw=1.9, ls="-",
        label=rf"11-fissile affine: ${a_f:.2f}+{b_f:.2f}(1-f)^2$" + "\n" + rf"  ($R^2={r2_f:.3f}$, LORO $R^2={loro_r2_f:.3f}$)",
        zorder=3,
    )
    ax1.plot(
        x_line, c_f * x_line, color="#7A8694", lw=1.35, ls="--",
        label=rf"Through-origin: ${c_f:.3f}(1-f)^2$ (LORO $R^2={loro_r2_o:.3f}$)",
        zorder=2,
    )

    short_names = {
        "nominal_hfp": "Nom (8% Gd)",
        "gd2pct": "2% Gd",
        "gd4pct": "4% Gd",
        "gd12pct": "12% Gd",
        "boron600": "600 ppm B",
        "boron1200": "1200 ppm B",
        "rho045": r"0.45 g/cm$^3$",
        "rho065": r"0.65 g/cm$^3$",
        "rho076": r"0.76 g/cm$^3$",
        "enr3pct": "3% U",
        "erbia6pct": r"Er$_2$O$_3$ (6%)",
        "b4c2pct": r"B$_4$C (2%, non-fiss.)",
    }
    cat_legend = {
        "Nominal": "Nominal",
        "Gd wt%": "Gd wt%",
        "Soluble B": "Soluble B",
        "H2O density": r"H$_2$O density",
        "Enrichment": "Enrichment",
        "Alt. absorber": "Alt. absorber (primary)",
    }

    plotted_cats = set()
    for r in regime_rows:
        cat = r["category"]
        col, mk, sz = cat_style[cat]
        xi = (1.0 - r["f_epi"]) ** 2
        yi = r["lambda_fit"]
        lbl = cat_legend[cat] if cat not in plotted_cats else None
        plotted_cats.add(cat)
        ax1.scatter(xi, yi, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7, zorder=5, label=lbl)

    # Overlay causal verification points B1 (fissile UO2 + matched B10) and B2 (non-fissile 5% B4C)
    x_b1, y_b1 = float(b1["x_one_minus_f_sq"]), float(b1["physics_fit"]["lambda"])
    x_b2, y_b2 = float(b2["x_one_minus_f_sq"]), float(b2["physics_fit"]["lambda"])
    ax1.scatter(
        x_b1, y_b1, c="#0072B2", marker="v", s=92, edgecolors="#102540", linewidths=0.9, zorder=7,
        label=r"Causal control: UO$_2$+$^{10}$B (fissile)",
    )
    ax1.scatter(
        x_b2, y_b2, c="#9C2D12", marker="X", s=82, edgecolors="white", linewidths=0.7, zorder=7,
        label=r"5% B$_4$C (Al$_2$O$_3$, non-fissile)",
    )

    # Causal jump arrow from B11 (2% B4C) to B1 (fissile UO2 + matched B10)
    b11_row = [r for r in regime_rows if r["condition_id"] == "b4c2pct"][0]
    x_b11, y_b11 = (1.0 - b11_row["f_epi"]) ** 2, b11_row["lambda_fit"]
    ax1.annotate(
        "", xy=(x_b1, y_b1 - 0.015), xytext=(x_b11, y_b11 + 0.015),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#0072B2", lw=1.35, ls="-"),
        zorder=6,
    )
    ax1.text(
        0.558, 0.545, r"Restore UO$_2$" + "\n" + r"$\Delta\lambda=+0.225$",
        ha="right", va="center", fontsize=7.0, fontweight="bold", color="#005282",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FB", ec="#A8C8E0", lw=0.6),
        zorder=6,
    )

    label_xy = {
        "erbia6pct":   (0.415, 0.655),
        "b4c2pct":     (0.640, 0.432),
        "rho045":      (0.645, 0.570),
        "gd12pct":     (0.695, 0.608),
        "boron1200":   (0.625, 0.748),
        "boron600":    (0.768, 0.662),
        "rho065":      (0.758, 0.620),
        "nominal_hfp": (0.785, 0.700),
        "rho076":      (0.830, 0.722),
        "enr3pct":     (0.742, 0.822),
        "gd4pct":      (0.855, 0.760),
        "gd2pct":      (0.862, 0.878),
    }
    for r in regime_rows:
        xi = (1.0 - r["f_epi"]) ** 2
        yi = r["lambda_fit"]
        tx, ty = label_xy[r["condition_id"]]
        ha = "left" if (tx >= xi or r["condition_id"] == "erbia6pct") else "right"
        ax1.annotate(
            short_names[r["condition_id"]],
            xy=(xi, yi), xytext=(tx, ty), textcoords="data",
            ha=ha, va="center", fontsize=7.3, color="#222C36",
            arrowprops={"arrowstyle": "-", "color": "#9BA6B2", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )
    ax1.annotate(
        r"UO$_2$+$^{10}$B (fissile)",
        xy=(x_b1, y_b1), xytext=(0.485, 0.715), textcoords="data",
        ha="left", va="center", fontsize=7.3, fontweight="bold", color="#005282",
        arrowprops={"arrowstyle": "-", "color": "#0072B2", "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
        zorder=8,
    )
    ax1.annotate(
        r"5% B$_4$C (non-fiss.)",
        xy=(x_b2, y_b2), xytext=(0.415, 0.465), textcoords="data",
        ha="left", va="center", fontsize=7.3, fontweight="bold", color="#9C2D12",
        arrowprops={"arrowstyle": "-", "color": "#9C2D12", "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
        zorder=8,
    )

    ax1.set_xlabel(r"$(1 - f_{\mathrm{epi}})^2$  (thermal-only coupling factor)")
    ax1.set_ylabel(r"Fitted shadowing strength $\lambda$")
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(0.39, 0.96)
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(
        loc="upper left", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2",
        ncol=1, fontsize=6.1, handlelength=1.7, borderpad=0.35, labelspacing=0.22,
    )
    ax1.text(-0.11, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

    # Panel b: Residuals against the 11-fissile affine law (including B1 and B2)
    b_rows = []
    for r in regime_rows:
        xi = (1.0 - r["f_epi"]) ** 2
        res_aff = r["lambda_fit"] - (a_f + b_f * xi)
        b_rows.append((short_names[r["condition_id"]], res_aff, cat_style[r["category"]][0]))
    b_rows.append((r"UO$_2$+$^{10}$B (fiss.)", float(b1["affine_law_comparison"]["resid_vs_11fissile_eq18"]), "#0072B2"))
    b_rows.append((r"5% B$_4$C (non-fiss.)", float(b2["affine_law_comparison"]["resid_vs_11fissile_eq18"]), "#9C2D12"))

    y_pos = np.arange(len(b_rows))
    res_vals = [row[1] for row in b_rows]
    bar_cols = [row[2] for row in b_rows]
    y_labels = [row[0] for row in b_rows]

    ax2.axvline(0.0, color="#4D5D6C", lw=0.9, ls="--", zorder=2)
    ax2.barh(y_pos, res_vals, color=bar_cols, alpha=0.88, height=0.66, edgecolor="white", linewidth=0.5, zorder=3)
    ax2.axhline(11.5, color="#8A99A8", lw=0.75, ls=":", zorder=2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Residual $\lambda_{\mathrm{fit}} - \hat{\lambda}_{\mathrm{affine}}$ (11-fissile law)")
    ax2.grid(True, axis="x", alpha=0.22, lw=0.6)

    lim = max(0.10, float(np.max(np.abs(res_vals))) * 1.38)
    ax2.set_xlim(-lim, lim * 0.62)
    for idx, val in enumerate(res_vals):
        v_disp = 0.0 if abs(val) < 5e-4 else val
        lbl_str = "0.000" if v_disp == 0.0 else f"{v_disp:+.3f}"
        ha = "left" if val >= 0 else "right"
        pad = 0.006 if val >= 0 else -0.006
        ax2.text(val + pad, idx, lbl_str, va="center", ha=ha, fontsize=7.1, color="#2B3640")
    ax2.text(-0.24, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

    return save_native_pdf(fig, out_dir, "stage3a_fig1_lambda_scaling.pdf")


def export_stage3a_fig2(s3a: dict, out_dir: str) -> str:
    set_native_pdf_style(base_font=9.2)
    blockA_by_N = s3a["blockA_extrapolation"]["by_N"]
    testA_by_group = s3a["blockA_extrapolation"]["testA_by_group"]
    noise_summary = s3a["mc_noise_floor"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.28}
    )

    Ns = np.array([row["n_pins"] for row in blockA_by_N], dtype=float)
    rms_fit = np.array([row["rms_fit_pct"] for row in blockA_by_N], dtype=float)
    rms_l1 = np.array([row["rms_lam1_pct"] for row in blockA_by_N], dtype=float)
    rms_ind = np.array([row["rms_indep_pct"] for row in blockA_by_N], dtype=float)

    noise_pooled = noise_summary["pooled_real_pin_rms_pct"]
    noise_pairs = noise_summary["pairs"]
    n_noise = np.array([p["n_pins"] for p in noise_pairs], dtype=float)
    v_noise = np.array([p["real_pin_rms_pct"] for p in noise_pairs], dtype=float)

    ax1.axhspan(0.0, noise_pooled, color="#5A6572", alpha=0.13, zorder=1,
                label=f"Pooled MC noise floor ({noise_pooled:.2f}%)")
    ax1.axhline(noise_pooled, color="#5A6572", lw=1.0, ls="--", zorder=2)
    ax1.plot(n_noise, v_noise, color="#5A6572", lw=0.9, ls=":", marker="x", ms=4.5, alpha=0.85,
             label="Duplicate-seed noise by $N$")

    ax1.axvline(12.5, color="#8A96A3", lw=1.0, ls="-.", zorder=2)
    ax1.text(6.5, 0.98, r"Training set ($N \leq 12$)", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=8.3, color="#4D5D6C")
    ax1.text(19.0, 0.98, r"Zero-refit extrap. ($N \geq 16$)", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=8.3, color="#1E3A5F", fontweight="bold")

    ax1.plot(Ns, rms_ind, color="#C85A32", lw=1.6, ls=":", marker="^", ms=5.5, mfc="white", mew=1.2,
             label=r"Independent pins ($\lambda = 0$)")
    ax1.plot(Ns, rms_l1, color="#C98A2E", lw=1.7, ls="--", marker="s", ms=5.3, mfc="white", mew=1.2,
             label=r"Unfitted thermal coupling ($\lambda = 1$)")
    ax1.plot(Ns, rms_fit, color="#1E3A5F", lw=2.1, ls="-", marker="o", ms=6.0, mec="white", mew=0.8,
             label=r"Two-parameter physics $(s_0, \lambda)$")

    ax1.set_xlabel(r"Number of $\mathrm{Gd}_2\mathrm{O}_3$ pins $N$")
    ax1.set_ylabel("Per-pin absorption RMS error (%)")
    ax1.set_xticks([1, 2, 4, 6, 8, 12, 16, 20, 24])
    ax1.set_ylim(0.0, 58.0)
    ax1.grid(True, alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), frameon=True,
               facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.5)
    ax1.text(-0.12, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

    ax_in = ax1.inset_axes([0.56, 0.26, 0.42, 0.33])
    ax_in.axhspan(0.0, noise_pooled, color="#5A6572", alpha=0.14)
    ax_in.axhline(noise_pooled, color="#5A6572", lw=0.9, ls="--")
    ax_in.axvline(12.5, color="#8A96A3", lw=0.8, ls="-.")
    ax_in.plot(n_noise, v_noise, color="#5A6572", lw=0.9, ls=":", marker="x", ms=3.8, alpha=0.9)
    ax_in.plot(Ns, rms_fit, color="#1E3A5F", lw=1.7, marker="o", ms=4.2, mec="white", mew=0.6)
    ax_in.set_xlim(0, 25.5)
    ax_in.set_ylim(0.0, 3.2)
    ax_in.set_xticks([1, 8, 16, 24])
    ax_in.set_yticks([0, 1, 2, 3])
    ax_in.tick_params(labelsize=7.0)
    ax_in.set_title("Zoom: physics vs MC noise", fontsize=7.4, pad=2.5, color="#1E3A5F")
    ax_in.grid(True, alpha=0.20, lw=0.5)
    ax_in.set_facecolor("#FAFBFD")

    groups = ["symmetric", "random", "clustered"]
    g_labels = ["Symmetric\n(12 runs)", "Random\n(12 runs)", "Clustered\n(12 runs)"]
    x = np.arange(len(groups))
    w = 0.25

    v_fit = [testA_by_group[g]["rms_fit_pct"] for g in groups]
    v_l1 = [testA_by_group[g]["rms_lam1_pct"] for g in groups]
    v_ind = [testA_by_group[g]["rms_indep_pct"] for g in groups]

    b1 = ax2.bar(x - w, v_fit, width=w, color="#1E3A5F", edgecolor="white", label=r"Fitted $(s_0,\lambda)$")
    b2 = ax2.bar(x, v_l1, width=w, color="#C98A2E", edgecolor="white", label=r"$\lambda = 1$")
    b3 = ax2.bar(x + w, v_ind, width=w, color="#C85A32", edgecolor="white", label=r"Independent ($\lambda=0$)")

    ax2.axhline(noise_pooled, color="#5A6572", lw=1.0, ls="--", zorder=4, label=f"MC noise ({noise_pooled:.2f}%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.5, color="#2B3640")

    ax2.set_xticks(x)
    ax2.set_xticklabels(g_labels)
    ax2.set_ylabel("Test A per-pin RMS error (%)")
    ax2.set_ylim(0.0, max(v_ind) * 1.16)
    ax2.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.6)
    ax2.text(-0.15, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

    return save_native_pdf(fig, out_dir, "stage3a_fig2_blockA_physics_vs_N.pdf")


def export_stage3a_fig3(blockA_records: Sequence[dict], blockB_records: Sequence[dict], out_dir: str) -> str:
    set_native_pdf_style(base_font=9.2)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28}
    )

    cls_order = ["ortho", "diag_only", "non_gt"]
    cls_labels = [
        "Orthogonal GT\n($d = 1$ pitch)",
        r"Diagonal-only GT" + "\n" + r"($d = \sqrt{2}$ pitch)",
        r"Non-adjacent" + "\n" + r"($d \geq 2$ pitches)",
    ]
    cls_cols = ["#C85A32", "#C98A2E", "#1F7A78"]

    positions_A = np.array([0.0, 1.0, 2.0]) - 0.17
    positions_B = np.array([0.0, 1.0, 2.0]) + 0.17

    data_A = [np.array([r["rel_err_pct"] for r in blockA_records if r["gt_class"] == c]) for c in cls_order]
    data_B = [np.array([r["rel_err_pct"] for r in blockB_records if r["gt_class"] == c]) for c in cls_order]

    ax1.axhline(0.0, color="#4D5D6C", lw=0.9, ls="--", zorder=1)
    bpA = ax1.boxplot(
        data_A, positions=positions_A, widths=0.27, patch_artist=True, showfliers=False,
        medianprops={"color": "white", "lw": 1.3},
        whiskerprops={"color": "#1E3A5F", "lw": 0.9},
        capprops={"color": "#1E3A5F", "lw": 0.9},
    )
    for patch in bpA["boxes"]:
        patch.set_facecolor("#1E3A5F")
        patch.set_alpha(0.80)
        patch.set_edgecolor("#1E3A5F")

    bpB = ax1.boxplot(
        data_B, positions=positions_B, widths=0.27, patch_artist=True, showfliers=False,
        medianprops={"color": "white", "lw": 1.3},
        whiskerprops={"color": "#1F7A78", "lw": 0.9},
        capprops={"color": "#1F7A78", "lw": 0.9},
    )
    for patch in bpB["boxes"]:
        patch.set_facecolor("#1F7A78")
        patch.set_alpha(0.74)
        patch.set_edgecolor("#1F7A78")

    y_bot, y_top = -7.6, 8.6
    for idx, (arrA, arrB) in enumerate(zip(data_A, data_B)):
        mA, rA = float(np.mean(arrA)), float(np.sqrt(np.mean(arrA ** 2)))
        mB, rB = float(np.mean(arrB)), float(np.sqrt(np.mean(arrB ** 2)))
        ax1.scatter(positions_A[idx], mA, color="#C85A32", marker="D", s=28, zorder=5, edgecolor="white", lw=0.6)
        ax1.scatter(positions_B[idx], mB, color="#C85A32", marker="D", s=28, zorder=5, edgecolor="white", lw=0.6)
        ax1.text(positions_A[idx], y_top - 0.35, f"A: {mA:+.2f}%\n({rA:.2f}%)",
                 ha="center", va="top", fontsize=7.2, color="#1E3A5F")
        ax1.text(positions_B[idx], y_bot + 0.35, f"B: {mB:+.2f}%\n({rB:.2f}%)",
                 ha="center", va="bottom", fontsize=7.2, color="#1F7A78")

    handles = [
        Patch(facecolor="#1E3A5F", alpha=0.80, label=f"Block A (Nominal, $n={len(blockA_records):,}$)"),
        Patch(facecolor="#1F7A78", alpha=0.74, label=f"Block B (11 regimes, $n={len(blockB_records):,}$)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#C85A32", markeredgecolor="white",
               ms=5.5, label="Mean bias (RMS in parens)"),
    ]
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(cls_labels)
    ax1.set_ylabel(r"Signed physics residual $(a_{\mathrm{pred}} - a_{\mathrm{MC}}) / a_{\mathrm{MC}}$ (%)")
    ax1.set_ylim(y_bot, y_top)
    ax1.grid(True, axis="y", alpha=0.22, lw=0.6)
    ax1.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, 1.02),
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", ncol=2, fontsize=7.3,
        columnspacing=1.0, handletextpad=0.5,
    )
    ax1.text(-0.14, 1.13, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

    fA = np.array([r["f_epi_pin"] * 100.0 for r in blockA_records], dtype=float)
    eA = np.array([r["rel_err_pct"] for r in blockA_records], dtype=float)
    gA = [r["gt_class"] for r in blockA_records]

    ax2.axhline(0.0, color="#4D5D6C", lw=0.9, ls="--", zorder=1)
    for cls, col, lbl in zip(cls_order, cls_cols, ["Ortho GT", "Diag-only GT", "Non-adjacent"]):
        m = np.array([g == cls for g in gA], dtype=bool)
        ax2.scatter(fA[m], eA[m], c=col, s=11, alpha=0.35, edgecolors="none", label=lbl, zorder=2)

    edges = np.quantile(fA, np.linspace(0.0, 1.0, 9))
    bx, by, bsd = [], [], []
    for i in range(len(edges) - 1):
        mask = (fA >= edges[i]) & (fA <= edges[i + 1] if i == len(edges) - 2 else fA < edges[i + 1])
        if np.sum(mask) >= 5:
            bx.append(float(np.mean(fA[mask])))
            by.append(float(np.mean(eA[mask])))
            bsd.append(float(np.std(eA[mask], ddof=1)))
    bx_a, by_a, bsd_a = np.array(bx), np.array(by), np.array(bsd)
    ax2.fill_between(bx_a, by_a - bsd_a, by_a + bsd_a, color="#1E3A5F", alpha=0.14, zorder=3, label=r"Binned $\pm 1$ SD")
    ax2.plot(bx_a, by_a, color="#1E3A5F", lw=1.9, marker="o", ms=4.8, mec="white", mew=0.6, zorder=5, label="Binned mean")

    r_signed, _ = pearsonr(fA, eA)
    r_abs, _ = pearsonr(fA, np.abs(eA))
    ax2.text(
        0.04, 0.96,
        f"Block A ($n={len(fA):,}$)\n"
        rf"$r(e, f_{{\mathrm{{epi}}}}) = {r_signed:+.3f}$" + "\n"
        rf"$r(|e|, f_{{\mathrm{{epi}}}}) = {r_abs:+.3f}$",
        transform=ax2.transAxes, va="top", ha="left", fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FAFBFD", "edgecolor": "#D5DCE2", "lw": 0.7},
    )
    ax2.set_xlabel(r"Pin-level epithermal absorption share $f_{\mathrm{epi,pin}}$ (%)")
    ax2.set_ylabel("Signed physics residual (%)")
    ax2.grid(True, alpha=0.22, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.2, ncol=2)
    ax2.text(-0.15, 1.13, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

    return save_native_pdf(fig, out_dir, "stage3a_fig3_gt_and_spectral_residuals.pdf")


# =============================================================================
# 3. Stage 3B Figures (1, 2, 3) — Loaded directly from stage3b_benchmark_summary.json
# =============================================================================
MODEL_STYLES = {
    "M1_Physics":        {"label": "M1: Pure Physics (2-param)", "color": "#1E3A5F", "marker": "o", "ls": "-"},
    "M2a_Pure_GBDT":     {"label": "M2a: Pure GBDT",             "color": "#D55E00", "marker": "s", "ls": "--"},
    "M2b_Pure_MLP":      {"label": "M2b: Pure MLP",              "color": "#E69F00", "marker": "^", "ls": "--"},
    "M3_Pure_GNN":       {"label": "M3: Pure GNN (MPNN)",        "color": "#CC79A7", "marker": "D", "ls": "-."},
    "M4_Pure_GP":        {"label": "M4: Pure GP (Matern-2.5)",   "color": "#56B4E9", "marker": "v", "ls": ":"},
    "M5a_Hybrid_Ridge":  {"label": "M5a: Hybrid-Ridge",          "color": "#009E73", "marker": "P", "ls": "-"},
    "M5b_Hybrid_GBDT":   {"label": "M5b: Hybrid-GBDT",           "color": "#2E8B57", "marker": "X", "ls": "-"},
    "M5c_Hybrid_GNN":    {"label": "M5c: Hybrid-GNN",            "color": "#0072B2", "marker": "*", "ls": "-"},
}


def export_stage3b_fig1(s3b: dict, out_dir: str) -> str:
    set_native_pdf_style(base_font=8.5)
    e3 = s3b["eval3_sample_efficiency"]
    ns = np.array(e3["n_values"], dtype=float)
    curves = e3["curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"wspace": 0.24})

    plot_models = [
        "M2a_Pure_GBDT", "M2b_Pure_MLP", "M3_Pure_GNN", "M4_Pure_GP",
        "M1_Physics", "M5a_Hybrid_Ridge", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN",
    ]

    for ax, metric_key, std_key, title, panel_tag in [
        (ax1, "pin_rms_mean", "pin_rms_std", "Test A Overall Extrapolation (N = 16, 20, 24)", "a"),
        (ax2, "clustered_rms_mean", "clustered_rms_std", "Test A Clustered Extrapolation (Hardest Regime)", "b"),
    ]:
        ax.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
        ax.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, zorder=2)

        for m in plot_models:
            st = MODEL_STYLES[m]
            ys = np.array([curves[m][str(int(n))][metric_key] for n in ns], dtype=float)
            sd = np.array([curves[m][str(int(n))][std_key] for n in ns], dtype=float)
            lw = 2.05 if m in ("M1_Physics", "M5b_Hybrid_GBDT") else (1.7 if m.startswith("M5") else 1.35)
            ms = 5.6 if m in ("M5b_Hybrid_GBDT", "M5c_Hybrid_GNN") else 4.6
            zo = 7 if m == "M5b_Hybrid_GBDT" else (6 if m.startswith(("M1", "M5")) else 4)
            ax.plot(
                ns, ys, color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=lw, ms=ms, mec="white", mew=0.45, label=st["label"], zorder=zo,
            )
            ax.fill_between(
                ns, np.maximum(ys - sd, 0.4), ys + sd,
                color=st["color"], alpha=0.10, lw=0, zorder=zo - 1,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(int(n)) for n in ns])
        ax.set_xlabel("Number of Block A training layouts ($n$)")
        ax.set_ylabel("Per-pin absorption RMS error (%)")
        ax.set_title(title, pad=8)
        ax.set_ylim(0.85, 72.0 if panel_tag == "a" else 110.0)
        yticks = [1, 2, 5, 10, 20, 50] if panel_tag == "a" else [1, 2, 5, 10, 20, 50, 100]
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y}%" for y in yticks])
        ax.grid(True, which="major", color="#E5E9EE", lw=0.6, zorder=0)
        ax.text(-0.12, 1.04, panel_tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
        ax.text(1.08, MC_NOISE_FLOOR_PCT * 0.94, "MC noise floor (1.16%)",
                fontsize=7.3, color="#37434F", va="top", ha="left")

    p_n1 = curves["M1_Physics"]["1"]["pin_rms_mean"]
    hr_n1 = curves["M5a_Hybrid_Ridge"]["1"]["pin_rms_mean"]
    hg_n200 = curves["M5b_Hybrid_GBDT"]["200"]["pin_rms_mean"]
    p_n200 = curves["M1_Physics"]["200"]["pin_rms_mean"]
    ax1.annotate(
        f"$n=1$: Physics {p_n1:.2f}%\nHybrid-Ridge {hr_n1:.2f}%",
        xy=(1.0, hr_n1), xytext=(1.55, 1.48), fontsize=7.1, color="#1E3A5F",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7FAFC", ec="#B8C7D6", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#1E3A5F", lw=0.7),
    )
    ax1.annotate(
        f"$n=200$: Hybrid-GBDT {hg_n200:.2f}%\n(Physics {p_n200:.2f}%)",
        xy=(200.0, hg_n200), xytext=(22.0, 1.36), fontsize=7.1, color="#1E6B43",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F2FAF5", ec="#99CBB0", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#1E6B43", lw=0.7),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08),
        ncol=4, frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2",
    )
    return save_native_pdf(fig, out_dir, "stage3b_fig1_sample_efficiency.pdf")


def export_stage3b_fig2(s3b: dict, out_dir: str) -> str:
    set_native_pdf_style(base_font=8.5)
    e1 = s3b["eval1_5fold_cv"]["models"]
    e2 = s3b["eval2_test_a"]["models"]

    models_order = [
        "M2a_Pure_GBDT", "M2b_Pure_MLP", "M3_Pure_GNN", "M4_Pure_GP",
        "M1_Physics", "M5a_Hybrid_Ridge", "M5b_Hybrid_GBDT", "M5c_Hybrid_GNN",
    ]
    short_labels = [
        "Pure\nGBDT", "Pure\nMLP", "Pure\nGNN", "Pure\nGP",
        "Pure\nPhysics", "Hybrid\nRidge", "Hybrid\nGBDT", "Hybrid\nGNN",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.24})

    x = np.arange(len(models_order))
    w = 0.20
    regimes = [
        (r"In-Dist 5-Fold CV ($N \leq 12$)", "#5A7D9A", lambda m: (e1[m]["pin_rms_pct"], e1[m].get("pin_rms_pct_std", 0.0))),
        ("Test A: Symmetric",                "#2E8B57", lambda m: (e2[m]["by_family"]["Symmetric"]["pin_rms_pct"], e2[m]["by_family"]["Symmetric"].get("pin_rms_pct_std", 0.0))),
        ("Test A: Random",                   "#E69F00", lambda m: (e2[m]["by_family"]["Random"]["pin_rms_pct"], e2[m]["by_family"]["Random"].get("pin_rms_pct_std", 0.0))),
        ("Test A: Clustered",                "#C85A32", lambda m: (e2[m]["by_family"]["Clustered"]["pin_rms_pct"], e2[m]["by_family"]["Clustered"].get("pin_rms_pct_std", 0.0))),
    ]

    ax1.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax1.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    max_y = 0.0
    for idx, (rlabel, col, getter) in enumerate(regimes):
        vals, errs = zip(*[getter(m) for m in models_order])
        vals_arr = np.array(vals, dtype=float)
        errs_arr = np.array(errs, dtype=float)
        max_y = max(max_y, float(np.max(vals_arr + errs_arr)))
        pos = x + (idx - 1.5) * w
        bars = ax1.bar(
            pos, vals_arr, width=w * 0.92, yerr=errs_arr,
            color=col, edgecolor="white", linewidth=0.5,
            error_kw=dict(ecolor="#222222", lw=0.7, capsize=1.8),
            label=rlabel, zorder=3,
        )
        if idx == 3:
            for b, v, er in zip(bars, vals_arr, errs_arr):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, v + er + 0.35, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.8, color="#8E3616", fontweight="bold",
                )

    ax1.axvline(3.5, color="#8A99A8", ls="--", lw=0.8, zorder=2)
    ax1.set_ylim(0.0, max_y * 1.24)
    ax1.text(1.5, max_y * 1.13, "Pure Data-Driven ML", ha="center", va="bottom", fontsize=8.0, color="#6A4035", fontweight="bold")
    ax1.text(5.5, max_y * 1.13, "Physics & Hybrid Physics+ML", ha="center", va="bottom", fontsize=8.0, color="#1E3A5F", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.6)
    ax1.set_ylabel("Per-pin absorption RMS error (%)")
    ax1.set_title("Per-Pin Absorption: In-Dist CV vs Test A Extrapolation", pad=10)
    ax1.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax1.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.88),
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.2,
    )
    ax1.text(-0.10, 1.04, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="bottom")

    w2 = 0.34
    k_cv = np.array([e1[m]["k_rms_pcm"] for m in models_order], dtype=float)
    k_ta = np.array([e2[m]["overall"]["k_rms_pcm"] for m in models_order], dtype=float)
    k_ta_sd = np.array([e2[m]["overall"].get("k_rms_pcm_std", 0.0) for m in models_order], dtype=float)

    ax2.axhspan(0.0, MC_K_NOISE_PCM, color="#DCE3EA", alpha=0.55, zorder=1)
    ax2.axhline(MC_K_NOISE_PCM, color="#4D5D6C", ls=":", lw=1.1, label="MC $k$ floor (43 pcm)", zorder=2)

    ax2.bar(x - w2 / 2, k_cv, width=w2 * 0.92, color="#5A7D9A", edgecolor="white", lw=0.5, label="In-Dist 5-Fold CV", zorder=3)
    b2 = ax2.bar(
        x + w2 / 2, k_ta, width=w2 * 0.92, yerr=k_ta_sd,
        color="#1E3A5F", edgecolor="white", lw=0.5,
        error_kw=dict(ecolor="#222222", lw=0.7, capsize=1.8),
        label="Test A Overall ($N = 16$–$24$)", zorder=3,
    )
    for b, v, er in zip(b2, k_ta, k_ta_sd):
        ax2.text(
            b.get_x() + b.get_width() / 2.0, v + er + 22.0, f"{v:.0f}",
            ha="center", va="bottom", fontsize=6.8, color="#1E3A5F", fontweight="bold",
        )

    ax2.axvline(3.5, color="#8A99A8", ls="--", lw=0.8, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.4)
    ax2.set_ylabel(r"Assembly $k_\infty$ RMS error (pcm)")
    ax2.set_ylim(0.0, float(np.max(k_ta + k_ta_sd)) * 1.18)
    ax2.set_title(r"Assembly $k_\infty$ Prediction (Unfitted Two-Group $w$)", pad=10)
    ax2.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.2)
    ax2.text(-0.14, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="bottom")

    return save_native_pdf(fig, out_dir, "stage3b_fig2_extrapolation_breakdown.pdf")


def export_stage3b_fig3(s3b: dict, out_dir: str) -> str:
    set_native_pdf_style(base_font=8.5)
    per_reg = s3b["eval4_ood_transfer"]["per_regime"]
    cids = [
        "gd2pct", "gd4pct", "gd12pct",
        "boron600", "boron1200", "rho045", "rho065", "rho076", "enr3pct",
        "erbia6pct", "b4c2pct",
    ]
    xlabels = [
        "B01\n2% Gd", "B02\n4% Gd", "B03\n12% Gd",
        "B04\n600B", "B05\n1200B",
        "B06\n" + r"$\rho$0.45", "B07\n" + r"$\rho$0.65", "B08\n" + r"$\rho$0.76",
        "B09\n3% U", "B10\n" + r"Er$_2$O$_3$", "B11\n" + r"B$_4$C",
    ]
    x = np.arange(len(cids))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.6, 7.6), sharex=True, gridspec_kw={"hspace": 0.28})

    w1 = 0.19
    zs_series = [
        ("M2a_Pure_GBDT",   "Pure GBDT (0-shot)",                         "#D55E00"),
        ("M3_Pure_GNN",     "Pure GNN (0-shot)",                          "#CC79A7"),
        ("M1_Physics_phi2", r"Pure Physics (0-shot, clean $\bar{\phi}_2$)", "#1E3A5F"),
        ("M5b_Hybrid_GBDT", "Hybrid-GBDT (0-shot, frozen ML)",            "#2E8B57"),
    ]
    ax1.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax1.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    for idx, (key, lbl, col) in enumerate(zs_series):
        vals = np.array([per_reg[c]["zero_shot"][key]["pin_rms_pct"] for c in cids], dtype=float)
        pos = x + (idx - 1.5) * w1
        ax1.bar(pos, vals, width=w1 * 0.90, color=col, edgecolor="white", lw=0.45, label=lbl, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.85, 420.0)
    ax1.set_yticks([1, 2, 5, 10, 25, 60, 150])
    ax1.set_yticklabels(["1%", "2%", "5%", "10%", "25%", "60%", "150%"])
    ax1.axvline(2.5, color="#8A99A8", ls="--", lw=0.8)
    ax1.axvline(8.5, color="#8A99A8", ls="--", lw=0.8)
    ax1.text(1.0, 255.0, "Absorber wt% Change\n(0-shot blind to $s_0$)", ha="center", va="center", fontsize=7.5, color="#6A4035", fontweight="bold")
    ax1.text(5.5, 255.0, "Host Lattice Perturbations (Test B)\n" + r"(Clean 2G $\bar{\phi}_2$-scaling transfers zero-shot)", ha="center", va="center", fontsize=7.5, color="#1E3A5F", fontweight="bold")
    ax1.text(9.5, 255.0, "Test C\n(New Absorber)", ha="center", va="center", fontsize=7.5, color="#7A3E65", fontweight="bold")
    ax1.set_ylabel("Per-pin RMS error (%, log)")
    ax1.set_title("Zero-Shot OOD Transfer (0 Target Poisoned Runs; 9 Held-Out Runs / Regime)", pad=28)
    ax1.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5,
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.0,
    )
    ax1.text(-0.07, 1.08, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="bottom")

    w2 = 0.165
    os_series = [
        ("M2a_Pure_GBDT_scale", "Pure GBDT (1-shot scale)",        "#D55E00"),
        ("M3_Pure_GNN_scale",   "Pure GNN (1-shot scale)",         "#CC79A7"),
        ("M1_Physics_2p",       "Pure Physics (1-shot 2-param)",   "#1E3A5F"),
        ("M5b_Hybrid_GBDT_2p",  "Hybrid-GBDT (1-shot, frozen ML)", "#2E8B57"),
        ("M5c_Hybrid_GNN_2p",   "Hybrid-GNN (1-shot, frozen GNN)", "#0072B2"),
    ]
    ax2.axhspan(0.0, MC_NOISE_FLOOR_PCT, color="#DCE3EA", alpha=0.55, zorder=1)
    ax2.axhline(MC_NOISE_FLOOR_PCT, color="#4D5D6C", ls=":", lw=1.1, label="MC noise floor (1.16%)", zorder=2)

    ymax_b = 0.0
    for idx, (key, lbl, col) in enumerate(os_series):
        vals = np.array([per_reg[c]["one_shot"][key]["pin_rms_pct"] for c in cids], dtype=float)
        ymax_b = max(ymax_b, float(np.max(vals)))
        pos = x + (idx - 2.0) * w2
        bars = ax2.bar(pos, vals, width=w2 * 0.90, color=col, edgecolor="white", lw=0.45, label=lbl, zorder=3)
        if key == "M5b_Hybrid_GBDT_2p":
            for b, v in zip(bars, vals):
                ax2.text(
                    b.get_x() + b.get_width() / 2.0, v + 0.25, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.6, color="#1B5E3A", fontweight="bold",
                )

    ax2.axvline(2.5, color="#8A99A8", ls="--", lw=0.8)
    ax2.axvline(8.5, color="#8A99A8", ls="--", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=7.8)
    ax2.set_ylabel("Per-pin RMS error (%)")
    ax2.set_ylim(0.0, min(max(ymax_b * 1.24, 13.0), 20.0))
    ax2.set_title("1-Shot Anchor Recalibration (Single 12-Pin Anchor; Residual ML/GNN Kept 100% Frozen)", pad=8)
    ax2.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax2.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=7.1)
    ax2.text(-0.07, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="bottom")

    return save_native_pdf(fig, out_dir, "stage3b_fig3_ood_regime_transfer.pdf")


# =============================================================================
# 4. Stage 3C Figure (Ablation + 10k Screening) — Native Matplotlib PDF
# =============================================================================
def draw_mini_assembly(
    ax: plt.Axes,
    pins_rc: Sequence[Sequence[int]],
    fuel_pins: Sequence[Sequence[int]],
    guide_tubes: Sequence[Sequence[int]],
    pin_color: str,
    title: str,
) -> None:
    ax.set_xlim(-0.5, 16.5)
    ax.set_ylim(16.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_color("#5A6572")

    ax.scatter([c for _, c in fuel_pins], [r for r, _ in fuel_pins], s=2.2, color="#E3E8EE", marker="s", linewidths=0, zorder=1)
    ax.scatter([c for _, c in guide_tubes], [r for r, _ in guide_tubes], s=5.5, color="#FFFFFF", edgecolor="#607080", marker="o", linewidths=0.55, zorder=2)
    ax.scatter([c for _, c in pins_rc], [r for r, _ in pins_rc], s=11.0, color=pin_color, edgecolor="white", marker="o", linewidths=0.35, zorder=3)
    ax.set_title(title, fontsize=6.6, fontweight="bold", pad=2.5, color="#1F2933")


def export_stage3c_fig1(
    s3c: dict,
    r2: dict,
    plot_arrays: dict,
    fuel_pins: Sequence[Sequence[int]],
    guide_tubes: Sequence[Sequence[int]],
    out_dir: str,
) -> str:
    set_native_pdf_style(base_font=8.5)
    ablation_summary = s3c["task1_ablation"]
    screening_summary = s3c["task2b_10k_screening"]
    pa = r2["part_a_screening_verification"]
    v01 = [x for x in pa["per_layout"] if x["run_id"] == "V01_screen_top1_D4"][0]
    v06 = [x for x in pa["per_layout"] if x["run_id"] == "V06_screen_worst_cluster"][0]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.15), gridspec_kw={"width_ratios": [1.04, 1.16], "wspace": 0.24}
    )

    subs = ablation_summary["subsets"]
    eval_groups = [
        ("In-Dist.\n5-Fold CV",            lambda d: d["cv_pin_rms_pct"]),
        ("Test A\nAll ($N=16$–$24$)",      lambda d: d["test_a_all_pin_rms_pct"]),
        ("Test A\nClustered",              lambda d: d["test_a_clus_pin_rms_pct"]),
        ("OOD 11-Reg.\n(1-Shot)",          lambda d: d["ood_1shot"]["all_11_ood_pin_rms_pct"]),
    ]
    bar_specs = [
        ("A0_Pure_Physics", "GBDT",  "A0: Pure Physics",               "#4D5D6C", None),
        ("A1_GT_only",      "GBDT",  "A1: +GT adjacency only (GBDT)",  "#0072B2", None),
        ("A2_Cluster_only", "GBDT",  "A2: +Cluster/shadowing (GBDT)",  "#E69F00", None),
        ("A3_Full_Hybrid",  "Ridge", "A3: Full local Hybrid-Ridge",    "#56B4E9", "//"),
        ("A3_Full_Hybrid",  "GBDT",  "A3: Full local Hybrid-GBDT",     "#2E8B57", None),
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
    ax1.legend(
        loc="upper left", ncol=2, frameon=True,
        facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=6.5, columnspacing=0.8,
    )
    ax1.text(-0.11, 1.04, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", va="bottom")

    # Panel b: True reactivity worth Delta rho (pcm) across 10,000 N=16 layouts + OpenMC-verified extremes
    drho = plot_arrays["drho_hyb_pcm"]
    oct_m, rand_m = plot_arrays["oct_mask"], plot_arrays["rand_mask"]
    clus_m, disp_m = plot_arrays["clus_mask"], plot_arrays["disp_mask"]

    bins = np.linspace(float(np.min(drho)) - 150.0, float(np.max(drho)) + 150.0, 52)

    def plot_scaled_hist(vals: np.ndarray, col: str, ec: str, alpha: float, lw: float, lbl: str, zo: int) -> None:
        counts, edges = np.histogram(vals, bins=bins, density=True)
        ax2.bar(
            edges[:-1], counts * 1e3, width=np.diff(edges), align="edge",
            color=col, alpha=alpha, edgecolor=ec, lw=lw, label=lbl, zorder=zo,
        )

    plot_scaled_hist(drho[clus_m], "#C85A32", "#9C3F1E", 0.42, 0.45, f"Clustered unc. ($n={int(np.sum(clus_m)):,}$)", 2)
    plot_scaled_hist(drho[rand_m], "#7C8FA1", "#516273", 0.36, 0.45, f"Random unc. ($n={int(np.sum(rand_m)):,}$)", 3)
    plot_scaled_hist(drho[oct_m],  "#1E3A5F", "#102540", 0.46, 0.55, f"Exhaustive $D_4$ ($n={int(np.sum(oct_m)):,}$)", 4)
    plot_scaled_hist(drho[disp_m], "#2E8B57", "#1C603B", 0.44, 0.50, f"Dispersed unc. ($n={int(np.sum(disp_m)):,}$)", 5)

    drho_worst_surr = float(v06["hybrid_gbdt"]["delta_rho_pcm"])
    drho_worst_mc = float(v06["mc_delta_rho_pcm"])
    drho_best_surr = float(v01["hybrid_gbdt"]["delta_rho_pcm"])
    drho_best_mc = float(v01["mc_delta_rho_pcm"])

    ymax_b = ax2.get_ylim()[1]
    ax2.set_ylim(0.0, ymax_b * 1.54)
    y_top = ax2.get_ylim()[1]
    ax2.set_xlim(3350.0, 12550.0)

    ax2.axvline(drho_worst_surr, ymin=0.0, ymax=0.52, color="#B23A1C", ls="--", lw=1.15, zorder=6)
    ax2.axvline(drho_best_surr, ymin=0.0, ymax=0.52, color="#1B6B3F", ls="--", lw=1.15, zorder=6)
    # OpenMC-verified extreme markers along x-axis baseline
    ax2.scatter(
        [drho_worst_mc, drho_best_mc], [y_top * 0.035, y_top * 0.035],
        marker="D", s=46, c=["#9C2D12", "#155432"], edgecolor="white", lw=0.8, zorder=9,
        label="OpenMC-verified extremes (V06, V01)",
    )

    tp = screening_summary["throughput_benchmark"]
    sp_3 = tp["hybrid_gbdt_3seed_speedup_vs_openmc"] / 1e6
    callout_txt = (
        "10,000 $N=16$ layouts (2-vCPU)\n"
        f"Hybrid-GBDT (3-seed): {tp['hybrid_gbdt_3seed_10k_total_s']:.2f} s ({sp_3:.2f}" + r"$\times 10^6\times$)" + "\n"
        f"Physics only: {tp['physics_10k_total_s']:.2f} s ({tp['physics_ms_per_layout']:.3f} ms/layout)\n"
        r"OpenMC $\Delta\rho$ spread: 8,039 pcm (surr. 7,964)"
    )
    ax2.text(
        0.025, 0.965, callout_txt, transform=ax2.transAxes, va="top", ha="left", fontsize=6.3,
        color="#1A2634", bbox=dict(boxstyle="round,pad=0.30", fc="#F7FAFC", ec="#B8C7D6", lw=0.7), zorder=8,
    )

    ax2.annotate(
        f"Worst cluster (V06)\nMC {drho_worst_mc:,.0f} | Surr. {drho_worst_surr:,.0f} pcm",
        xy=(drho_worst_mc, y_top * 0.06), xytext=(4450.0, y_top * 0.36),
        fontsize=6.3, color="#9C2D12", fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E0B4A8", alpha=0.95, lw=0.55),
        arrowprops=dict(arrowstyle="->", color="#B23A1C", lw=0.85),
        zorder=7,
    )
    ax2.annotate(
        f"Best $D_4$ (V01)\nMC {drho_best_mc:,.0f} | Surr. {drho_best_surr:,.0f} pcm",
        xy=(drho_best_mc, y_top * 0.06), xytext=(9550.0, y_top * 0.50),
        fontsize=6.3, color="#155432", fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#A8D5BA", alpha=0.95, lw=0.55),
        arrowprops=dict(arrowstyle="->", color="#1B6B3F", lw=0.85, connectionstyle="arc3,rad=0.10"),
        zorder=7,
    )

    inset_w = ax2.inset_axes([0.55, 0.63, 0.19, 0.30])
    draw_mini_assembly(inset_w, plot_arrays["worst_all_rc"], fuel_pins, guide_tubes, "#C85A32", "Worst (V06)")
    inset_b = ax2.inset_axes([0.775, 0.63, 0.19, 0.30])
    draw_mini_assembly(inset_b, plot_arrays["best_oct_rc"], fuel_pins, guide_tubes, "#2E8B57", r"Best $D_4$ (V01)")

    ax2.set_xlabel(r"Predicted 16-pin Gd reactivity worth $\Delta\rho = (1/k_\infty - 1/k_0)\times 10^5$ (pcm)")
    ax2.set_ylabel(r"Candidate density ($\times 10^{-3}\ \mathrm{pcm}^{-1}$)")
    ax2.set_title("Fast 10,000-Layout $N=16$ Screening & OpenMC Verification", pad=9)
    ax2.grid(True, axis="y", color="#E5E9EE", lw=0.6, zorder=0)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
        frameon=True, facecolor="#FAFBFD", edgecolor="#D5DCE2", fontsize=6.7,
    )
    ax2.text(-0.09, 1.04, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", va="bottom")

    return save_native_pdf(fig, out_dir, "stage3c_fig1_ablation_and_screening.pdf")


def build_stage3a_pin_records(compiled: dict, s3a: dict, a3_mod) -> tuple[list[dict], list[dict]]:
    """Compute exact full-precision pure-physics pin residual records matching Stage 3A JSON verbatim."""
    kernels_by_clean = {}
    k0_mc_by_clean = {}
    w_by_clean = {}
    for cid, cr in sorted(compiled["clean_runs"].items()):
        c2g = cr["two_group_constants"]
        geom = cr.get("geometry", {})
        H_full, meta = a3_mod.build_full_264_kernel(
            c2g,
            assy_pitch_cm=float(geom.get("assembly_pitch_cm", a3_mod.ASSY_PITCH_CM)),
            r_pin_cm=float(geom.get("r_fuel_cm", a3_mod.R_FUEL_CM)),
            max_mode=60,
            subtract_self=True,
        )
        kernels_by_clean[cid] = H_full
        k0_mc_by_clean[cid] = float(cr["k_inf"])
        w_by_clean[cid] = float(meta["w_2g"])

    run_objs = [a3_mod.prepare_run_arrays(r, kernels_by_clean) for r in compiled["runs"]]
    nom_train = [r for r in run_objs if r["split"] == "train_cv"]
    nom_testA = [r for r in run_objs if r["split"] == "test_extrap_A"]
    # Refit at full float precision (identical to analyze_stage3a.py) so rounding matches JSON to 0.00%
    s0_nom, lam_nom, _ = a3_mod.fit_regime_parameters(nom_train, fix_lambda=None)
    ev_tr = a3_mod.evaluate_model_on_runs(nom_train, s0_nom, lam_nom, k0_mc_by_clean, w_by_clean)
    ev_ta = a3_mod.evaluate_model_on_runs(nom_testA, s0_nom, lam_nom, k0_mc_by_clean, w_by_clean)
    blockA_records = ev_tr["pin_records"] + ev_ta["pin_records"]

    blockB_records = []
    for cid, _, _ in a3_mod.REGIME_ORDER[1:]:
        sub = [r for r in run_objs if r["condition_id"] == cid]
        s0_f, lam_f, _ = a3_mod.fit_regime_parameters(sub, fix_lambda=None)
        ev = a3_mod.evaluate_model_on_runs(sub, s0_f, lam_f, k0_mc_by_clean, w_by_clean)
        blockB_records.extend(ev["pin_records"])
    return blockA_records, blockB_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Export all 8 native Matplotlib vector PDFs for the manuscript.")
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/gd_shadowing")
    parser.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/gd_shadowing/figures/manuscript_pdf")
    args = parser.parse_args()

    scripts_dir = os.path.join(args.drive_root, "scripts")
    results_dir = os.path.join(args.drive_root, "results")
    compiled_path = os.path.join(args.drive_root, "dataset", "compiled_dataset.json")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import analyze_stage3a as a3_mod
    import run_stage3c_ablation_screening as s3c_mod

    s3a = json.load(open(os.path.join(results_dir, "stage3a_physics_summary.json"), "r", encoding="utf-8"))
    s3b = json.load(open(os.path.join(results_dir, "stage3b_benchmark_summary.json"), "r", encoding="utf-8"))
    s3c = json.load(open(os.path.join(results_dir, "stage3c_ablation_screening.json"), "r", encoding="utf-8"))
    r1 = json.load(open(os.path.join(results_dir, "revision_step1_audit.json"), "r", encoding="utf-8"))
    r2 = json.load(open(os.path.join(results_dir, "revision_step2_openmc_verify.json"), "r", encoding="utf-8"))
    compiled = json.load(open(compiled_path, "r", encoding="utf-8"))

    exported = []
    exported.append(export_graphical_abstract(s3c, s3c_mod.FUEL_PINS, s3c_mod.GUIDE_TUBE_POSITIONS, args.out_dir))
    exported.append(export_stage3a_fig1(s3a, r1, r2, args.out_dir))
    exported.append(export_stage3a_fig2(s3a, args.out_dir))

    blockA_records, blockB_records = build_stage3a_pin_records(compiled, s3a, a3_mod)
    exported.append(export_stage3a_fig3(blockA_records, blockB_records, args.out_dir))

    exported.append(export_stage3b_fig1(s3b, args.out_dir))
    exported.append(export_stage3b_fig2(s3b, args.out_dir))
    exported.append(export_stage3b_fig3(s3b, args.out_dir))

    # Reconstruct Stage 3C 10k screening histogram array using the exact Stage 3C --figures-only path
    kernels_by_clean = {}
    w_by_clean = {}
    for cid, cr in compiled["clean_runs"].items():
        H_full, meta = s3c_mod.build_full_264_kernel(cr["two_group_constants"])
        kernels_by_clean[cid] = H_full
        w_by_clean[cid] = float(meta["w_2g"])
    all_runs = [s3c_mod.prepare_run(r, kernels_by_clean) for r in compiled["runs"]]
    train_cv = [r for r in all_runs if r["split"] == "train_cv"]
    lookup = s3c_mod.build_264_lookup_tables(compiled["clean_runs"]["A0_clean_nominal"], kernels_by_clean["A0_clean_nominal"])
    s0_nom = float(s3c["task1_ablation"]["full_train_physics_params"]["s0"])
    lam_nom = float(s3c["task1_ablation"]["full_train_physics_params"]["lambda"])
    gbdt_seeds = [s3c_mod.HybridGBDTSubsetModel(list(range(16)), seed=s).fit(train_cv, s0_nom, lam_nom) for s in s3c_mod.SEEDS_3]
    layouts_idx, categories = s3c_mod.generate_10k_n16_candidates(lookup, seed=20260430)
    cat_arr = np.array(categories)
    ap_ens, X_hyb_ens = s3c_mod.eval_batch_physics_and_hybrid_features(layouts_idx, lookup, s0_nom, lam_nom)
    r_hats = [np.clip(m.model.predict(X_hyb_ens), -0.35, 0.35).reshape(layouts_idx.shape) for m in gbdt_seeds]
    a_hyb_ens = ap_ens * (1.0 + np.mean(r_hats, axis=0))
    k0_nom = float(compiled["clean_runs"]["A0_clean_nominal"]["k_inf"])
    dk_hyb_pcm = w_by_clean["A0_clean_nominal"] * np.sum(a_hyb_ens, axis=1) * 1e5
    k_pred_hyb = k0_nom - dk_hyb_pcm * 1e-5
    drho_hyb_pcm = (1.0 / k_pred_hyb - 1.0 / k0_nom) * 1e5
    plot_arrays = {
        "dk_hyb_pcm": dk_hyb_pcm,
        "drho_hyb_pcm": drho_hyb_pcm,
        "oct_mask": cat_arr == "octant_symmetric",
        "rand_mask": cat_arr == "unconstrained_random",
        "clus_mask": cat_arr == "unconstrained_clustered",
        "disp_mask": cat_arr == "unconstrained_dispersed",
        "best_oct_rc": s3c["task2b_10k_screening"]["extremes"]["best_octant_symmetric"]["pins_rc"],
        "worst_all_rc": s3c["task2b_10k_screening"]["extremes"]["worst_overall_max_shadowing"]["pins_rc"],
    }
    exported.append(export_stage3c_fig1(s3c, r2, plot_arrays, s3c_mod.FUEL_PINS, s3c_mod.GUIDE_TUBE_POSITIONS, args.out_dir))

    print("EXPORTED_8_NATIVE_PDFS:")
    for p in exported:
        sz = os.path.getsize(p)
        print(f"  {os.path.basename(p):<46} {sz:>9,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
