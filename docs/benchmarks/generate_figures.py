#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
"""
Generate all 18 unified, publication-grade benchmark figures for RELION-5 Neon.
Reads canonical 100% public measurements from benchmark_data.json in the same directory.

Design rules:
- Single immutable colorblind-safe palette (Okabe-Ito derived) across every figure.
- Strictly linear axes for wall-time, speedup (<20x), and VRAM panels.
- Explicit [Log10 Scale] badge for multi-order-of-magnitude log plots only.
- Uniform figure geometry and 300 DPI across all 18 figures.
- Zero floating prose text boxes on any plot (provenance notes belong in BENCHMARKS.md captions).
- Generic hardware specifications (no internal hostnames or unpublished datasets).
- Zero em-dashes or en-dashes anywhere in labels, titles, or annotations.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "benchmark_data.json"

# Immutable Global Colorblind-Safe Palette (Okabe-Ito derived, 6 GPU tiers)
C_STOCK   = "#6E7781"  # Slate Gray:   Stock RELION 5.1.1 baseline
C_STOCK_D = "#424A53"
C_STOCK_L = "#A0AAB4"
C_NEON    = "#009E73"  # Neon Teal:    RTX 4090 (24 GiB, sm_89)
C_NEON_D  = "#00664B"
C_BLKW    = "#0072B2"  # Cobalt Blue:  RTX PRO 4000 Blackwell (24 GiB, sm_120)
C_BLKW_D  = "#004C7A"
C_ADA4K   = "#56B4E9"  # Sky Blue:     RTX 4000 Ada (20 GiB, sm_89)
C_ADA4K_D = "#1E78B4"
C_3080    = "#E69F00"  # Amber:        RTX 3080 Ti (12 GiB, sm_86)
C_3080_D  = "#996600"
C_2080    = "#7B5EA7"  # Violet:       RTX 2080 Ti (11 GiB, sm_75)
C_2080_D  = "#4F3873"
C_Q5000   = "#CC79A7"  # Rose:         Quadro RTX 5000 (16 GiB, sm_75)
C_Q5000_D = "#8C3D6B"
C_ALT     = "#E69F00"
C_ALT_D   = "#996600"
C_WARN    = "#D55E00"  # Vermilion:    VRAM ceiling / warning
C_WARN_D  = "#8A3B00"
C_TEXT    = "#1F2328"
C_MUTED   = "#57606A"
C_BG_ALT  = "#F6F8FA"
C_BORDER  = "#D0D7DE"

TIER_COL = {
    "stock": (C_STOCK, C_STOCK_D),
    "4090": (C_NEON, C_NEON_D),
    "blackwell": (C_BLKW, C_BLKW_D),
    "ada4k": (C_ADA4K, C_ADA4K_D),
    "3080ti": (C_3080, C_3080_D),
    "2080ti": (C_2080, C_2080_D),
    "q5000": (C_Q5000, C_Q5000_D),
}

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": C_BORDER,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E6EAEF",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": C_BORDER,
    "legend.fontsize": 8.3,
})


def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def r1(v):
    """Standard half-up 1-decimal string avoiding IEEE-754 banker's rounding surprises."""
    return f"{v + 1e-9:.1f}"


def r2(v):
    """Standard half-up 2-decimal string avoiding IEEE-754 banker's rounding surprises."""
    return f"{v + 1e-9:.2f}"


def annotate_vbars(ax, bars, fmt="{:.0f}s", fontsize=7.6, color=C_TEXT, dx=0, dy=3, extra=None):
    for i, b in enumerate(bars):
        h = b.get_height()
        if h <= 0:
            continue
        txt = fmt.format(h + 1e-9)
        if extra and extra[i]:
            txt += f"\n{extra[i]}"
        ax.annotate(
            txt,
            xy=(b.get_x() + b.get_width() / 2.0, h),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize, color=color, fontweight="bold",
        )


def tier_legend_patch(label):
    return mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label=label)


# ==============================================================================
# FIGURE 1: All Major SPA Pipeline Jobs (Workflow Order) & 6-GPU Dynamic VRAM
# ==============================================================================
def make_fig1(data):
    fig = plt.figure(figsize=(18.4, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[0.85, 1.15], hspace=0.44, wspace=0.44)
    ax1 = fig.add_subplot(gs[:, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    wls = data["fig1_headline"]["workloads"]
    labels = [w["label"] for w in wls]
    speedups = [w["stock_s"] / w["neon_s"] for w in wls]
    times = [w["time_txt"] for w in wls]
    y = np.arange(len(labels))

    ver = data["metadata"].get("version", "v5.0.9")
    ax1.barh(y, speedups, 0.66, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label=f"RELION-5 Neon {ver}")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")

    for yi, (sp, tstr) in enumerate(zip(speedups, times)):
        ax1.text(sp + 0.22, yi, f"{r1(sp)}x  ({tstr})", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=C_NEON_D)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 24.0)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("A. End-to-End Public SPA Jobs in Workflow Order (2x RTX 4090 + 24C CPU)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.76), fontsize=8.3)

    utils = data["fig1_headline"]["gpu_utilities"]
    ulabs = [u["label"] for u in utils]
    usp = [u["stock_s"] / u["neon_s"] for u in utils]
    utxt = [u["time_txt"] for u in utils]
    yu = np.arange(len(ulabs))

    ax_u.barh(yu, usp, 0.60, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85)
    ax_u.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    for yi, (sp, tstr) in enumerate(zip(usp, utxt)):
        ax_u.text(sp + 1.5, yi, f"{r1(sp)}x  ({tstr})", va="center", ha="left",
                  fontsize=8.0, fontweight="bold", color=C_NEON_D)

    ax_u.set_yticks(yu)
    ax_u.set_yticklabels(ulabs, fontsize=8.2)
    ax_u.invert_yaxis()
    ax_u.set_xlim(0, 172)
    ax_u.set_xlabel("Speedup vs Stock CPU Utility (linear scale)")
    ax_u.set_title("B. Opt-In GPU SPA Utilities (Public 80S 360^3)")
    ax_u.grid(axis="x", alpha=0.7)

    vram = data["fig1_headline"]["vram"]
    vlabels = [v["label"] for v in vram]
    v_stock = [v["stock_gib"] for v in vram]
    v_neon = [v["neon_gib"] for v in vram]
    v_caps = [v["cap_gib"] for v in vram]
    v_cols = [TIER_COL[v["tier"]][0] for v in vram]
    v_edgs = [TIER_COL[v["tier"]][1] for v in vram]

    xv = np.arange(len(vlabels))
    w = 0.36
    b_st = ax2.bar(xv - w/2, v_stock, w, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock RELION 5.1.1")
    b_ne = ax2.bar(xv + w/2, v_neon, w, color=v_cols, edgecolor=v_edgs, linewidth=0.9)

    annotate_vbars(ax2, b_st, "{:.1f}G", fontsize=7.2, color=C_MUTED, dy=2)
    for b, ec in zip(b_ne, v_edgs):
        h = b.get_height()
        ax2.annotate(f"{r1(h)}G", xy=(b.get_x() + b.get_width()/2.0, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.4, color=ec, fontweight="bold")

    for i, cap in enumerate(v_caps):
        ax2.hlines(cap, i - 0.44, i + 0.44, colors=C_WARN, linestyles=":", linewidth=1.3)
        ax2.text(i, cap + 0.4, f"{cap:.0f}G", ha="center", va="bottom", fontsize=7.0, color=C_WARN, fontweight="bold")

    ax2.set_ylim(0, 30.5)
    ax2.set_ylabel("Peak GPU VRAM (GiB, linear)")
    ax2.set_title("C. Dynamic Peak VRAM Across All 6 GPU Tiers (360^3, 0 OOMs)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(vlabels, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.7)
    vram_handles = [
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="Stock RELION 5.1.1"),
        tier_legend_patch("RELION-5 Neon (colored by GPU tier)"),
        plt.Line2D([0], [0], color=C_WARN, linestyle=":", linewidth=1.4, label="Physical GPU VRAM limit"),
    ]
    ax2.legend(handles=vram_handles, loc="upper right", fontsize=7.6)

    fig.suptitle(f"RELION-5 Neon {ver} vs Stock RELION 5.1.1: 100% Public Benchmarks Across All Major SPA Jobs",
                 fontsize=13.4, fontweight="bold", y=0.975)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.90, bottom=0.09)
    out = HERE / "fig1_headline_speedups.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 2: 6-GPU / 4-Generation Ladder (Turing, Ampere, Ada, Blackwell)
# ==============================================================================
def make_fig2(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.4), gridspec_kw={"width_ratios": [1.05, 1.25]})
    d2 = data["fig2_six_gpu_ladder"]
    gpus = d2["gpus"]
    g_ids = [g["id"] for g in gpus]
    g_labs = [g["label"] for g in gpus]
    cols = [TIER_COL[gid][0] for gid in g_ids]
    edgs = [TIER_COL[gid][1] for gid in g_ids]

    x = np.arange(len(gpus))
    w = 0.27
    it21 = d2["one_gpu_80s"]["it021_neon_s"]
    vdam = d2["one_gpu_80s"]["vdam_neon_s"]
    init = d2["one_gpu_80s"]["init3d_neon_s"]

    b1 = ax1.bar(x - w, it21, w, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="80S it021 (105k, s)")
    b2 = ax1.bar(x, vdam, w, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.8, label="80S Class2D VDAM (200it, s)")
    b3 = ax1.bar(x + w, init, w, color=C_3080, edgecolor=C_3080_D, linewidth=0.8, label="80S InitialModel K=3 (200it, s)")

    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=6.7, color=C_NEON_D, dy=2)
    annotate_vbars(ax1, b2, "{:.0f}s", fontsize=6.7, color=C_BLKW_D, dy=2)
    annotate_vbars(ax1, b3, "{:.0f}s", fontsize=6.7, color=C_3080_D, dy=2)

    ax1.set_ylim(0, 1360)
    ax1.set_ylabel("Single-GPU Neon Wall Time (seconds, lower is faster)")
    ax1.set_title("A. 1-GPU 80S Throughput Ladder Across 4 NVIDIA Generations")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_labs, fontsize=7.9)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=8.2)

    rows = d2["c3d_360_speedups"]
    ylabs = [r["label"] for r in rows]
    y = np.arange(len(rows))
    h = 0.13
    offsets = np.linspace(-2.5 * h, 2.5 * h, 6)
    short_names = [
        "RTX 4090 (24G, 2x/1x)",
        "PRO 4000 BlkW (24G, 2x/1x)",
        "RTX 4000 Ada (20G, 2x/1x)",
        "RTX 3080 Ti (12G, 1x)",
        "RTX 2080 Ti (11G, 1x)",
        "Quadro RTX 5000 (16G, 1x)",
    ]

    for gi in range(6):
        vals = [r["vals"][gi] for r in rows]
        ax2.barh(y + offsets[gi], vals, h * 0.92, color=cols[gi], edgecolor=edgs[gi], linewidth=0.6, label=short_names[gi])
        for yi, val in enumerate(vals):
            ax2.text(val + 0.16, yi + offsets[gi], f"{r1(val)}x", va="center", ha="left",
                     fontsize=6.6, color=edgs[gi], fontweight="bold")

    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabs, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 18.8)
    ax2.set_xlabel("Speedup vs Stock RELION 5.1.1 on Same Workstation (linear scale)")
    ax2.set_title("B. Speedup vs Stock 5.1.1 Across All 6 GPU Tiers (0 OOMs)")
    ax2.grid(axis="x", alpha=0.7)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), ncol=1, fontsize=7.6)

    fig.suptitle("Cross-Architecture Validation: 6 GPU Tiers Across Turing (sm_75), Ampere (sm_86), Ada (sm_89), and Blackwell (sm_120)",
                 fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig2_cross_architecture_gpus.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 3: Bayesian Polishing (5 Workstations) & Parameter Sensitivity Sweeps
# ==============================================================================
def make_fig3(data):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 6.0), gridspec_kw={"width_ratios": [1.30, 1.0, 1.08]})
    ver = data["metadata"].get("version", "v5.0.9")

    pm = data["fig3_deep_dive"]["polishing_modes"]
    plabs = [m["label"] for m in pm]
    pst = [m["stock_s"] for m in pm]
    pcpu = [m["neon_cpu_s"] for m in pm]
    pgpu = [m["neon_gpu_s"] for m in pm]
    x1 = np.arange(len(plabs))
    w1 = 0.28

    b_st = ax1.bar(x1 - w1, pst, w1, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock 5.1.1 CPU (matched --j)")
    b_cp = ax1.bar(x1, pcpu, w1, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon CPU (matched --j)")
    b_gp = ax1.bar(x1 + w1, pgpu, w1, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.8, label="Neon GPU (--gpu / 2-GPU MPI)")

    annotate_vbars(ax1, b_st, "{:.0f}s", fontsize=6.9, color=C_MUTED, dy=2)
    annotate_vbars(ax1, b_cp, "{:.1f}s", fontsize=6.3, color=C_NEON_D, dx=0, dy=12,
                   extra=[f"{r1(s/c)}x" for s, c in zip(pst, pcpu)])
    annotate_vbars(ax1, b_gp, "{:.1f}s", fontsize=6.3, color=C_ALT_D, dx=4, dy=2,
                   extra=[f"{r1(s/g)}x" for s, g in zip(pst, pgpu)])

    ax1.set_ylim(0, 620)
    ax1.set_ylabel("Wall Time (seconds, linear scale)")
    ax1.set_title("A. Bayesian Polishing Across 5 Workstations (4 CPU Tiers)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(plabs, fontsize=7.6)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.7)

    cs = data["fig3_deep_dive"]["class2d_sweeps"]
    clabs = [c["label"] for c in cs]
    cst = [c["stock_s"] for c in cs]
    cne = [c["neon_s"] for c in cs]
    x2 = np.arange(len(clabs))
    w2 = 0.36

    c1 = ax2.bar(x2 - w2/2, cst, w2, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock 5.1.1")
    c2 = ax2.bar(x2 + w2/2, cne, w2, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label=f"Neon {ver}")
    annotate_vbars(ax2, c1, "{:.0f}s", fontsize=7.1, color=C_MUTED, dy=2)
    annotate_vbars(ax2, c2, "{:.0f}s", fontsize=7.2, color=C_NEON_D, dy=2,
                   extra=[f"{r1(s/n)}x" for s, n in zip(cst, cne)])

    ax2.set_ylim(0, 560)
    ax2.set_ylabel("Wall Time (seconds, linear scale)")
    ax2.set_title("B. Class2D VDAM Sensitivity (80S 20k, 2x 4090)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clabs, fontsize=7.9)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=7.9)

    ps = data["fig3_deep_dive"]["polish_sweeps"]
    slabs = [p["label"] for p in ps]
    sst = [p["stock_s"] for p in ps]
    sgpu = [p["neon_gpu_s"] for p in ps]
    scpu = [p["neon_cpu_s"] for p in ps]
    x3 = np.arange(len(slabs))
    w3 = 0.28

    p1 = ax3.bar(x3 - w3, sst, w3, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock CPU (--j 24)")
    p2 = ax3.bar(x3, sgpu, w3, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.8, label="Neon GPU (--gpu 0 -j 8)")
    p3 = ax3.bar(x3 + w3, scpu, w3, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon CPU (--j 24)")

    annotate_vbars(ax3, p1, "{:.0f}s", fontsize=6.8, color=C_MUTED, dy=2)
    annotate_vbars(ax3, p2, "{:.0f}s", fontsize=6.4, color=C_ALT_D, dx=0, dy=12)
    annotate_vbars(ax3, p3, "{:.1f}s", fontsize=6.4, color=C_NEON_D, dx=3, dy=2,
                   extra=[f"{r1(s/c)}x" for s, c in zip(sst, scpu)])

    ax3.set_ylim(0, 295)
    ax3.set_ylabel("Wall Time (seconds, linear scale)")
    ax3.set_title("C. Polishing Parameter Invariance (CC >= 0.99999)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(slabs, fontsize=7.8)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.7)

    fig.suptitle(f"RELION-5 Neon {ver} Deep Dive: Bayesian Polishing CPU/GPU Crossover & Parameter Sensitivity",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = HERE / "fig3_class2d_initmodel_polishing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 4: 100% Public EMPIAR-10028 Large-Box Scaling (360^3 / 448^3 / 512^3)
# ==============================================================================
def make_fig4(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.4), gridspec_kw={"width_ratios": [1.15, 1.15]})
    jobs = data["fig4_large_box"]["public_80s_30k"]
    labels = [j["label"] for j in jobs]
    sp = [j["stock_s"] / j["neon_s"] for j in jobs]
    vram = [j["vram_gib"] for j in jobs]
    neons = [j["neon_s"] for j in jobs]
    cols = [TIER_COL[j["tier"]][0] for j in jobs]
    edgs = [TIER_COL[j["tier"]][1] for j in jobs]

    y = np.arange(len(labels))
    ax1.barh(y, sp, 0.64, color=cols, edgecolor=edgs, linewidth=0.85)
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    for yi, (val, j, ec) in enumerate(zip(sp, jobs, edgs)):
        ax1.text(val + 0.14, yi, f"{r2(val)}x  ({j['stock_s']:.0f}s -> {j['neon_s']:.0f}s)",
                 va="center", ha="left", fontsize=7.9, fontweight="bold", color=ec)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl.replace("\n", " ") for lbl in labels], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 12.0)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("A. Large-Box 3D Speedups (Public EMPIAR-10028 30k Upsampled)")
    ax1.grid(axis="x", alpha=0.7)

    x = np.arange(len(labels))
    bv = ax2.bar(x, vram, 0.62, color=cols, edgecolor=edgs, linewidth=0.85)
    ax2.axhline(24.0, color=C_WARN, linestyle="--", linewidth=1.3, label="24 GiB Limit (4090 / PRO 4000 BlkW)")
    ax2.axhline(20.0, color=C_ADA4K_D, linestyle=":", linewidth=1.4, label="20 GiB Limit (RTX 4000 Ada)")

    for b, sec, ec in zip(bv, neons, edgs):
        hval = b.get_height()
        if hval >= 17.5:
            ax2.annotate(f"{r1(hval)}G\n({sec:.0f}s)", xy=(b.get_x() + b.get_width()/2.0, hval - 0.5),
                         xytext=(0, 0), textcoords="offset points",
                         ha="center", va="top", fontsize=6.8, color="#FFFFFF", fontweight="bold")
        else:
            ax2.annotate(f"{r1(hval)}G\n({sec:.0f}s)", xy=(b.get_x() + b.get_width()/2.0, hval),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=6.8, color=ec, fontweight="bold")

    ax2.set_ylim(0, 30.0)
    ax2.set_ylabel("Peak GPU VRAM (GiB, linear scale)")
    ax2.set_title("B. Peak GPU VRAM & Wall Time (0 OOMs up to 512^3 + Blush)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4, rotation=22, ha="right")
    ax2.grid(axis="y", alpha=0.7)

    handles = [
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="2x RTX 4090 (24 GiB)"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="2x RTX PRO 4000 Blackwell (24 GiB)"),
        mpatches.Patch(facecolor=C_ADA4K, edgecolor=C_ADA4K_D, label="2x RTX 4000 Ada (20 GiB)"),
        plt.Line2D([0], [0], color=C_WARN, linestyle="--", linewidth=1.3, label="24 GiB VRAM Limit"),
        plt.Line2D([0], [0], color=C_ADA4K_D, linestyle=":", linewidth=1.4, label="20 GiB VRAM Limit"),
    ]
    ax2.legend(handles=handles, loc="upper left", ncol=2, fontsize=7.3)

    fig.suptitle("100% Public Large-Box 3D Scaling (EMPIAR-10028 80S Upsampled to 448^3 & 512^3, --pad 2, 0 OOMs)",
                 fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig4_large_box_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 5: Full End-to-End SPA Pipeline Speedups [Log10 Scale]
# ==============================================================================
def make_fig5(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 7.6), gridspec_kw={"width_ratios": [1.08, 1.0]})

    bg = data["fig5_pipeline"]["betagal"]
    bg_stages = [r["stage"] for r in bg]
    bg_4090 = [r["sp_4090"] for r in bg]
    bg_blkw = [r["sp_blkw"] for r in bg]
    bg_3080 = [r["sp_3080"] for r in bg]
    y1 = np.arange(len(bg_stages))
    h1 = 0.26

    ax1.barh(y1 - h1, bg_4090, h1, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.7, label="Workstation A: 2x RTX 4090 / 24C")
    ax1.barh(y1,      bg_blkw, h1, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.7, label="Workstation E: 2x PRO 4000 BlkW / 12C")
    ax1.barh(y1 + h1, bg_3080, h1, color=C_3080, edgecolor=C_3080_D, linewidth=0.7, label="Workstation C: 1x RTX 3080 Ti / 14C")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)

    for yi, (v4, vb, v3) in enumerate(zip(bg_4090, bg_blkw, bg_3080)):
        ax1.text(v4 * 1.06, yi - h1, f"{r1(v4)}x", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_NEON_D)
        ax1.text(vb * 1.06, yi,      f"{r1(vb)}x", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_BLKW_D)
        ax1.text(v3 * 1.06, yi + h1, f"{r1(v3)}x", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_3080_D)

    ax1.set_xscale("log")
    ax1.set_xlim(1, 32)
    ax1.set_xticks([1, 2, 5, 10, 20])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xticklabels(["1x", "2x", "5x", "10x", "20x"])
    ax1.set_yticks(y1)
    ax1.set_yticklabels(bg_stages, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax1.set_title("A. EMPIAR-10204 Beta-Galactosidase (256^3) [Log10 Scale]")
    ax1.grid(axis="x", which="both", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.0)

    r80 = data["fig5_pipeline"]["ribosome_80s"]
    r_stages = [r["stage"] for r in r80]
    r_sp = [r["sp"] for r in r80]
    r_txt = [r["time_txt"] for r in r80]
    y2 = np.arange(len(r_stages))

    ax2.barh(y2, r_sp, 0.62, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Workstation A: 2x RTX 4090 (sm_89)")
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)

    for yi, (val, tstr) in enumerate(zip(r_sp, r_txt)):
        ax2.text(val * 1.07, yi, f"{r1(val)}x  ({tstr})", va="center", ha="left",
                 fontsize=7.9, fontweight="bold", color=C_NEON_D)

    ax2.set_xscale("log")
    ax2.set_xlim(1, 780)
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_xticklabels(["1x", "2x", "5x", "10x", "20x", "50x", "100x", "200x"])
    ax2.set_yticks(y2)
    ax2.set_yticklabels(r_stages, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax2.set_title("B. EMPIAR-10028 80S (360-512^3) & EMPIAR-10180 [Log10 Scale]")
    ax2.grid(axis="x", which="both", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.2)

    ver = data["metadata"].get("version", "v5.0.9")
    fig.suptitle(f"End-to-End Single-Particle Pipeline Speedups: RELION-5 Neon {ver} vs Stock RELION 5.1.1 [Log10 Scale]",
                 fontsize=13.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig5_full_spa_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 6: 3-Host Saturation Tuning & Gold-Standard Compliance Audit
# ==============================================================================
def make_fig6(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    ver = data["metadata"].get("version", "v5.0.9")

    sw = data["fig6_tuning_gold"]["sweep_3host_it021"]
    labels = sw["labels"]
    x = np.arange(len(labels))
    w = 0.27

    b1 = ax1.bar(x - w, sw["ws_a_4090_s"], w, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.7, label="2x RTX 4090 (24C)")
    b2 = ax1.bar(x,     sw["ws_e_blkw_s"], w, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.7, label="2x PRO 4000 BlkW (12C)")
    b3 = ax1.bar(x + w, sw["ws_b_ada_s"],  w, color=C_ADA4K, edgecolor=C_ADA4K_D, linewidth=0.7, label="2x RTX 4000 Ada (12C)")

    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=6.7, color=C_NEON_D, dy=2)
    annotate_vbars(ax1, b2, "{:.0f}s", fontsize=6.7, color=C_BLKW_D, dy=2)
    annotate_vbars(ax1, b3, "{:.0f}s", fontsize=6.7, color=C_ADA4K_D, dy=2)

    ax1.set_ylim(0, 105)
    ax1.set_ylabel("80S it021 Local Iteration Wall Time (seconds, lower is faster)")
    ax1.set_title("A. Multi-Host Saturation Sweep (-np / -j / --pool, 105k 360^3)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=8.0)

    gs = data["fig6_tuning_gold"]["gold_standard"]
    mlabs = [g["metric"] for g in gs]
    mvals = [g["val"] for g in gs]
    role_col = {"pass": (C_NEON, C_NEON_D), "info": (C_BLKW, C_BLKW_D), "alt": (C_ALT, C_ALT_D)}
    mcols = [role_col[g["role"]][0] for g in gs]
    medgs = [role_col[g["role"]][1] for g in gs]
    y2 = np.arange(len(mlabs))

    ax2.barh(y2, mvals, 0.60, color=mcols, edgecolor=medgs, linewidth=0.8)
    for yi, (v, ec) in enumerate(zip(mvals, medgs)):
        lbl = f"{v:.6f}" if v > 0.99 else f"{v:.4f}"
        ax2.text(min(v + 0.025, 1.03), yi, lbl, va="center", ha="left", fontsize=8.2, fontweight="bold", color=ec)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(mlabs, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.24)
    ax2.set_xlabel("Correlation / FSC Value (linear scale)")
    ax2.set_title("B. Gold-Standard Cryo-EM Compliance Audit (100% PASS)")
    ax2.grid(axis="x", alpha=0.7)
    ax2.legend(handles=[
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="Parity / Null-Noise Pass"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="Same-Half Cross-FSC"),
        mpatches.Patch(facecolor=C_ALT, edgecolor=C_ALT_D, label="Opposite-Half / Negative Control"),
    ], loc="lower right", fontsize=7.6)

    fig.suptitle(f"RELION-5 Neon {ver}: Multi-Workstation Saturation Tuning & Gold-Standard Verification",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig6_tuning_and_gold_standard.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 7: Class3D K/T/Blush/Skip Sweep & SIDESPLITTER CPU vs GPU Matrix
# ==============================================================================
def make_fig7(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.4), gridspec_kw={"width_ratios": [1.32, 1.0]})
    d7 = data["fig7_c3d_and_features"]
    sw = d7["c3d_k_sweep_360_blush"]
    ks = sw["ks"]
    x = np.arange(len(ks))
    series = [
        ("2x RTX 4090 (24G)", sw["4090_x2"], "4090"),
        ("2x PRO 4000 BlkW (24G)", sw["blkw_x2"], "blackwell"),
        ("2x RTX 4000 Ada (20G)", sw["ada4k_x2"], "ada4k"),
        ("1x RTX 3080 Ti (12G)", sw["3080ti"], "3080ti"),
        ("1x RTX 2080 Ti (11G)", sw["2080ti"], "2080ti"),
        ("1x Quadro RTX 5000 (16G)", sw["q5000"], "q5000"),
    ]
    w = 0.13
    offs = np.linspace(-2.5 * w, 2.5 * w, 6)
    for idx, (lbl, vals, tier) in enumerate(series):
        c, ec = TIER_COL[tier]
        bars = ax1.bar(x + offs[idx], vals, w * 0.92, color=c, edgecolor=ec, linewidth=0.65, label=lbl)
        if idx in (0, 1, 3):
            annotate_vbars(ax1, bars, "{:.1f}x", fontsize=6.4, color=ec, dy=2)

    ax1.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax1.set_ylim(0, 15.8)
    ax1.set_ylabel("Speedup vs Stock RELION 5.1.1 (linear scale)")
    ax1.set_title("A. 360^3 Class3D + Blush Parameter Sweep (K=2..8, Align vs Skip)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ks, fontsize=8.4)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6)

    ss = d7["sidesplitter_modes_ws_a"]
    slabs = [s["label"] for s in ss]
    st_cpu = [s["stock_cpu_s"] for s in ss]
    ne_cpu = [s["neon_cpu_s"] for s in ss]
    ne_gpu = [s["neon_gpu_s"] for s in ss]
    xs = np.arange(len(slabs))
    ws = 0.27

    b_s = ax2.bar(xs - ws, st_cpu, ws, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock SIDESPLITTER CPU")
    b_c = ax2.bar(xs,      ne_cpu, ws, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.8, label="Neon SIDESPLITTER CPU")
    b_g = ax2.bar(xs + ws, ne_gpu, ws, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon SIDESPLITTER GPU (--gpu)")

    annotate_vbars(ax2, b_s, "{:.0f}s", fontsize=7.3, color=C_MUTED, dy=2)
    annotate_vbars(ax2, b_c, "{:.0f}s", fontsize=7.2, color=C_BLKW_D, dy=2,
                   extra=[f"{r1(s/c)}x" for s, c in zip(st_cpu, ne_cpu)])
    annotate_vbars(ax2, b_g, "{:.1f}s", fontsize=7.3, color=C_NEON_D, dy=2,
                   extra=[f"{s/g:.0f}x" for s, g in zip(st_cpu, ne_gpu)])

    ax2.set_ylim(0, 275)
    ax2.set_ylabel("Wall Time per Half-Map Pair (seconds, linear scale)")
    ax2.set_title("B. SIDESPLITTER v1.2 Acceleration (256^3 & 360^3, 24C + RTX 4090)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(slabs, fontsize=8.4)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Class3D Parameter Sweep (6 GPU Tiers) & Opt-In SIDESPLITTER GPU Acceleration (35-61x)",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig7_class3d_and_features_matrix.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 8: Silicon Scaling Unlock (Stock vs Neon) & Cold-Cache NVMe vs NFS
# ==============================================================================
def make_fig8(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.6, 6.4), gridspec_kw={"width_ratios": [1.30, 1.0]})
    d8 = data["fig8_hardware_and_io"]
    ver = data["metadata"].get("version", "v5.0.9")

    su = d8["silicon_unlock_vs_ada"]
    slabs = [r["label"] for r in su]
    x = np.arange(len(slabs))
    w = 0.20

    b1 = ax1.bar(x - 1.5*w, [r["stock_blkw_vs_ada"] for r in su], w, color=C_STOCK_L, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock 5.1.1: Blackwell / Ada (same 12C CPU)")
    b2 = ax1.bar(x - 0.5*w, [r["neon_blkw_vs_ada"]  for r in su], w, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.8, label=f"Neon {ver}: Blackwell / Ada (same 12C CPU)")
    b3 = ax1.bar(x + 0.5*w, [r["stock_4090_vs_ada"] for r in su], w, color=C_STOCK, edgecolor=C_TEXT, linewidth=0.7, label="Stock 5.1.1: 2x 4090 (24C) / Ada (12C)")
    b4 = ax1.bar(x + 1.5*w, [r["neon_4090_vs_ada"]  for r in su], w, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label=f"Neon {ver}: 2x 4090 (24C) / Ada (12C)")

    for bars, col, dx in [(b1, C_MUTED, -3), (b2, C_BLKW_D, -1), (b3, C_TEXT, -1), (b4, C_NEON_D, 4)]:
        for b in bars:
            h = b.get_height()
            if h < 1.06:
                ax1.annotate(f"{r2(h)}x", xy=(b.get_x() + b.get_width()/2.0, h - 0.05),
                             xytext=(0, 0), textcoords="offset points",
                             ha="center", va="top", fontsize=5.8, color="#FFFFFF", fontweight="bold")
            else:
                ax1.annotate(f"{r2(h)}x", xy=(b.get_x() + b.get_width()/2.0, h),
                             xytext=(dx, 2), textcoords="offset points",
                             ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")

    ax1.axhline(1.0, color=C_WARN, linestyle="--", linewidth=1.2, label="1.00x (2x RTX 4000 Ada baseline)")
    ax1.set_ylim(0, 2.95)
    ax1.set_ylabel("Relative Throughput vs 2x RTX 4000 Ada (higher is faster)")
    ax1.set_title("A. Stock Flattens Fast GPUs; Neon Unlocks Hardware Scaling")
    ax1.set_xticks(x)
    ax1.set_xticklabels(slabs, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.6)

    io = d8["cold_cache_nvme_vs_nfs"]
    ilabs = [r["label"] for r in io]
    nvme = [r["nvme_s"] for r in io]
    nfs = [r["nfs_s"] for r in io]
    xi = np.arange(len(ilabs))
    wi = 0.36

    bn = ax2.bar(xi - wi/2, nvme, wi, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Local NVMe (cold page cache)")
    bf = ax2.bar(xi + wi/2, nfs,  wi, color=C_WARN, edgecolor=C_WARN_D, linewidth=0.8, label="Shared NFS (cold page cache)")

    annotate_vbars(ax2, bn, "{:.0f}s", fontsize=7.5, color=C_NEON_D, dy=2)
    annotate_vbars(ax2, bf, "{:.0f}s", fontsize=7.5, color=C_WARN_D, dy=2,
                   extra=[f"{r1(f/n)}x slow" for n, f in zip(nvme, nfs)])

    ax2.set_ylim(0, 710)
    ax2.set_ylabel("Wall Time (seconds, 20k 360^3 3-iter Refine3D)")
    ax2.set_title("B. Cold-Cache NVMe vs Shared NFS (Page Cache Evicted)")
    ax2.set_xticks(xi)
    ax2.set_xticklabels(ilabs, fontsize=8.2)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Systems Architecture Insights: GPU Silicon Scaling Unlock (Ada vs Blackwell vs 4090) & Storage I/O Impact",
                 fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig8_hardware_scaling_and_io.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 9: RELION-5 Neon v5.0.3 Release Gains vs v5.0.0 / v5.0.2
# ==============================================================================
def make_fig9(data):
    d9 = data["fig9_v503_gains"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: 1083^3 (360^3 --pad 3, >30 GiB) Exact FP64 Slab/Pencil GPU M-step
    sl = d9["slab1083_pad3"]
    sl_labs = [s["label"] for s in sl]
    sl_cpu = [s["cpu_s"] for s in sl]
    sl_gpu = [s["gpu_s"] for s in sl]
    sl_cols = [TIER_COL[s["tier"]][0] for s in sl]
    sl_edgs = [TIER_COL[s["tier"]][1] for s in sl]
    xa = np.arange(len(sl_labs))
    wa = 0.36

    b_c = ax1.bar(xa - wa/2, sl_cpu, wa, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    b_g = ax1.bar(xa + wa/2, sl_gpu, wa, color=sl_cols, edgecolor=sl_edgs, linewidth=0.85)
    annotate_vbars(ax1, b_c, "{:.0f}s", fontsize=7.3, color=C_MUTED, dy=2)
    for b, cpu_s, gpu_s, ec in zip(b_g, sl_cpu, sl_gpu, sl_edgs):
        ax1.annotate(f"{gpu_s:.0f}s\n{r1(cpu_s/gpu_s)}x", xy=(b.get_x() + b.get_width()/2.0, gpu_s),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=ec, fontweight="bold")
    ax1.set_ylim(0, 1120)
    ax1.set_ylabel("Wall Time (seconds, lower is faster)")
    ax1.set_title("A. Large-Box 1083^3 (--pad 3, >30 GiB) Exact FP64 GPU M-Step")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(sl_labs, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="v5.0.2 CPU FFTW Fallback (RELION_RECON_SLAB_GPU=0)"),
        tier_legend_patch("v5.0.3 Exact FP64 GPU Slab/Pencil (colored by GPU tier, 0 OOMs)"),
    ], loc="upper left", fontsize=7.7)

    # Panel B: Refine3D High --j Scaling Fix (v5.0.0 vs v5.0.3)
    ts = d9["thread_scaling_fix"]
    xb = np.arange(len(ts["labels"]))
    wb = 0.36
    b0 = ax2.bar(xb - wb/2, ts["v500_s"], wb, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Neon v5.0.0 / v5.0.2 (uncapped GPU scorers)")
    b3 = ax2.bar(xb + wb/2, ts["v503_s"], wb, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="Neon v5.0.3 (adaptive GPU scorer cap)")
    annotate_vbars(ax2, b0, "{:.1f}s", fontsize=7.4, color=C_MUTED, dy=2)
    annotate_vbars(ax2, b3, "{:.1f}s", fontsize=7.4, color=C_NEON_D, dy=2,
                   extra=[f"{r2(o/n)}x" if o/n >= 1.04 else "" for o, n in zip(ts["v500_s"], ts["v503_s"])])
    ax2.set_ylim(0, 66)
    ax2.set_ylabel("80S it021 Iteration Wall Time (seconds)")
    ax2.set_title("B. Refine3D High --j Thread-Scaling Fix (105k 360^3)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(ts["labels"], fontsize=8.0)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.0)

    # Panel C: CtfRefine --reg_defocus_sigma 300 (v5.0.2 vs v5.0.3 across all 5 workstations)
    cf = d9["ctf_reg_sig300"]
    xc = np.arange(len(cf))
    wc = 0.36
    c_old = [r["v502_s"] for r in cf]
    c_new = [r["v503_s"] for r in cf]
    c_cols = [TIER_COL[r["tier"]][0] for r in cf]
    c_edgs = [TIER_COL[r["tier"]][1] for r in cf]
    bc0 = ax3.bar(xc - wc/2, c_old, wc, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    bc1 = ax3.bar(xc + wc/2, c_new, wc, color=c_cols, edgecolor=c_edgs, linewidth=0.85)
    annotate_vbars(ax3, bc0, "{:.1f}s", fontsize=7.4, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bc1, c_old, c_new, c_edgs):
        ax3.annotate(f"{r1(n)}s\n{r1(o/n)}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.4, color=ec, fontweight="bold")
    ax3.set_ylim(0, 62)
    ax3.set_ylabel("Wall Time (seconds, Beta-Gal --reg_defocus_sigma 300)")
    ax3.set_title("C. Regularized CtfRefine GPU Acceleration (3.8x-6.7x Faster)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in cf], fontsize=8.2)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="Neon v5.0.2"),
        tier_legend_patch("Neon v5.0.3 GPU FP64 L-BFGS (colored by GPU tier)"),
    ], loc="upper left", fontsize=7.8)

    # Panel D: 1-GPU Class2D VDAM (v5.0.0 vs v5.0.3 across all 6 GPU tiers)
    vd = d9["vdam_1gpu_and_polish"]["vdam_1gpu"]
    xd = np.arange(len(vd))
    wd = 0.36
    v_old = [r["v500_s"] for r in vd]
    v_new = [r["v503_s"] for r in vd]
    v_cols = [TIER_COL[r["tier"]][0] for r in vd]
    v_edgs = [TIER_COL[r["tier"]][1] for r in vd]
    bd0 = ax4.bar(xd - wd/2, v_old, wd, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    bd1 = ax4.bar(xd + wd/2, v_new, wd, color=v_cols, edgecolor=v_edgs, linewidth=0.85)
    annotate_vbars(ax4, bd0, "{:.0f}s", fontsize=7.2, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bd1, v_old, v_new, v_edgs):
        ax4.annotate(f"{n:.0f}s\n{r2(o/n)}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=ec, fontweight="bold")
    ax4.set_ylim(0, 720)
    ax4.set_ylabel("Wall Time (seconds, 80S 105k K=100 200it 1-GPU)")
    ax4.set_title("D. 1-GPU Class2D VDAM Speedup Across All 6 GPU Tiers")
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in vd], fontsize=8.0)
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="Neon v5.0.0"),
        tier_legend_patch("Neon v5.0.3 VDAM Host-Pipeline Opt (colored by GPU tier)"),
    ], loc="upper left", fontsize=7.8)

    fig.suptitle("RELION-5 Neon v5.0.3 Release Gains Over v5.0.0 / v5.0.2 (All Default-ON, Math-Preserving)",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig9_v503_release_gains.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 10: RELION-5 Neon v5.0.4 Release Gains Over v5.0.3 (Group A + B)
# ==============================================================================
def make_fig10(data):
    d10 = data["fig10_v504_gains"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: 2-GPU Class2D VDAM vs 1-GPU across all 4 2-GPU workstations
    vd = d10["vdam_2gpu_vs_1gpu"]
    xa = np.arange(len(vd))
    wa = 0.26
    v_old2 = [r["v503_2gpu_s"] for r in vd]
    v_new1 = [r["v504_1gpu_s"] for r in vd]
    v_new2 = [r["v504_2gpu_s"] for r in vd]
    cols_a = [TIER_COL[r["tier"]][0] for r in vd]
    edgs_a = [TIER_COL[r["tier"]][1] for r in vd]

    ba0 = ax1.bar(xa - wa, v_old2, wa, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    ba1 = ax1.bar(xa,      v_new1, wa, color=C_STOCK_L, edgecolor=C_STOCK_D, linewidth=0.75)
    ba2 = ax1.bar(xa + wa, v_new2, wa, color=cols_a, edgecolor=edgs_a, linewidth=0.9)
    annotate_vbars(ax1, ba0, "{:.0f}s", fontsize=7.0, color=C_MUTED, dy=2)
    annotate_vbars(ax1, ba1, "{:.0f}s", fontsize=7.0, color=C_STOCK_D, dy=2)
    for b, o, n, ec in zip(ba2, v_old2, v_new2, edgs_a):
        ax1.annotate(f"{n:.0f}s\n{r2(o/n)}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=ec, fontweight="bold")
    ax1.set_ylim(0, 265)
    ax1.set_ylabel("Wall Time (seconds, 80S 105k K=100 200 it)")
    ax1.set_title("A. 2-GPU Class2D VDAM Beats 1-GPU on Every 2-GPU Host")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([r["label"] for r in vd], fontsize=8.0)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="v5.0.3 2-GPU VDAM"),
        mpatches.Patch(facecolor=C_STOCK_L, edgecolor=C_STOCK_D, label="v5.0.4 1-GPU VDAM"),
        tier_legend_patch("v5.0.4 2-GPU VDAM (colored by GPU tier)"),
    ], loc="upper left", fontsize=7.7)

    # Panel B: Multi-Body 2-Body Zero-Copy GPU Acceleration Across All 5 Workstations
    mb = d10["multibody_5ws"]
    xb = np.arange(len(mb))
    wb = 0.36
    mb_old = [r["v503_s"] for r in mb]
    mb_new = [r["v504_s"] for r in mb]
    cols_b = [TIER_COL[r["tier"]][0] for r in mb]
    edgs_b = [TIER_COL[r["tier"]][1] for r in mb]

    bb0 = ax2.bar(xb - wb/2, mb_old, wb, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    bb1 = ax2.bar(xb + wb/2, mb_new, wb, color=cols_b, edgecolor=edgs_b, linewidth=0.85)
    annotate_vbars(ax2, bb0, "{:.0f}s", fontsize=7.2, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bb1, mb_old, mb_new, edgs_b):
        ax2.annotate(f"{n:.0f}s\n{r2(o/n)}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=ec, fontweight="bold")
    ax2.set_ylim(0, 930)
    ax2.set_ylabel("Paired Wall Time per Workstation Scope (seconds)")
    ax2.set_title("B. Multi-Body 2-Body GPU Acceleration Across All 5 Workstations")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in mb], fontsize=7.9)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="v5.0.3 (RELION_MULTIBODY_GPU_OPT=0)"),
        tier_legend_patch("v5.0.4 Zero-Copy Multi-Body GPU (colored by GPU tier)"),
    ], loc="upper right", fontsize=7.7)

    # Panel C: Tight-VRAM 2-Stream 1083^3 Slab & Small-L2 diff2_fine Swizzling
    tl = d10["tight_vram_slab_and_l2"]
    xc = np.arange(len(tl))
    wc = 0.36
    tl_old = [r["v503_s"] for r in tl]
    tl_new = [r["v504_s"] for r in tl]
    cols_c = [TIER_COL[r["tier"]][0] for r in tl]
    edgs_c = [TIER_COL[r["tier"]][1] for r in tl]

    bc0 = ax3.bar(xc - wc/2, tl_old, wc, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    bc1 = ax3.bar(xc + wc/2, tl_new, wc, color=cols_c, edgecolor=edgs_c, linewidth=0.85)
    annotate_vbars(ax3, bc0, "{:.1f}s", fontsize=7.2, color=C_MUTED, dy=2)
    for b, o, n, ec in zip(bc1, tl_old, tl_new, edgs_c):
        ax3.annotate(f"{r1(n)}s\n{r2(o/n)}x", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.3, color=ec, fontweight="bold")
    ax3.set_ylim(0, 168)
    ax3.set_ylabel("Paired Wall Time per Benchmark Scope (seconds)")
    ax3.set_title("C. Tight-VRAM 1083^3 2-Stream Slab (11-16G) & Small-L2 Fine")
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in tl], fontsize=7.9)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="v5.0.3 (single-stream / unswizzled fine)"),
        tier_legend_patch("v5.0.4 (2-stream slab / small-L2 fine, colored by GPU tier)"),
    ], loc="upper left", fontsize=7.7)

    # Panel D: Real-NFS Group A Slow-Storage Acceleration
    ga = d10["group_a_real_nfs"]
    xd = np.arange(len(ga))
    wd = 0.36
    ga_old = [r["v503_s"] for r in ga]
    ga_new = [r["v504_s"] for r in ga]

    bd0 = ax4.bar(xd - wd/2, ga_old, wd, color=C_WARN, edgecolor=C_WARN_D, linewidth=0.7, label="v5.0.3 / Legacy NFS (mode=0)")
    bd1 = ax4.bar(xd + wd/2, ga_new, wd, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.4 Slow-Storage & NVMe Cache (mode=1)")
    annotate_vbars(ax4, bd0, "{:.1f}s", fontsize=7.3, color=C_WARN_D, dy=2)
    for b, n, r in zip(bd1, ga_new, ga):
        ax4.annotate(f"{r1(n)}s\n{r['note']}", xy=(b.get_x() + b.get_width()/2.0, n),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=C_NEON_D, fontweight="bold")
    ax4.set_ylim(0, 76)
    ax4.set_ylabel("Wall Time on Real Shared NFS (seconds)")
    ax4.set_title("D. Real-NFS Slow-Storage Pipeline & Persistent NVMe Cache")
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in ga], fontsize=8.0)
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("RELION-5 Neon v5.0.4 Release Gains Over v5.0.3 (All 11 Group A + Group B Items, Math-Preserving)",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig10_v504_release_gains.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 11: v5.0.5 Cryo-ET / STA Full Pipeline Across 5 Workstations & C1
# ==============================================================================
def make_fig11(data):
    d11 = data["fig11_v505_sta"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: Full EMPIAR-10164 STA Pipeline in Workflow Order [Log10 Scale]
    pl = d11["pipeline_order"]
    y = np.arange(len(pl))
    sp = [r["stock_s"] / r["neon_s"] for r in pl]
    ax1.barh(y, sp, 0.68, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="RELION-5 Neon v5.0.5")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 1500)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in pl], fontsize=8.0)
    ax1.invert_yaxis()
    for yi, (v, r) in enumerate(zip(sp, pl)):
        ax1.text(v * 1.12, yi, f"{r1(v)}x ({r['time_txt']})", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=C_NEON_D)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax1.set_title("A. Full EMPIAR-10164 STA Pipeline (2x RTX 4090; MotionCorr 2x BlkW) [Log10 Scale]")
    ax1.grid(axis="x", which="both", alpha=0.65)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: 5-Workstation Cross-Architecture 2-GPU MPI STA Speedups [Log10 Scale]
    cw = d11["cross_workstation_2gpu"]
    stages = cw["stages"]
    series = cw["series"]
    xb = np.arange(len(stages))
    n_s = len(series)
    wb = 0.80 / n_s
    for idx, s in enumerate(series):
        col, edg = TIER_COL[s["tier"]]
        offs = (idx - (n_s - 1) / 2.0) * wb
        vals = [v if v is not None else 0.0 for v in s["speedups"]]
        bars = ax2.bar(xb + offs, vals, wb * 0.92, color=col, edgecolor=edg, linewidth=0.7, label=s["label"])
        for b, v in zip(bars, s["speedups"]):
            if v is not None and v > 0:
                ax2.annotate(f"{r1(v)}x", xy=(b.get_x() + b.get_width() / 2.0, v),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                             fontsize=6.2, color=edg, fontweight="bold", rotation=90)
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 240)
    ax2.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(stages, fontsize=8.1)
    ax2.set_ylabel("2-GPU MPI Speedup vs Stock 5.1.1 [Log10 Scale]")
    ax2.set_title("B. 5-Workstation / 4-Gen STA Scaling (EMPIAR-10164) [Log10 Scale]")
    ax2.grid(axis="y", which="both", alpha=0.65)
    ax2.legend(loc="upper right", fontsize=7.3, ncol=2)

    # Panel C: STA relion_refine_mpi Stock vs v5.0.4 vs v5.0.5 (2x RTX 4090)
    rf = d11["refine_sta_v504_vs_v505_4090"]
    xc = np.arange(len(rf))
    wc = 0.27
    s_sp_04 = [r["stock_s"] / r["v504_s"] for r in rf]
    s_sp_05 = [r["stock_s"] / r["v505_s"] for r in rf]
    ax3.bar(xc - wc, [1.0] * len(rf), wc, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Stock RELION 5.1.1 (1.0x)")
    b04 = ax3.bar(xc, s_sp_04, wc, color=C_ADA4K, edgecolor=C_ADA4K_D, linewidth=0.75, label="Neon v5.0.4 (SPA-only baseline)")
    b05 = ax3.bar(xc + wc, s_sp_05, wc, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="Neon v5.0.5 (Wave 2 STA engine)")
    for b, v in zip(b04, s_sp_04):
        ax3.annotate(f"{r1(v)}x", xy=(b.get_x() + b.get_width() / 2.0, v),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.0, color=C_ADA4K_D, fontweight="bold")
    for b, v, r in zip(b05, s_sp_05, rf):
        gain = r["v504_s"] / r["v505_s"]
        ax3.annotate(f"{r1(v)}x\n({r2(gain)}x\nvs 5.0.4)", xy=(b.get_x() + b.get_width() / 2.0, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=6.9, color=C_NEON_D, fontweight="bold")
    ax3.set_ylim(0, 19.5)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in rf], fontsize=8.0)
    ax3.set_ylabel("Speedup vs Stock RELION 5.1.1 (linear scale)")
    ax3.set_title("C. STA relion_refine_mpi: Stock vs v5.0.4 vs v5.0.5 (2x RTX 4090)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.9)

    # Panel D: Asymmetric C1 Generalization on EMPIAR-10045 (Yeast 80S Ribosomes, 2x Blackwell)
    c1 = d11["empiar_10045_c1_blackwell"]
    xd = np.arange(len(c1))
    wd = 0.36
    c1_st = [r["stock_s"] for r in c1]
    c1_ne = [r["neon_s"] for r in c1]
    bd0 = ax4.bar(xd - wd / 2, c1_st, wd, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.75, label="Stock RELION 5.1.1")
    bd1 = ax4.bar(xd + wd / 2, c1_ne, wd, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.85, label="RELION-5 Neon v5.0.5 (2-GPU)")
    annotate_vbars(ax4, bd0, "{:.1f}s", fontsize=7.6, color=C_MUTED, dy=2)
    for b, s, n, r in zip(bd1, c1_st, c1_ne, c1):
        cc_short = r["cc"].replace("1.0000000", "1.0000")
        ax4.annotate(f"{r1(n)}s\n{r2(s/n)}x\n{cc_short}", xy=(b.get_x() + b.get_width() / 2.0, n),
                     xytext=(2, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=6.9, color=C_BLKW_D, fontweight="bold")
    ax4.set_ylim(0, 640)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in c1], fontsize=8.4)
    ax4.set_ylabel("Wall Time (seconds, lower is faster)")
    ax4.set_title("D. Asymmetric C1 Generalization: EMPIAR-10045 Yeast 80S (2x Blackwell)")
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("RELION-5 Neon v5.0.5 Full Cryo-ET / STA Pipeline Speedups (100% Public EMPIAR-10164 & EMPIAR-10045)",
                 fontsize=13.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig11_v505_sta_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 12: Wave 6B FP64 Plane-Slab, PR #2 Host RAM, Issue #3 BP_COMPACT & Parity
# ==============================================================================
def make_fig12(data):
    d12 = data["fig12_v505_memory_parity"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: Wave 6B O(b^2*N) Plane-Slab FP64 reconstruct_particle across all 5 workstations
    w6 = d12["wave6b_recon_particle"]
    xa = np.arange(len(w6))
    wa = 0.27
    st_a = [r["stock_s"] for r in w6]
    p6_a = [r["pre6b_2gpu_s"] for r in w6]
    w6_a = [r["w6b_2gpu_s"] for r in w6]
    cols_a = [TIER_COL[r["tier"]][0] for r in w6]
    edgs_a = [TIER_COL[r["tier"]][1] for r in w6]
    b0 = ax1.bar(xa - wa, st_a, wa, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7)
    b1 = ax1.bar(xa, p6_a, wa, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.75)
    b2 = ax1.bar(xa + wa, w6_a, wa, color=cols_a, edgecolor=edgs_a, linewidth=0.85)
    annotate_vbars(ax1, b0, "{:.0f}s", fontsize=6.9, color=C_MUTED, dy=2)
    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=6.9, color=C_ALT_D, dy=2)
    for b, s, w, ec in zip(b2, st_a, w6_a, edgs_a):
        ax1.annotate(f"{w:.0f}s\n{r1(s/w)}x", xy=(b.get_x() + b.get_width() / 2.0, w),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=ec, fontweight="bold")
    ax1.set_ylim(0, 2220)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([r["label"] for r in w6], fontsize=8.0)
    ax1.set_ylabel("Wall Time (seconds, lower is faster)")
    ax1.set_title("A. Wave 6B Exact FP64 Plane-Slab reconstruct_particle (b=512 C6)")
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(handles=[
        mpatches.Patch(facecolor=C_STOCK, edgecolor=C_STOCK_D, label="Stock 5.1.1 CPU"),
        mpatches.Patch(facecolor=C_ALT, edgecolor=C_ALT_D, label="v5.0.5 Wave 3 (2-GPU MPI)"),
        tier_legend_patch("v5.0.5 Wave 6B O(b^2*N) (2-GPU MPI, colored by GPU tier)"),
    ], loc="upper left", fontsize=7.7)

    # Panel B: PR #2 RELION_MULTIBODY_HOST_MEM Host RAM Reduction (EMPIAR-10028 3-Body 360^3)
    pr2 = d12["pr2_multibody_host_ram"]
    xb = np.arange(len(pr2))
    wb = 0.36
    m0_b = [r["mode0_gib"] for r in pr2]
    m1_b = [r["mode1_gib"] for r in pr2]
    bb0 = ax2.bar(xb - wb / 2, m0_b, wb, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.75, label="v5.0.4 (RELION_MULTIBODY_HOST_MEM=0)")
    bb1 = ax2.bar(xb + wb / 2, m1_b, wb, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.5 (RELION_MULTIBODY_HOST_MEM=1)")
    annotate_vbars(ax2, bb0, "{:.2f} GiB", fontsize=7.6, color=C_MUTED, dy=2)
    for b, v, r in zip(bb1, m1_b, pr2):
        ax2.annotate(f"{r2(v)} GiB\n({r['pct']})", xy=(b.get_x() + b.get_width() / 2.0, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.6, color=C_NEON_D, fontweight="bold")
    ax2.set_ylim(0, 33.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in pr2], fontsize=8.4)
    ax2.set_ylabel("Host RAM Usage (GiB, lower is better)")
    ax2.set_title("B. PR #2 Multi-Body Host RAM Savings (EMPIAR-10028 3-Body 360^3)")
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=7.8)

    # Panel C: Issue #3 RELION_BP_COMPACT Peak VRAM Savings (zero dead space, inside-bar labels clear of 20 GiB line)
    bp = d12["bp_compact_vram_and_wall"]
    xc_v = np.array([0, 1])
    wv = 0.34
    v0 = [bp["mb3_gpu0_m0_gib"], bp["mb3_gpu1_m0_gib"]]
    v1 = [bp["mb3_gpu0_m1_gib"], bp["mb3_gpu1_m1_gib"]]
    bc0 = ax3.bar(xc_v - wv / 2, v0, wv, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.75, label="Dense 3D Back-Projector (mode=0)")
    bc1 = ax3.bar(xc_v + wv / 2, v1, wv, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.85, label="Z-Plane Compact (RELION_BP_COMPACT=1)")
    annotate_vbars(ax3, bc0, "{:.2f} GiB", fontsize=8.0, color=C_MUTED, dy=3)
    for b, o, n in zip(bc1, v0, v1):
        ax3.annotate(f"{r2(n)} GiB\n(-{r2(o-n)} GiB)",
                     xy=(b.get_x() + b.get_width() / 2.0, n - 0.8),
                     xytext=(0, 0), textcoords="offset points",
                     ha="center", va="top",
                     fontsize=8.0, color="#FFFFFF", fontweight="bold")
    ax3.axhline(20.0, color=C_WARN, linestyle=":", linewidth=1.5, label="20 GiB GPU VRAM boundary")
    ax3.set_ylim(0, 27.5)
    ax3.set_xlim(-0.55, 1.55)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["3-Body 360^3 --pad 2\nGPU 0 Peak VRAM", "3-Body 360^3 --pad 2\nGPU 1 Peak VRAM"], fontsize=8.6)
    ax3.set_ylabel("Peak GPU VRAM (GiB, lower is better)")
    ax3.set_title("C. Issue #3 Z-Plane Compact Back-Projectors (RELION_BP_COMPACT=1)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.8)

    # Panel D: Untouched Stock 5.1.1 PostProcess Resolution Parity & Zero SPA Regression
    pp = d12["stock_pp_parity_stages"]
    xd = np.arange(len(pp))
    wd = 0.27
    ax4.bar(xd - wd, [r["stock_A"] for r in pp], wd, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.7, label="Untouched Stock 5.1.1 CPU")
    ax4.bar(xd, [r["compat1_A"] for r in pp], wd, color=C_ADA4K, edgecolor=C_ADA4K_D, linewidth=0.7, label="v5.0.5 COMPAT=1 (Stock bug compat)")
    bd2 = ax4.bar(xd + wd, [r["default_A"] for r in pp], wd, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.5 Default (all fixes + BP_COMPACT=1)")
    for b, r in zip(bd2, pp):
        ax4.annotate(f"{r['default_A']:.3f} A\n(exact)", xy=(b.get_x() + b.get_width() / 2.0, r["default_A"]),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.2, color=C_NEON_D, fontweight="bold")
    ax4.set_ylim(0, 5.4)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in pp], fontsize=7.9)
    ax4.set_ylabel("Untouched Stock 5.1.1 PostProcess Resolution (A)")
    ax4.set_title("D. Gold-Standard Resolution Parity & Zero SPA Regression")
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("RELION-5 Neon v5.0.5 Wave 6B Exact FP64, Memory Reductions (PR #2 & Issue #3) & Gold-Standard Parity",
                 fontsize=13.3, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig12_v505_memory_and_parity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 13: RELION-5 Neon v5.0.7 Multi-Workstation Gains, CPU SIMD & Parity
# ==============================================================================
def make_fig13(data):
    d13 = data["fig13_v507_perf_parity"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: STA Pipeline Gains over v5.0.5/v5.0.6 (EMPIAR-10164)
    sta = d13["sta_gains"]
    ya = np.arange(len(sta))
    spa = [r["prev_s"] / r["v507_s"] for r in sta]
    ax1.barh(ya, spa, 0.64, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
             label="v5.0.7 speedup vs previous Neon")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2,
                label="Previous Neon baseline (1.0x)")
    for yi, (sp, r) in enumerate(zip(spa, sta)):
        vs_st = r["stock_s"] / r["v507_s"]
        st_note = f" | {r1(vs_st)}x vs Stock" if vs_st > sp * 1.05 else ""
        ax1.text(sp + 0.10, yi,
                 f"{r2(sp)}x  ({r1(r['prev_s'])}s -> {r1(r['v507_s'])}s{st_note})",
                 va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_NEON_D)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["label"] for r in sta], fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 9.2)
    ax1.set_xlabel("Speedup vs Previous Neon Release (linear scale, higher is faster)")
    ax1.set_title("A. Cryo-ET / STA Gains in v5.0.7 (EMPIAR-10164, Waves 1-2 & 5)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: SPA Multi-Workstation Gains over v5.0.4/v5.0.6 (5 Workstations)
    spab = d13["spa_multiws_gains"]
    yb = np.arange(len(spab))
    spb = [r["prev_s"] / r["v507_s"] for r in spab]
    cols_b = [TIER_COL[r["tier"]][0] for r in spab]
    edgs_b = [TIER_COL[r["tier"]][1] for r in spab]
    ax2.barh(yb, spb, 0.66, color=cols_b, edgecolor=edgs_b, linewidth=0.85)
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2)
    for yi, (sp, r, ec) in enumerate(zip(spb, spab, edgs_b)):
        ax2.text(sp + 0.08, yi,
                 f"{r2(sp)}x  ({r1(r['prev_s'])}s -> {r1(r['v507_s'])}s)",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=ec)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r["label"].replace("\n", " ") for r in spab], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 6.35)
    ax2.set_xlabel("Speedup vs Previous Neon Release (linear scale, higher is faster)")
    ax2.set_title("B. SPA Multi-Workstation Gains: 1083^3 Z-Slab, Multi-Body & Utilities")
    ax2.grid(axis="x", alpha=0.7)
    tier_handles = [
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="2x RTX 4090 (24G)"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="2x PRO 4000 BlkW (24G)"),
        mpatches.Patch(facecolor=C_ADA4K, edgecolor=C_ADA4K_D, label="2x RTX 4000 Ada (20G)"),
        mpatches.Patch(facecolor=C_3080, edgecolor=C_3080_D, label="RTX 3080 Ti (12G)"),
        mpatches.Patch(facecolor=C_Q5000, edgecolor=C_Q5000_D, label="Quadro RTX 5000 (16G)"),
        mpatches.Patch(facecolor=C_2080, edgecolor=C_2080_D, label="RTX 2080 Ti (11G)"),
    ]
    ax2.legend(handles=tier_handles, loc="lower right", fontsize=7.2, ncol=2)

    # Panel C: CPU-Only 3D Classification --skip_align (3-Tier AVX-512 / AVX2 Dispatch)
    csa = d13["cpu_skip_align"]
    xc = np.arange(len(csa))
    wc = 0.27
    sp_st = [1.0] * len(csa)
    sp_a2 = [r["stock_s"] / r["avx2_s"] for r in csa]
    sp_512 = [r["stock_s"] / r["avx512_s"] if r["avx512_s"] is not None else 0.0 for r in csa]

    ax3.bar(xc - wc, sp_st, wc, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.75,
            label="Stock RELION 5.1.1 CPU (1.00x)")
    ba2 = ax3.bar(xc, sp_a2, wc, color=C_BLKW, edgecolor=C_BLKW_D, linewidth=0.85,
                  label="Neon v5.0.7 CPU (AVX2+FMA)")
    b512 = ax3.bar(xc + wc, sp_512, wc, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
                   label="Neon v5.0.7 CPU (AVX-512)")

    for b, sp, r in zip(ba2, sp_a2, csa):
        ax3.annotate(f"{r2(sp)}x\n{r1(r['avx2_s'])}s",
                     xy=(b.get_x() + b.get_width() / 2.0, sp),
                     xytext=(-4, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=6.8, color=C_BLKW_D, fontweight="bold")
    for b, sp, r in zip(b512, sp_512, csa):
        if r["avx512_s"] is not None:
            ax3.annotate(f"{r2(sp)}x\n{r1(r['avx512_s'])}s",
                         xy=(b.get_x() + b.get_width() / 2.0, sp),
                         xytext=(4, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=6.8, color=C_NEON_D, fontweight="bold")
        else:
            ax3.text(b.get_x() + b.get_width() / 2.0, 0.12, "N/A\n(AVX2\nonly)",
                     ha="center", va="bottom", fontsize=6.6, color=C_MUTED, fontweight="bold")

    ax3.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.0)
    ax3.set_ylim(0, 2.75)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in csa], fontsize=8.0)
    ax3.set_ylabel("Speedup vs Stock RELION 5.1.1 CPU (linear scale)")
    ax3.set_title("C. CPU-Only 3D Classification --skip_align (SPA + STA, AVX-512 / AVX2)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=7.8)

    # Panel D: Untouched Stock RELION 5.1.1 PostProcess Parity & Zero-Regression Audit
    sp_par = d13["stock_parity"]
    xd = np.arange(len(sp_par))
    wd = 0.34
    ax4.bar(xd - wd / 2, [r["stock_A"] for r in sp_par], wd,
            color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.75,
            label="Untouched Stock RELION 5.1.1")
    bd = ax4.bar(xd + wd / 2, [r["v507_A"] for r in sp_par], wd,
                 color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
                 label="RELION-5 Neon v5.0.7 (all 5 waves ON)")
    for b, r in zip(bd, sp_par):
        ax4.annotate(f"{r['v507_A']:.3f} A\nCC={r['cc']}",
                     xy=(b.get_x() + b.get_width() / 2.0, r["v507_A"]),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.2, color=C_NEON_D, fontweight="bold")
    ax4.set_ylim(0, 5.2)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in sp_par], fontsize=7.9)
    ax4.set_ylabel("Untouched Stock 5.1.1 PostProcess Resolution (A)")
    ax4.set_title("D. Stock RELION 5.1.1 Resolution Parity & Quality Audit (Zero Regressions)")
    ax4.grid(axis="y", alpha=0.7)
    ax4.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("RELION-5 Neon v5.0.7 Release Gains Across 5 Workstations, CPU-Only SIMD & Stock 5.1.1 Parity",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig13_v507_perf_and_parity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 14: RELION-5 Neon v5.0.8 Out-of-Process Warp Integration & Masked CTF
# ==============================================================================
def make_fig14(data):
    d14 = data["fig14_v508_warp"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: Preprocessing Speed & Peak RSS (EMPIAR-10204 24 Raw K2 Movies)
    ps = d14["preprocess_speed"]
    ya = np.arange(len(ps))
    cols_a = [TIER_COL[r["tier"]][0] for r in ps]
    edgs_a = [TIER_COL[r["tier"]][1] for r in ps]
    ax1.barh(ya, [r["wall_s"] for r in ps], 0.56, color=cols_a, edgecolor=edgs_a, linewidth=0.85)
    for yi, (r, ec) in enumerate(zip(ps, edgs_a)):
        ax1.text(r["wall_s"] + 1.0, yi, f"{r2(r['wall_s'])} s ({r['note']})",
                 va="center", ha="left", fontsize=8.1, fontweight="bold", color=ec)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["label"] for r in ps], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 86)
    ax1.set_xlabel("Wall-Clock Time (seconds, lower is faster)")
    ax1.set_title("A. EMPIAR-10204 Preprocessing Speed & Memory (24 Raw K2 Movies)")
    ax1.grid(axis="x", alpha=0.7)

    # Panel B: Contaminant-Masked CTF Accuracy [Log10 Scale]
    mc = d14["masked_ctf"]
    xb = np.arange(len(mc))
    wb = 0.34
    u_vals = [r["unmasked_rmse_A"] for r in mc]
    m_vals = [r["masked_rmse_A"] for r in mc]
    bu = ax2.bar(xb - wb / 2, u_vals, wb, color=C_WARN, edgecolor=C_WARN_D, linewidth=0.85,
                 label="Unmasked (38.3% gold/Bragg)")
    bm = ax2.bar(xb + wb / 2, m_vals, wb, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85,
                 label="Warp Soft-Masked (40 A cosine)")
    for b, r in zip(bu, mc):
        ax2.annotate(f"{r1(r['unmasked_rmse_A'])} A\n({r2(r['unmasked_fit_A'])} A fit)",
                     xy=(b.get_x() + b.get_width() / 2.0, r["unmasked_rmse_A"]),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.8, color=C_WARN_D, fontweight="bold")
    for b, r in zip(bm, mc):
        ax2.annotate(f"{r1(r['masked_rmse_A'])} A\n({r['reduction_x']}x better, {r2(r['masked_fit_A'])} A fit)",
                     xy=(b.get_x() + b.get_width() / 2.0, r["masked_rmse_A"]),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.6, color=C_NEON_D, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylim(5, 18000)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in mc], fontsize=8.3)
    ax2.set_ylabel("Defocus RMSE vs Clean Ground Truth (A) [Log10 Scale]")
    ax2.set_title("B. Contaminant-Masked CTF Accuracy (Gold/Bragg Benchmark) [Log10 Scale]")
    ax2.grid(axis="y", which="both", alpha=0.65)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel C: Extraction & Direct Warp -> Polishing Gold-Standard FSC (4,452 Canonical Coords)
    fc = d14["fsc_curves"]
    curve_specs = [
        ("E1_relion_mic", "E1: RELION Mic Extract", C_STOCK, "--", 1.8),
        ("E2_warp_mic", "E2: Warp Mic Extract", C_3080, ":", 2.1),
        ("E3_warp_movie", "E3: Warp Movie Extract", C_BLKW, "-", 2.2),
        ("E1_polished", "E1 -> Native Polish", C_Q5000, "--", 1.9),
        ("E3_polished", "E3 -> Direct Warp Polish", C_NEON, "-", 2.3),
    ]
    for key, name, col, ls, lw in curve_specs:
        c = fc[key]
        lbl = f"{name} ({c['res']:.3f} A, B={c['bfac']:.1f})"
        ax3.plot(c["freqs"], c["fsc"], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax3.axhline(0.143, color=C_TEXT, linestyle="-.", linewidth=1.0, alpha=0.75)
    ax3.text(0.395, 0.165, "FSC = 0.143", ha="right", va="bottom", fontsize=8.0, color=C_MUTED, fontweight="bold")
    ax3.set_xlim(0.0, 0.40)
    ax3.set_ylim(-0.04, 1.05)
    ax3.set_xlabel("Spatial Frequency (1 / Angstrom)")
    ax3.set_ylabel("Corrected Gold-Standard FSC (Stock 5.1.1)")
    ax3.set_title("C. Extraction & Direct Warp -> Polishing FSC (4,452 Identical Coords)")
    ax3.grid(True, alpha=0.7)
    ax3.legend(loc="lower left", fontsize=7.6)

    # Panel D: Picking + Mask Filter & End-to-End 3D Resolution (EMPIAR-10204)
    er = d14["end_to_end_res"]
    xd = np.arange(len(er))
    wd = 0.56
    cols_d = [TIER_COL[r["tier"]][0] for r in er]
    edgs_d = [TIER_COL[r["tier"]][1] for r in er]
    bd = ax4.bar(xd, [r["res_A"] for r in er], wd, color=cols_d, edgecolor=edgs_d, linewidth=0.9)
    for b, r, ec in zip(bd, er, edgs_d):
        ax4.annotate(f"{r['res_A']:.3f} A\n(B={r['bfac']:.1f})",
                     xy=(b.get_x() + b.get_width() / 2.0, r["res_A"]),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontsize=8.0, color=ec, fontweight="bold")
    ax4.set_ylim(0, 4.45)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in er], fontsize=8.3)
    ax4.set_ylabel("Untouched Stock 5.1.1 PostProcess Resolution (A)")
    ax4.set_title("D. Picking + Mask Filter & End-to-End 3D Resolution (EMPIAR-10204)")
    ax4.grid(axis="y", alpha=0.7)

    fig.suptitle("RELION-5 Neon v5.0.8: Out-of-Process Warp Integration, Masked CTF & Direct Polishing (EMPIAR-10204)",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig14_v508_warp_integration.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 15: RELION-5 Neon v5.0.9 Complete Helical Pipeline (GPU + CPU) & Parity
# ==============================================================================
def make_fig15(data):
    d15 = data["fig15_v509_helical"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: End-to-End Public Helical Pipeline Speedups (Workstation A)
    wls = d15["pipeline_ws_a"]
    ya = np.arange(len(wls))
    spa = [r["stock_s"] / r["neon_s"] for r in wls]
    cols_a = [C_BLKW if "(CPU)" in r["label"] or ", CPU)" in r["label"] else C_NEON for r in wls]
    edgs_a = [C_BLKW_D if "(CPU)" in r["label"] or ", CPU)" in r["label"] else C_NEON_D for r in wls]
    ax1.barh(ya, spa, 0.66, color=cols_a, edgecolor=edgs_a, linewidth=0.85)
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2)
    for yi, (sp, r, ec) in enumerate(zip(spa, wls, edgs_a)):
        ax1.text(sp + 0.25, yi, f"{r2(sp)}x  ({r['time_txt']})",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=ec)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["label"] for r in wls], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 25.0)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("A. Public Helical Pipeline Speedups (TMV, Tau AD, VipA/VipB on WS A)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(handles=[
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="Neon v5.0.9 GPU"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="Neon v5.0.9 CPU-Only"),
        plt.Line2D([0], [0], color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock 5.1.1 (1.0x)"),
    ], loc="lower right", fontsize=7.8)

    # Panel B: Cross-Architecture Helical Speedups Across 4 GPU Tiers
    ca = d15["cross_arch_tmv"]
    xb = np.arange(len(ca))
    tiers_b = [
        ("4090", "2x RTX 4090 (Ada 24G)"),
        ("blackwell", "2x PRO 4000 BlkW (24G)"),
        ("ada4k", "2x RTX 4000 Ada (20G, sv_SE)"),
        ("3080ti", "3080 Ti + 2080 Ti (12G+11G)"),
    ]
    wb = 0.19
    offs = np.linspace(-1.5 * wb, 1.5 * wb, 4)
    for idx, (tk, tlab) in enumerate(tiers_b):
        vals = [r[tk] if r[tk] is not None else 0.0 for r in ca]
        col, edg = TIER_COL[tk]
        bars = ax2.bar(xb + offs[idx], vals, wb * 0.92, color=col, edgecolor=edg, linewidth=0.8, label=tlab)
        for b, r in zip(bars, ca):
            v = r[tk]
            if v is not None:
                ax2.annotate(f"{r2(v)}x", xy=(b.get_x() + b.get_width() / 2.0, v),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=6.7, color=edg, fontweight="bold")
    ax2.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax2.set_ylim(0, 12.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in ca], fontsize=8.2)
    ax2.set_ylabel("Speedup vs Stock RELION 5.1.1 (linear scale)")
    ax2.set_title("B. Cross-Architecture EMPIAR-10020 TMV Helical Speedups")
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=7.7)

    # Panel C: Dynamic Peak GPU VRAM Reduction on Helical Workloads
    vr = d15["vram_gib"]
    xc = np.arange(len(vr))
    wc = 0.34
    bst = ax3.bar(xc - wc / 2, [r["stock_gib"] for r in vr], wc, color=C_STOCK, edgecolor=C_STOCK_D,
                  linewidth=0.8, label="Stock RELION 5.1.1")
    bne = ax3.bar(xc + wc / 2, [r["neon_gib"] for r in vr], wc, color=C_NEON, edgecolor=C_NEON_D,
                  linewidth=0.85, label="RELION-5 Neon v5.0.9")
    annotate_vbars(ax3, bst, "{:.1f}G", fontsize=7.8, color=C_MUTED, dy=3)
    for b, r in zip(bne, vr):
        red = r["stock_gib"] / r["neon_gib"]
        ax3.annotate(f"{r2(r['neon_gib'])}G\n({r1(red)}x less)",
                     xy=(b.get_x() + b.get_width() / 2.0, r["neon_gib"]),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.6, color=C_NEON_D, fontweight="bold")
    ax3.set_ylim(0, 26.8)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in vr], fontsize=8.5)
    ax3.set_ylabel("Peak GPU VRAM (GiB, lower is better)")
    ax3.set_title("C. Helical Peak VRAM Reduction (Fits 11-12 GiB GPUs with 0 OOMs)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=8.0)

    # Panel D: Seeded Fixed-Half-Set TMV Dual-Stock Parity (2x Blackwell)
    sp = d15["seeded_tmv_parity"]
    xd = np.arange(len(sp))
    wd = 0.44
    cols_d = [C_STOCK, C_BLKW, C_NEON]
    edgs_d = [C_STOCK_D, C_BLKW_D, C_NEON_D]
    bars_d = ax4.bar(xd, [r["res_A"] for r in sp], wd, color=cols_d, edgecolor=edgs_d, linewidth=0.9)
    for b, r, ec in zip(bars_d, sp, edgs_d):
        spd = sp[0]["wall_s"] / r["wall_s"]
        lbl = (f"{r2(r['res_A'])} A  (B={r['bfac']:.0f})\n"
               f"{r1(r['wall_s'])}s ({r2(spd)}x) | CC={r['cc']}")
        ax4.annotate(lbl, xy=(b.get_x() + b.get_width() / 2.0, r["res_A"]),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.4, color=ec, fontweight="bold")
    ax4.set_ylim(0, 5.9)
    ax4.set_xticks(xd)
    ax4.set_xticklabels([r["label"] for r in sp], fontsize=8.5)
    ax4.set_ylabel("Untouched Stock 5.1.1 PostProcess Resolution (A)")
    ax4.set_title("D. Seeded Fixed-Half-Set TMV Refine3D Parity (2x PRO 4000 Blackwell)")
    ax4.grid(axis="y", alpha=0.7)

    fig.suptitle("RELION-5 Neon v5.0.9: Complete Helical Reconstruction Pipeline (GPU + CPU) & Stock 5.1.1 Parity",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig15_v509_helical_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 16: Across-the-Board CPU-Only (-DCUDA=OFF), 3-Tier SIMD & 24C Scaling
# ==============================================================================
def make_fig16(data):
    d16 = data["fig16_v509_cpu_only"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: 24C Zen 4 CPU-Only Speedups (-DCUDA=OFF)
    wls = d16["ws_a_24c"]
    ya = np.arange(len(wls))
    spa = [r["stock_s"] / r["neon_s"] for r in wls]
    cols_a = [C_BLKW if "STA " in r["label"] else C_NEON for r in wls]
    edgs_a = [C_BLKW_D if "STA " in r["label"] else C_NEON_D for r in wls]
    ax1.barh(ya, spa, 0.66, color=cols_a, edgecolor=edgs_a, linewidth=0.85)
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2)
    for yi, (sp, r, ec) in enumerate(zip(spa, wls, edgs_a)):
        ax1.text(sp + 0.18, yi, f"{r2(sp)}x  ({r['time_txt']})",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=ec)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["label"] for r in wls], fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 16.5)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 CPU (linear scale, -DCUDA=OFF)")
    ax1.set_title("A. Across-the-Board CPU-Only Speedups (24C Zen 4, Local NVMe)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(handles=[
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="SPA CPU-Only (-DCUDA=OFF)"),
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="Cryo-ET / STA CPU-Only"),
        plt.Line2D([0], [0], color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock 5.1.1 CPU (1.0x)"),
    ], loc="lower right", fontsize=7.8)

    # Panel B: Cross-CPU Architecture Speedups (4 CPU Generations)
    ccpu = d16["cross_cpu"]
    xb = np.arange(len(ccpu))
    cpus = [
        ("zen4_24c", "24C Zen 4 (AVX-512)", C_NEON, C_NEON_D),
        ("zen4_12c", "12C Zen 4 (AVX-512, sv_SE)", C_BLKW, C_BLKW_D),
        ("skx_14c", "14C Intel Skylake-X", C_3080, C_3080_D),
        ("kbl_4c", "4C Intel i7-7700K (AVX2-only)", C_Q5000, C_Q5000_D),
    ]
    wb = 0.19
    offs = np.linspace(-1.5 * wb, 1.5 * wb, 4)
    for idx, (ck, clab, col, edg) in enumerate(cpus):
        vals = [r[ck] if r[ck] is not None else 0.0 for r in ccpu]
        bars = ax2.bar(xb + offs[idx], vals, wb * 0.92, color=col, edgecolor=edg, linewidth=0.8, label=clab)
        dx_lbl = -2 if idx == 0 else (2 if idx == 2 else 0)
        for b, r in zip(bars, ccpu):
            v = r[ck]
            if v is not None:
                ax2.annotate(f"{r1(v)}x", xy=(b.get_x() + b.get_width() / 2.0, v),
                             xytext=(dx_lbl, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=6.5, color=edg, fontweight="bold")
    ax2.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax2.set_ylim(0, 14.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r["label"] for r in ccpu], fontsize=8.0)
    ax2.set_ylabel("Speedup vs Stock RELION 5.1.1 CPU (linear scale)")
    ax2.set_title("B. CPU-Only Speedups Across 4 x86-64 CPU Generations (0 SIGILL)")
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=7.6)

    # Panel C: 3-Tier Runtime SIMD Staircase (Stock vs Scalar vs AVX2 vs AVX-512, all 4 tiers complete)
    st = d16["simd_staircase"]
    xc = np.arange(len(st))
    wc = 0.19
    oc = np.linspace(-1.5 * wc, 1.5 * wc, 4)
    tiers_c = [
        ("stock_s", "Stock 5.1.1 (1.0x)", C_STOCK, C_STOCK_D),
        ("scalar_s", "v5.0.9 Scalar", C_ADA4K, C_ADA4K_D),
        ("avx2_s", "v5.0.9 AVX2+FMA", C_BLKW, C_BLKW_D),
        ("avx512_s", "v5.0.9 AVX-512", C_NEON, C_NEON_D),
    ]
    for idx, (sk, slab, col, edg) in enumerate(tiers_c):
        vals = [r["stock_s"] / r[sk] if r[sk] is not None else 0.0 for r in st]
        bars = ax3.bar(xc + oc[idx], vals, wc * 0.92, color=col, edgecolor=edg, linewidth=0.8, label=slab)
        for b, r in zip(bars, st):
            if r[sk] is not None and sk != "stock_s":
                sp = r["stock_s"] / r[sk]
                ax3.annotate(f"{r2(sp)}x\n{r1(r[sk])}s", xy=(b.get_x() + b.get_width() / 2.0, sp),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=6.6, color=edg, fontweight="bold")
            elif r[sk] is None and sk == "avx512_s":
                ax3.text(b.get_x() + b.get_width() / 2.0, 0.15, "N/A\n(AVX2\nonly)",
                         ha="center", va="bottom", fontsize=6.4, color=C_MUTED, fontweight="bold")
    ax3.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.0)
    ax3.set_ylim(0, 4.35)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in st], fontsize=8.0)
    ax3.set_ylabel("Speedup vs Stock 5.1.1 CPU (linear scale)")
    ax3.set_title("C. 3-Tier Runtime SIMD Staircase (RELION_CPU_SIMD=scalar|avx2|avx512)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper left", fontsize=7.6, ncol=2)

    # Panel D: 24-Core Zen 4 Thread Scaling
    ts = d16["thread_scaling_24c"]
    thr = np.array(ts["threads"], dtype=float)
    sp_c2d = ts["class2d_s"][0] / np.array(ts["class2d_s"], dtype=float)
    sp_skip = ts["skip_align_s"][0] / np.array(ts["skip_align_s"], dtype=float)
    sp_rec = ts["reconstruct_s"][0] / np.array(ts["reconstruct_s"], dtype=float)

    ax4.plot(thr, sp_c2d, "o-", color=C_NEON, linewidth=2.2, markersize=6.5, label="Class2D EM (2k 80S): 116.7s -> 6.68s (17.5x)")
    ax4.plot(thr, sp_skip, "s-", color=C_BLKW, linewidth=2.2, markersize=6.0, label="Class3D --skip_align (10k 80S): 51.9s -> 12.1s (4.3x)")
    ax4.plot(thr, sp_rec, "^-", color=C_3080, linewidth=2.0, markersize=6.0, label="relion_reconstruct (10k 80S): 31.1s -> 13.3s (8T opt)")
    ax4.plot([1, 24], [1, 24], ":", color=C_STOCK, linewidth=1.2, label="Ideal linear scaling")
    for x0, y0 in [(8, sp_c2d[3]), (12, sp_c2d[4]), (16, sp_c2d[5]), (24, sp_c2d[6])]:
        ax4.annotate(f"{r1(y0)}x", xy=(x0, y0), xytext=(-4, 7), textcoords="offset points",
                     ha="center", fontsize=7.6, color=C_NEON_D, fontweight="bold")
    ax4.annotate(f"{r1(sp_skip[-1])}x", xy=(24, sp_skip[-1]), xytext=(-4, 7), textcoords="offset points",
                 ha="center", fontsize=7.5, color=C_BLKW_D, fontweight="bold")
    ax4.annotate(f"{r1(sp_rec[3])}x (8T)", xy=(8, sp_rec[3]), xytext=(0, -14), textcoords="offset points",
                 ha="center", fontsize=7.3, color=C_3080_D, fontweight="bold")
    ax4.set_xlim(0.5, 25.5)
    ax4.set_ylim(0, 22.0)
    ax4.set_xticks(ts["threads"])
    ax4.set_xlabel("OpenMP Threads (--j) on 24-Core Zen 4 CPU (-DCUDA=OFF)")
    ax4.set_ylabel("Self-Speedup vs 1 Thread (linear scale)")
    ax4.set_title("D. 24-Core Thread Scaling on Zen 4 (-DCUDA=OFF)")
    ax4.grid(True, alpha=0.7)
    ax4.legend(loc="upper left", fontsize=7.7)

    fig.suptitle("RELION-5 Neon v5.0.9: Across-the-Board CPU-Only Engine (-DCUDA=OFF), 3-Tier SIMD & Core Scaling",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig16_v509_cpu_only_simd_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 17: Wave 5 GPU Coverage Unlocks & Full v5.0.9 Verification Scorecard
# ==============================================================================
def make_fig17(data):
    d17 = data["fig17_v509_wave5_gpu"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.6, 11.2))

    # Panel A: AutoPick --LoG --gpu Across All 4 NVIDIA Archs
    ap = d17["autopick_log_5ws"]
    xa = np.arange(len(ap))
    wa = 0.34
    sp1 = [r["stock_s"] / r["gpu1_s"] for r in ap]
    sp2 = [r["stock_s"] / r["gpu2_s"] for r in ap]
    cols_a = [TIER_COL[r["tier"]][0] for r in ap]
    edgs_a = [TIER_COL[r["tier"]][1] for r in ap]
    b1 = ax1.bar(xa - wa / 2, sp1, wa, color=cols_a, edgecolor=edgs_a, linewidth=0.85, alpha=0.68)
    b2 = ax1.bar(xa + wa / 2, sp2, wa, color=cols_a, edgecolor=edgs_a, linewidth=1.05)
    for b, sp, r, ec in zip(b1, sp1, ap, edgs_a):
        ax1.annotate(f"{r2(sp)}x\n{r1(r['gpu1_s'])}s", xy=(b.get_x() + b.get_width() / 2.0, sp),
                     xytext=(-2, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.0, color=ec, fontweight="bold")
    for b, sp, r, ec in zip(b2, sp2, ap, edgs_a):
        ax1.annotate(f"{r2(sp)}x\n{r1(r['gpu2_s'])}s", xy=(b.get_x() + b.get_width() / 2.0, sp),
                     xytext=(2, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.1, color=ec, fontweight="bold")
    ax1.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    ax1.set_ylim(0, 30.0)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([r["label"] for r in ap], fontsize=8.0)
    ax1.set_ylabel("Speedup vs Stock 5.1.1 CPU (linear scale)")
    ax1.set_title("A. New GPU AutoPick --LoG Across All 4 NVIDIA Archs (4 Workstations)")
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(handles=[
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, alpha=0.68, label="1-GPU (--LoG --gpu, colored by GPU tier)"),
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="2-GPU MPI (--LoG --gpu 0:1, colored by GPU tier)"),
    ], loc="upper right", fontsize=7.6)

    # Panel B: Wave 5 GPU Coverage Unlocks on Workstation A (vs Stock 5.1.1 & measured v5.0.8)
    w5 = d17["wave5_ws_a"]
    yb = np.arange(len(w5))
    sp_st = [r["stock_s"] / r["v509_s"] for r in w5]
    ax2.barh(yb, sp_st, 0.62, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="v5.0.9 vs Stock RELION 5.1.1")
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2)
    for yi, (sp, r) in enumerate(zip(sp_st, w5)):
        note8 = ""
        if r.get("v508_s") is not None:
            vs8 = r["v508_s"] / r["v509_s"]
            if vs8 > 1.05:
                note8 = f" | {r2(vs8)}x vs v5.0.8"
        ax2.text(sp + 0.30, yi, f"{r2(sp)}x  ({r1(r['stock_s'])}s -> {r1(r['v509_s'])}s{note8})",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=C_NEON_D)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r["label"] for r in w5], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 36.5)
    ax2.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax2.set_title("B. Wave 5 GPU Coverage Unlocks on Workstation A (2x RTX 4090)")
    ax2.grid(axis="x", alpha=0.7)
    ax2.legend(loc="lower right", fontsize=8.0)

    # Panel C: Matched 1-GPU Speedup vs v5.0.8 CPU Fallback on --skip_align --strict_highres_exp
    ss = d17["skip_strict_multiws"]
    xc = np.arange(len(ss))
    wc = 0.56
    sp_c = [r["v508_s"] / r["v509_s"] for r in ss]
    cols_c = [TIER_COL[r["tier"]][0] for r in ss]
    edgs_c = [TIER_COL[r["tier"]][1] for r in ss]
    bc = ax3.bar(xc, sp_c, wc, color=cols_c, edgecolor=edgs_c, linewidth=0.9)
    for b, sp, r, ec in zip(bc, sp_c, ss, edgs_c):
        if sp < 1.0:
            ax3.annotate(f"{r2(sp)}x\n{r1(r['v508_s'])}->{r1(r['v509_s'])}s",
                         xy=(b.get_x() + b.get_width() / 2.0, sp - 0.08),
                         xytext=(0, 0), textcoords="offset points", ha="center", va="top",
                         fontsize=7.0, color="#FFFFFF", fontweight="bold")
        else:
            ax3.annotate(f"{r2(sp)}x\n{r1(r['v508_s'])}->{r1(r['v509_s'])}s",
                         xy=(b.get_x() + b.get_width() / 2.0, sp),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                         fontsize=7.1, color=ec, fontweight="bold")
    ax3.axhline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="v5.0.8 CPU --skip_align fallback (1.00x)")
    ax3.set_ylim(0, 5.1)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in ss], fontsize=7.8)
    ax3.set_ylabel("Matched 1-GPU Speedup vs v5.0.8 CPU Fallback (linear)")
    ax3.set_title("C. GPU --skip_align --strict_highres_exp Across All 6 GPUs (vs v5.0.8)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(handles=[
        plt.Line2D([0], [0], color=C_STOCK, linestyle="--", linewidth=1.2, label="v5.0.8 CPU fallback (1.00x)"),
        tier_legend_patch("v5.0.9 1-GPU --strict_highres_exp (colored by GPU tier)"),
    ], loc="upper left", fontsize=7.7)

    # Panel D: v5.0.9 Multi-Node Verification & Correctness Gate Scorecard (clean structured table)
    ax4.axis("off")
    ax4.set_title("D. RELION-5 Neon v5.0.9 Verification & Quality Gate Scorecard", loc="left", pad=10)
    rows_d = [
        ("Live '=2' Numerical Self-Checks (Waves 1-5)", "16 / 16 PASS", "Helical, CPU SIMD, LoG GPU, H7 Odd-Z, VDAM Sym, E2, CtfRefine"),
        ("Stock RELION 5.1.1 default job.star Interop", "42 / 42 PASS", "22 SPA + 20 Tomo-mode, 0 stderr warnings (GPU & CPU builds)"),
        ("CUDA compute-sanitizer (4 NVIDIA Archs)", "0 Errors / 0 Hazards", "memcheck, racecheck, synccheck on sm_75, sm_86, sm_89, sm_120"),
        ("Host ASan + UBSan & 6-Config Build Matrix", "6 / 6 Builds PASS", "CUDA ON/OFF, DP/SP CPU, DP ACC, 0 Neon ASan+UBSan errors"),
        ("x86-64 Binary SIMD Portability Audit", "0 Leaked %zmm/%ymm", "Zen-4 -DCUDA=OFF binary verified live on AVX2-only i7-7700K"),
        ("Comma-Decimal Locale (LC_ALL=sv_SE.UTF-8)", "0 Corrupt STARs", "Live helical, CPU-only, LoG GPU, CtfRefine & Continue parity"),
        ("Seeded TMV Helical Stock PostProcess Parity", "4.65 A / 4.57 A", "COMPAT=1 exact 4.65 A (CC=0.999583); COMPAT=0 4.57 A (CC=0.999530)"),
        ("High-Symmetry & Edge-Case Coverage", "All T/O/I1-I4 PASS", "CtfRefine bfac, STA CPU (CC=1.0), odd/non-sq LoG, empty classes"),
    ]
    y_top = 0.93
    dy = 0.112
    for i, (gate, status, detail) in enumerate(rows_d):
        yc = y_top - i * dy
        bg = C_BG_ALT if i % 2 == 0 else "#FFFFFF"
        rect = mpatches.Rectangle((0.0, yc - 0.048), 1.0, 0.098,
                                  facecolor=bg, edgecolor=C_BORDER, linewidth=0.6, transform=ax4.transAxes)
        ax4.add_patch(rect)
        ax4.text(0.02, yc + 0.016, gate, transform=ax4.transAxes, fontsize=8.4,
                 fontweight="bold", color=C_TEXT, va="center")
        ax4.text(0.02, yc - 0.020, detail, transform=ax4.transAxes, fontsize=7.3,
                 color=C_MUTED, va="center")
        ax4.text(0.98, yc + 0.002, status, transform=ax4.transAxes, fontsize=8.5,
                 fontweight="bold", color=C_NEON_D, ha="right", va="center")

    fig.suptitle("RELION-5 Neon v5.0.9: Wave 5 GPU Coverage Unlocks Across 5 Workstations & Verification Gate",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig17_v509_wave5_gpu_coverage.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 18: v5.1.0 Audit-Hardening, Direct v5.0.13->v5.1.0 Gains & Gate Summary
# ==============================================================================
def make_fig18(data):
    d18 = data["fig18_v510_engines"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18.8, 11.4))

    # Panel A: v5.1.0 High-ROI Engines vs Untouched Stock RELION 5.1.1
    vs_st = d18["vs_stock_511"]
    ya = np.arange(len(vs_st))
    spa = [r.get("speedup_exact", r["stock_s"] / r["v510_s"]) for r in vs_st]
    ax1.barh(ya, spa, 0.64, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="RELION-5 Neon v5.1.0")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")
    for yi, (sp, r) in enumerate(zip(spa, vs_st)):
        ax1.text(sp + 0.35, yi, f"{r2(sp)}x  ({r['time_txt']})", va="center", ha="left",
                 fontsize=7.7, fontweight="bold", color=C_NEON_D)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r["label"] for r in vs_st], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 31.5)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("A. v5.1.0 Performance Engines vs Untouched Stock RELION 5.1.1")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: Direct Binary-to-Binary v5.1.0 vs v5.0.13 Head-to-Head
    vs_13 = d18["vs_v5013_direct"]
    yb = np.arange(len(vs_13))
    spb = [r["v5013_s"] / r["v510_s"] for r in vs_13]
    cols_b = [C_BLKW if sp >= 1.05 else C_STOCK_L for sp in spb]
    edgs_b = [C_BLKW_D if sp >= 1.05 else C_STOCK_D for sp in spb]
    ax2.barh(yb, spb, 0.64, color=cols_b, edgecolor=edgs_b, linewidth=0.85)
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2)
    for yi, (sp, r, ec) in enumerate(zip(spb, vs_13, edgs_b)):
        ax2.text(sp + 0.16, yi, f"{r2(sp)}x  ({r['time_txt']})", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=ec)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r["label"] for r in vs_13], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 13.8)
    ax2.set_xlabel("Direct Binary Speedup vs Neon v5.0.13 (linear scale)")
    ax2.set_title("B. Direct Head-to-Head: v5.1.0 vs v5.0.13 (New Wins & Parity Gates)")
    ax2.grid(axis="x", alpha=0.7)
    ax2.legend(handles=[
        mpatches.Patch(facecolor=C_BLKW, edgecolor=C_BLKW_D, label="New v5.1.0 engine gain (>= 1.05x vs v5.0.13)"),
        mpatches.Patch(facecolor=C_STOCK_L, edgecolor=C_STOCK_D, label="Non-regression parity gate (~1.00x)"),
        plt.Line2D([0], [0], color=C_STOCK, linestyle="--", linewidth=1.2, label="v5.0.13 baseline (1.00x)"),
    ], loc="lower right", fontsize=7.6)

    # Panel C: Host RAM & GPU VRAM Reductions in v5.1.0
    mem = d18["memory_reductions"]
    xc = np.arange(len(mem))
    wc = 0.32
    half_off = 0.21
    bef = [r["before_gib"] for r in mem]
    aft = [r["after_gib"] for r in mem]
    b_bef = ax3.bar(xc - half_off, bef, wc, color=C_STOCK, edgecolor=C_STOCK_D, linewidth=0.75, label="v5.0.13 / STOCK_PARITY=1 baseline")
    b_aft = ax3.bar(xc + half_off, aft, wc, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.95, label="RELION-5 Neon v5.1.0")
    annotate_vbars(ax3, b_bef, "{:.2f}G", fontsize=7.4, color=C_MUTED, dy=3)
    for b, r in zip(b_aft, mem):
        h = b.get_height()
        red = r["before_gib"] / r["after_gib"]
        ax3.annotate(f"{r2(h)}G\n({r1(red)}x less)", xy=(b.get_x() + b.get_width() / 2.0, h),
                     xytext=(4, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.0, color=C_NEON_D, fontweight="bold")
    ax3.set_ylim(0, 18.2)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([r["label"] for r in mem], fontsize=8.1)
    ax3.set_ylabel("Peak Memory Footprint (GiB, linear, lower is better)")
    ax3.set_title("C. Peak Host RAM & GPU VRAM Reductions in v5.1.0 (Verified Parity)")
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=8.0)

    # Panel D: v5.1.0 Whole-Dataset & Audit Verification Scorecard (clean structured rows)
    ax4.axis("off")
    ax4.set_title("D. RELION-5 Neon v5.1.0 Whole-Dataset & Quality Gate Scorecard", loc="left", pad=10)
    rows_d = [
        ("Dual-Model Audit & Live Hardening Fixes", "120+ Fixes", "49 Neon + 71 Stock (6/6 S0, STOCK-S1-05 40S: 6.18 -> 5.88 A)"),
        ("Whole-Dataset EMPIAR-10028 (105,247 pts)", "3.26 A / 3.22 A", "Std 13.3m (10.1x), Blush 21.4m (15.4x), 2-Body 3.24 / 3.57 A"),
        ("Whole-Dataset EMPIAR-10204 (sv_SE.UTF-8)", "2.92169 A Exact", "Full E2E chain; 641 STARs, 10.7M tokens, 0 comma-decimals"),
        ("Whole-Dataset EMPIAR-10164 & 10045 STA", "3.32 A / 29.76 A", "HIV-1 Gag job078 3.32 A & bin1 3.93 A; Yeast 80S 2.18x C1"),
        ("Whole-Dataset EMPIAR-10020 TMV Helical", "3,177 / 3,177 Segs", "3D VDAM 1.21x (CC=1.0), COMPAT=0 6.10 A vs COMPAT=1 8.87 A"),
        ("Stock 5.1.1 job.star & Test Suite Coverage", "45/45 & 16/16 PASS", "22 SPA + 23 Tomo tabs (0 warn); 137 Catch2 + 68 Python tests"),
        ("Build, Sanitizer & Multi-Host Portability", "11/11 & 0 Errors", "0 ASan/UBSan/compute-sanitizer errors, 0 leaked %zmm, 0 OOMs"),
        ("POSIX /dev/shm IPC & Neon CLI Matrix", "0 Leaks / 100% PASS", "PPS, Dynamic Automask, Focused, Float16, Blush, SideSplitter, Warp"),
    ]
    y_top = 0.93
    dy = 0.112
    for i, (gate, status, detail) in enumerate(rows_d):
        yc = y_top - i * dy
        bg = C_BG_ALT if i % 2 == 0 else "#FFFFFF"
        rect = mpatches.Rectangle((0.0, yc - 0.048), 1.0, 0.098,
                                  facecolor=bg, edgecolor=C_BORDER, linewidth=0.6, transform=ax4.transAxes)
        ax4.add_patch(rect)
        ax4.text(0.02, yc + 0.016, gate, transform=ax4.transAxes, fontsize=8.3,
                 fontweight="bold", color=C_TEXT, va="center")
        ax4.text(0.02, yc - 0.020, detail, transform=ax4.transAxes, fontsize=7.25,
                 color=C_MUTED, va="center")
        ax4.text(0.98, yc + 0.002, status, transform=ax4.transAxes, fontsize=8.4,
                 fontweight="bold", color=C_NEON_D, ha="right", va="center")

    fig.suptitle("RELION-5 Neon v5.1.0: Performance Engines, Direct v5.0.13->v5.1.0 Gains & Whole-Dataset Validation",
                 fontsize=13.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig18_v510_engines_and_parity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    data = load_data()
    outs = [
        make_fig1(data),
        make_fig2(data),
        make_fig3(data),
        make_fig4(data),
        make_fig5(data),
        make_fig6(data),
        make_fig7(data),
        make_fig8(data),
    ]
    if "fig9_v503_gains" in data:
        outs.append(make_fig9(data))
    if "fig10_v504_gains" in data:
        outs.append(make_fig10(data))
    if "fig11_v505_sta" in data:
        outs.append(make_fig11(data))
    if "fig12_v505_memory_parity" in data:
        outs.append(make_fig12(data))
    if "fig13_v507_perf_parity" in data:
        outs.append(make_fig13(data))
    if "fig14_v508_warp" in data:
        outs.append(make_fig14(data))
    if "fig15_v509_helical" in data:
        outs.append(make_fig15(data))
    if "fig16_v509_cpu_only" in data:
        outs.append(make_fig16(data))
    if "fig17_v509_wave5_gpu" in data:
        outs.append(make_fig17(data))
    if "fig18_v510_engines" in data:
        outs.append(make_fig18(data))
    for p in outs:
        print(f"Generated {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
