#!/usr/bin/env python3
"""
Generate all unified, publication-grade benchmark figures for RELION-5 Neon v5.0.0.
Reads canonical measurements from benchmark_data.json in the same directory.

Design rules:
- Single immutable colorblind-safe palette (Okabe-Ito derived) across every figure.
- Strictly linear axes for wall-time, speedup (<20x), and VRAM panels.
- Explicit [Log10 Scale] badge for full-pipeline multi-order-of-magnitude plots only.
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

# Immutable Global Colorblind-Safe Palette (Okabe-Ito derived)
C_STOCK = "#6E7781"   # Slate Gray: Stock RELION 5.1.1 baseline
C_NEON  = "#009E73"   # Neon Teal:  RELION-5 Neon flagship (RTX 4090 sm_89 / primary)
C_NEON_D = "#00664B"  # Dark Teal:  Accent / edge / text for Neon Teal
C_3080  = "#0072B2"   # Cobalt Blue: RELION-5 Neon RTX 3080 Ti (12 GiB, sm_86)
C_3080_D = "#004C7A"  # Dark Blue:   Accent / text for Cobalt Blue
C_2080  = "#7B5EA7"   # Violet:      RELION-5 Neon RTX 2080 Ti (11 GiB, sm_75)
C_2080_D = "#4F3873"  # Dark Violet: Accent / text for Violet
C_ALT   = "#E69F00"   # Amber:       Secondary execution mode (e.g. GPU vs CPU / early baseline)
C_ALT_D = "#996600"   # Dark Amber:  Accent / text for Amber
C_WARN  = "#D55E00"   # Vermilion:   VRAM ceiling / OOM threshold / oversubscribed warning
C_TEXT  = "#1F2328"
C_MUTED = "#57606A"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D0D7DE",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E6EAEF",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D0D7DE",
    "legend.fontsize": 8.8,
})


def load_data():
    with open(DATA_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def annotate_vbars(ax, bars, fmt="{:.0f}s", fontsize=8.0, color=C_TEXT, dx=0, dy=3, extra=None):
    for i, b in enumerate(bars):
        h = b.get_height()
        if h <= 0:
            continue
        txt = fmt.format(h)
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


# ==============================================================================
# FIGURE 1: All Major SPA Pipeline Jobs (Workflow Order) & Dynamic VRAM
# ==============================================================================
def make_fig1(data):
    fig = plt.figure(figsize=(16.8, 7.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[0.72, 1.28], hspace=0.40, wspace=0.28)
    ax1 = fig.add_subplot(gs[:, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    # Left: All 16 core SPA pipeline jobs in natural workflow order (linear 0..21x)
    wls = data["fig1_headline"]["workloads"]
    labels = [w["label"] for w in wls]
    speedups = [w["stock_s"] / w["neon_s"] for w in wls]
    times = [w["time_txt"] for w in wls]
    y = np.arange(len(labels))

    ax1.barh(y, speedups, 0.66, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85, label="RELION-5 Neon v5.0.0")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")

    for yi, (sp, tstr) in enumerate(zip(speedups, times)):
        ax1.text(sp + 0.22, yi, f"{sp:.1f}x  ({tstr})", va="center", ha="left",
                 fontsize=8.1, fontweight="bold", color=C_NEON_D)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 21.8)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("End-to-End SPA Jobs in Workflow Order (2x RTX 4090 + 24C CPU)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.4)

    # Top-Right: High-Speedup CPU -> GPU Utilities (linear 0..92x)
    utils = data["fig1_headline"]["gpu_utilities"]
    ulabs = [u["label"] for u in utils]
    usp = [u["stock_s"] / u["neon_s"] for u in utils]
    utxt = [u["time_txt"] for u in utils]
    yu = np.arange(len(ulabs))

    ax_u.barh(yu, usp, 0.60, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.85)
    ax_u.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)
    for yi, (sp, tstr) in enumerate(zip(usp, utxt)):
        ax_u.text(sp + 1.0, yi, f"{sp:.1f}x  ({tstr})", va="center", ha="left",
                  fontsize=8.2, fontweight="bold", color=C_NEON_D)

    ax_u.set_yticks(yu)
    ax_u.set_yticklabels(ulabs, fontsize=8.4)
    ax_u.invert_yaxis()
    ax_u.set_xlim(0, 98)
    ax_u.set_xlabel("Speedup vs Stock CPU Utility (linear scale)")
    ax_u.set_title("Opt-In GPU SPA Utilities (80S 360^3, 105k Particles)")
    ax_u.grid(axis="x", alpha=0.7)

    # Bottom-Right: Peak GPU VRAM Reduction (Linear GiB)
    vram = data["fig1_headline"]["vram"]
    vlabels = [v["label"] for v in vram]
    v_stock = [v["stock_gib"] for v in vram]
    v_neon = [v["neon_gib"] for v in vram]
    arch_colors = [C_NEON if v["arch"] == "sm_89" else (C_3080 if v["arch"] == "sm_86" else C_2080) for v in vram]
    arch_edges = [C_NEON_D if v["arch"] == "sm_89" else (C_3080_D if v["arch"] == "sm_86" else C_2080_D) for v in vram]

    xv = np.arange(len(vlabels))
    w = 0.36
    b_st = ax2.bar(xv - w/2, v_stock, w, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock RELION 5.1.1")
    b_ne = ax2.bar(xv + w/2, v_neon, w, color=arch_colors, edgecolor=arch_edges, linewidth=0.9)

    annotate_vbars(ax2, b_st, "{:.1f}G", fontsize=7.2, color=C_MUTED, dy=2)
    for b, ec in zip(b_ne, arch_edges):
        h = b.get_height()
        ax2.annotate(f"{h:.1f}G", xy=(b.get_x() + b.get_width()/2.0, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.4, color=ec, fontweight="bold")

    ax2.hlines(24.0, -0.45, 3.45, colors=C_WARN, linestyles=":", linewidth=1.3)
    ax2.hlines(12.0, 3.55, 5.45, colors=C_WARN, linestyles=":", linewidth=1.3)
    ax2.hlines(11.0, 5.55, 7.45, colors=C_WARN, linestyles=":", linewidth=1.3)
    ax2.text(1.5, 25.0, "24 GiB limit", ha="center", va="bottom", fontsize=7.8, color=C_WARN, fontweight="bold")
    ax2.text(4.5, 12.6, "12 GiB", ha="center", va="bottom", fontsize=7.8, color=C_WARN, fontweight="bold")
    ax2.text(6.5, 11.6, "11 GiB", ha="center", va="bottom", fontsize=7.8, color=C_WARN, fontweight="bold")

    ax2.set_ylim(0, 29.5)
    ax2.set_ylabel("Peak GPU VRAM (GiB, linear)")
    ax2.set_title("Dynamic Peak VRAM (Zero --free_gpu_memory, 0 OOMs)")
    ax2.set_xticks(xv)
    ax2.set_xticklabels(vlabels, fontsize=7.6, rotation=22, ha="right")
    ax2.grid(axis="y", alpha=0.7)

    handles = [
        mpatches.Patch(facecolor=C_STOCK, edgecolor="#424A53", label="Stock 5.1.1"),
        mpatches.Patch(facecolor=C_NEON, edgecolor=C_NEON_D, label="Neon RTX 4090 (sm_89)"),
        mpatches.Patch(facecolor=C_3080, edgecolor=C_3080_D, label="Neon RTX 3080 Ti (sm_86)"),
        mpatches.Patch(facecolor=C_2080, edgecolor=C_2080_D, label="Neon RTX 2080 Ti (sm_75)"),
    ]
    ax2.legend(handles=handles, loc="upper right", fontsize=7.7)

    fig.suptitle("RELION-5 Neon v5.0.0 vs Stock RELION 5.1.1: Benchmarks Across All Major SPA Pipeline Jobs",
                 fontsize=13.6, fontweight="bold", y=0.975)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.90, bottom=0.10)
    out = HERE / "fig1_headline_speedups.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 2: Cross-Architecture Single-GPU Showdown (12 GiB sm_86 & 11 GiB sm_75)
# ==============================================================================
def make_fig2(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Per-job linear speedups on 3080 Ti vs 2080 Ti
    jobs = data["fig2_cross_arch"]["per_job"]
    labels = [j["label"] for j in jobs]
    s3080 = [j["sp_3080"] for j in jobs]
    s2080 = [j["sp_2080"] for j in jobs]
    y = np.arange(len(labels))
    h = 0.36

    ax1.barh(y - h/2, s3080, h, color=C_3080, edgecolor=C_3080_D, linewidth=0.8, label="RTX 3080 Ti (12 GiB, sm_86)")
    ax1.barh(y + h/2, s2080, h, color=C_2080, edgecolor=C_2080_D, linewidth=0.8, label="RTX 2080 Ti (11 GiB, sm_75)")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")

    for yi, (v3, v2) in enumerate(zip(s3080, s2080)):
        ax1.text(v3 + 0.14, yi - h/2, f"{v3:.2f}x", va="center", ha="left", fontsize=8.1, fontweight="bold", color=C_3080_D)
        ax1.text(v2 + 0.14, yi + h/2, f"{v2:.2f}x", va="center", ha="left", fontsize=8.1, fontweight="bold", color=C_2080_D)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 11.2)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("Per-Workload Single-GPU Speedup (0 OOMs)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right")

    # Right: 8-Job 3D Suite Grand Total (Linear Minutes)
    st = data["fig2_cross_arch"]["suite_totals_min"]
    x = np.arange(len(st["labels"]))
    w = 0.34
    b1 = ax2.bar(x - w/2, st["stock_min"], w, color=C_STOCK, edgecolor="#424A53", linewidth=0.8, label="Stock RELION 5.1.1")
    b2 = ax2.bar(x + w/2, st["neon_min"], w, color=[C_3080, C_2080], edgecolor=[C_3080_D, C_2080_D], linewidth=0.9)

    annotate_vbars(ax2, b1, "{:.0f} min", fontsize=8.8, color=C_MUTED)
    for b, sp, col in zip(b2, st["speedup"], [C_3080_D, C_2080_D]):
        hval = b.get_height()
        ax2.annotate(f"{hval:.0f} min\n({sp:.2f}x)", xy=(b.get_x() + b.get_width()/2.0, hval),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.8, color=col, fontweight="bold")

    ax2.set_ylim(0, 330)
    ax2.set_ylabel("8-Job 3D Suite Total Wall Time (minutes, linear scale)")
    ax2.set_title("Single-Binary Auto-Dispatch: 8-Job 3D Suite")
    ax2.set_xticks(x)
    ax2.set_xticklabels(st["labels"], fontsize=9.4)
    ax2.grid(axis="y", alpha=0.7)

    handles = [
        mpatches.Patch(facecolor=C_STOCK, edgecolor="#424A53", label="Stock 5.1.1"),
        mpatches.Patch(facecolor=C_3080, edgecolor=C_3080_D, label="Neon v5.0.0 (RTX 3080 Ti, sm_86)"),
        mpatches.Patch(facecolor=C_2080, edgecolor=C_2080_D, label="Neon v5.0.0 (RTX 2080 Ti, sm_75)"),
    ]
    ax2.legend(handles=handles, loc="upper left", fontsize=8.4)
    ax2.text(0.98, 0.96,
             "Single compiled binary (-DCUDA_ARCH=\"75;86\")\n"
             "Auto-detects L2 cache (5.5-6 MiB) & free VRAM\n"
             "Class2D EM sm_86 vs sm_75 CC = 1.000000",
             transform=ax2.transAxes, ha="right", va="top", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F6F8FA", edgecolor="#D0D7DE"))

    fig.suptitle("Cross-Architecture Validation: Tight-VRAM Ampere (12 GiB) & Turing (11 GiB) Single-GPU Matrix",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig2_cross_architecture_gpus.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 3: Class2D, InitialModel & Polishing Deep Dive (All Linear Scales)
# ==============================================================================
def make_fig3(data):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0, 1.02]})

    # Panel A: Bayesian Polishing CPU vs GPU vs Stock across workstation tiers
    pm = data["fig3_deep_dive"]["polishing_modes"]
    plabs = [m["label"] for m in pm]
    pst = [m["stock_s"] for m in pm]
    pcpu = [m["neon_cpu_s"] for m in pm]
    pgpu = [m["neon_gpu_s"] for m in pm]
    x1 = np.arange(len(plabs))
    w1 = 0.27

    b_st = ax1.bar(x1 - w1, pst, w1, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock 5.1.1 CPU")
    b_cp = ax1.bar(x1, pcpu, w1, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon v5.0.0 CPU")
    b_gp = ax1.bar(x1 + w1, pgpu, w1, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.8, label="Neon v5.0.0 GPU (--gpu)")

    annotate_vbars(ax1, b_st, "{:.0f}s", fontsize=7.0, color=C_MUTED)
    annotate_vbars(ax1, b_cp, "{:.1f}s", fontsize=6.6, color=C_NEON_D, dx=-2, dy=4,
                   extra=[f"{s/c:.1f}x" if c > 0 else "" for s, c in zip(pst, pcpu)])
    annotate_vbars(ax1, b_gp, "{:.1f}s", fontsize=6.6, color=C_ALT_D, dx=4, dy=4,
                   extra=[f"{s/g:.1f}x" if g > 0 else "" for s, g in zip(pst, pgpu)])

    ax1.set_ylim(0, 510)
    ax1.set_ylabel("Wall Time (seconds, linear scale)")
    ax1.set_title("A. Bayesian Polishing Apply (Beta-Gal uint16)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(plabs, fontsize=7.8)
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: Class2D VDAM parameter sensitivity (80S 20k, 2x RTX 4090)
    cs = data["fig3_deep_dive"]["class2d_sweeps"]
    clabs = [c["label"] for c in cs]
    cst = [c["stock_s"] for c in cs]
    cne = [c["neon_s"] for c in cs]
    x2 = np.arange(len(clabs))
    w2 = 0.36

    c1 = ax2.bar(x2 - w2/2, cst, w2, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock 5.1.1")
    c2 = ax2.bar(x2 + w2/2, cne, w2, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon v5.0.0")
    annotate_vbars(ax2, c1, "{:.0f}s", fontsize=7.3, color=C_MUTED)
    annotate_vbars(ax2, c2, "{:.0f}s", fontsize=7.5, color=C_NEON_D,
                   extra=[f"{s/n:.1f}x" for s, n in zip(cst, cne)])

    ax2.set_ylim(0, 550)
    ax2.set_ylabel("Wall Time (seconds, linear scale)")
    ax2.set_title("B. Class2D VDAM Sensitivity (80S 20k, 2x 4090)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clabs, fontsize=8.2)
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.2)

    # Panel C: Polishing hyperparameter sweep (Beta-Gal uint16 DEFLATE)
    ps = data["fig3_deep_dive"]["polish_sweeps"]
    slabs = [p["label"] for p in ps]
    sst = [p["stock_s"] for p in ps]
    sgpu = [p["neon_gpu_s"] for p in ps]
    scpu = [p["neon_cpu_s"] for p in ps]
    x3 = np.arange(len(slabs))
    w3 = 0.27

    p1 = ax3.bar(x3 - w3, sst, w3, color=C_STOCK, edgecolor="#424A53", linewidth=0.7, label="Stock CPU (--j 24)")
    p2 = ax3.bar(x3, sgpu, w3, color=C_ALT, edgecolor=C_ALT_D, linewidth=0.8, label="Neon GPU (--gpu 0 -j 8)")
    p3 = ax3.bar(x3 + w3, scpu, w3, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="Neon CPU (--j 24)")

    annotate_vbars(ax3, p3, "{:.1f}s", fontsize=7.0, color=C_NEON_D, dx=3, dy=3,
                   extra=[f"{s/c:.1f}x" for s, c in zip(sst, scpu)])

    ax3.set_ylim(0, 285)
    ax3.set_ylabel("Wall Time (seconds, linear scale)")
    ax3.set_title("C. Polishing Parameter Invariance (CC >= 0.99999)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(slabs, fontsize=8.0)
    ax3.grid(axis="y", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("RELION-5 Neon v5.0.0 Deep Dive: Bayesian Polishing Engines & Parameter Sensitivity Sweeps",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = HERE / "fig3_class2d_initmodel_polishing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 4: Large-Box Scaling (vs Stock on 11-12 GiB & Peak VRAM up to 512^3)
# ==============================================================================
def make_fig4(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.8), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # Left: Large-box speedup vs Stock RELION 5.1.1 on tight-VRAM 11-12 GiB GPUs (linear)
    vs = data["fig4_large_box"]["vs_stock_tight_vram"]
    vlabels = [r["label"] for r in vs]
    s3080 = [r["sp_3080"] for r in vs]
    s2080 = [r["sp_2080"] for r in vs]
    y = np.arange(len(vlabels))
    h = 0.35

    ax1.barh(y - h/2, s3080, h, color=C_3080, edgecolor=C_3080_D, linewidth=0.8, label="RTX 3080 Ti (12 GiB, sm_86)")
    ax1.barh(y + h/2, s2080, h, color=C_2080, edgecolor=C_2080_D, linewidth=0.8, label="RTX 2080 Ti (11 GiB, sm_75)")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.2, label="Stock RELION 5.1.1 (1.0x)")

    for yi, (v3, v2) in enumerate(zip(s3080, s2080)):
        ax1.text(v3 + 0.10, yi - h/2, f"{v3:.2f}x", va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_3080_D)
        ax1.text(v2 + 0.10, yi + h/2, f"{v2:.2f}x", va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_2080_D)

    ax1.set_yticks(y)
    ax1.set_yticklabels(vlabels, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 6.2)
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 (linear scale, higher is faster)")
    ax1.set_title("Large-Box Speedup vs Stock 5.1.1 (11-12 GiB GPUs, 0 OOMs)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right: Peak GPU VRAM & Wall Time across 352^3 / 448^3 / 512^3 on 2x RTX 4090 (linear GiB)
    jobs = data["fig4_large_box"]["jobs"]
    labels = [j["label"] for j in jobs]
    v5 = [j["v5_s"] for j in jobs]
    vram = [j["vram_gib"] for j in jobs]
    x = np.arange(len(labels))

    bv = ax2.bar(x, vram, 0.62, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8, label="RELION-5 Neon v5.0.0 Peak VRAM")
    ax2.axhline(24.0, color=C_WARN, linestyle="--", linewidth=1.4, label="RTX 4090 Physical Limit (24 GiB)")

    for b, sec in zip(bv, v5):
        hval = b.get_height()
        if hval >= 21.5:
            ax2.annotate(f"{hval:.1f}G\n({sec:.0f}s)", xy=(b.get_x() + b.get_width()/2.0, hval - 0.6),
                         xytext=(0, 0), textcoords="offset points",
                         ha="center", va="top", fontsize=7.0, color="#FFFFFF", fontweight="bold")
        else:
            ax2.annotate(f"{hval:.1f}G\n({sec:.0f}s)", xy=(b.get_x() + b.get_width()/2.0, hval),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=7.0, color=C_NEON_D, fontweight="bold")

    ax2.axvline(4.5, color="#8B949E", linestyle=":", linewidth=1.2)
    ax2.axvline(7.5, color="#8B949E", linestyle=":", linewidth=1.2)
    ax2.text(2.0, 18.8, "352^3 Tier", ha="center", fontsize=8.6, fontweight="bold", color=C_TEXT,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F6F8FA", edgecolor="#D0D7DE"))
    ax2.text(6.0, 26.2, "448^3 Tier", ha="center", fontsize=8.6, fontweight="bold", color=C_TEXT,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F6F8FA", edgecolor="#D0D7DE"))
    ax2.text(9.0, 26.2, "512^3 Tier", ha="center", fontsize=8.6, fontweight="bold", color=C_NEON_D,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#E6F7F2", edgecolor=C_NEON))

    ax2.set_ylim(0, 29.0)
    ax2.set_ylabel("Peak GPU VRAM (GiB, linear scale)")
    ax2.set_title("2x RTX 4090 VRAM & Wall Time: 0 OOMs up to 512^3 + Blush")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=20, ha="right")
    ax2.grid(axis="y", alpha=0.7)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Large-Box 3D Scaling (Anonymized Test Dataset, 352^3 / 448^3 / 512^3, --pad 2, Zero --free_gpu_memory)",
                 fontsize=13.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig4_large_box_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 5: Full End-to-End SPA Pipeline Speedups (Explicit Log10 Scale)
# ==============================================================================
def make_fig5(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.6), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Left: EMPIAR-10061 Beta-Galactosidase (identical dataset on 2x 4090 vs 1x 3080 Ti)
    bg = data["fig5_pipeline"]["betagal"]
    bg_stages = [r["stage"] for r in bg]
    bg_4090 = [r["sp_4090"] for r in bg]
    bg_3080 = [r["sp_3080"] for r in bg]
    y1 = np.arange(len(bg_stages))
    h1 = 0.37

    ax1.barh(y1 - h1/2, bg_4090, h1, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.7,
             label="Workstation A: 2x RTX 4090 (sm_89) / 24C CPU")
    ax1.barh(y1 + h1/2, bg_3080, h1, color=C_3080, edgecolor=C_3080_D, linewidth=0.7,
             label="Workstation B: 1x RTX 3080 Ti (sm_86) / 14C CPU")
    ax1.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)

    for yi, (v4, v3) in enumerate(zip(bg_4090, bg_3080)):
        ax1.text(v4 * 1.06, yi - h1/2, f"{v4:.1f}x", va="center", ha="left", fontsize=7.9, fontweight="bold", color=C_NEON_D)
        ax1.text(v3 * 1.06, yi + h1/2, f"{v3:.1f}x", va="center", ha="left", fontsize=7.9, fontweight="bold", color=C_3080_D)

    ax1.set_xscale("log")
    ax1.set_xlim(1, 180)
    ax1.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xticklabels(["1x", "2x", "5x", "10x", "20x", "50x", "100x"])
    ax1.set_yticks(y1)
    ax1.set_yticklabels(bg_stages, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax1.set_title("EMPIAR-10061 Beta-Galactosidase (256^3) [Log10 Scale]")
    ax1.grid(axis="x", which="both", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.4)

    # Right: EMPIAR-10028 80S Ribosome (360^3, 105,247 particles, 2x RTX 4090)
    r80 = data["fig5_pipeline"]["ribosome_80s"]
    r_stages = [r["stage"] for r in r80]
    r_sp = [r["sp"] for r in r80]
    r_txt = [r["time_txt"] for r in r80]
    y2 = np.arange(len(r_stages))

    ax2.barh(y2, r_sp, 0.62, color=C_NEON, edgecolor=C_NEON_D, linewidth=0.8,
             label="Workstation A: 2x RTX 4090 (sm_89)")
    ax2.axvline(1.0, color=C_STOCK, linestyle="--", linewidth=1.1)

    for yi, (val, tstr) in enumerate(zip(r_sp, r_txt)):
        ax2.text(val * 1.07, yi, f"{val:.1f}x  ({tstr})", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=C_NEON_D)

    ax2.set_xscale("log")
    ax2.set_xlim(1, 360)
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_xticklabels(["1x", "2x", "5x", "10x", "20x", "50x", "100x", "200x"])
    ax2.set_yticks(y2)
    ax2.set_yticklabels(r_stages, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Speedup vs Stock RELION 5.1.1 [Log10 Scale]")
    ax2.set_title("EMPIAR-10028 80S Ribosome (360^3, 105k) [Log10 Scale]")
    ax2.grid(axis="x", which="both", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.4)

    fig.suptitle("End-to-End Single-Particle Pipeline Speedups: RELION-5 Neon v5.0.0 vs Stock RELION 5.1.1 [Log10 Scale]",
                 fontsize=13.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = HERE / "fig5_full_spa_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ==============================================================================
# FIGURE 6: GPU Saturation Tuning & Gold-Standard Cryo-EM Compliance Audit
# ==============================================================================
def make_fig6(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.9), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Left: Saturation sweep (linear seconds)
    sw = data["fig6_tuning_gold"]["sweep"]
    labels = sw["labels"]
    g3 = sw["global3_s"]
    l22 = sw["local22_s"]
    tiers = sw["tier"]

    color_map_g = {"normal": C_3080, "optimal": C_NEON, "subopt": C_ALT, "warn": C_WARN, "stock": C_STOCK}
    color_map_l = {"normal": "#56B4E9", "optimal": "#66C2A5", "subopt": "#F0C05A", "warn": "#E58B5A", "stock": "#A0AAB4"}

    x = np.arange(len(labels))
    w = 0.38
    b1 = ax1.bar(x - w/2, g3, w, color=[color_map_g[t] for t in tiers], edgecolor="#24292F", linewidth=0.7)
    b2 = ax1.bar(x + w/2, l22, w, color=[color_map_l[t] for t in tiers], edgecolor="#24292F", linewidth=0.7)

    annotate_vbars(ax1, b1, "{:.0f}s", fontsize=7.8, color=C_TEXT)
    annotate_vbars(ax1, b2, "{:.1f}s", fontsize=7.3, color=C_MUTED)

    ax1.set_ylim(0, 148)
    ax1.set_ylabel("Wall Time (seconds, linear scale, lower is faster)")
    ax1.set_title("2x RTX 4090 Saturation Sweep (Dark = Global It 1-3, Light = Local It 22)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.grid(axis="y", alpha=0.7)
    ax1.text(0.02, 0.97,
             "* Optimal sweet spot: --j 8 --pool 64..128 (streaming, 98-99% p95 util, 59 GiB RAM)\n"
             "--j 12/16 or --pool 256 slows 21-34%; --preread_images slows 44% (150 GiB RAM)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8E6", edgecolor=C_ALT))

    h_sw = [
        mpatches.Patch(facecolor=C_NEON, edgecolor="#24292F", label="Optimal streaming (--j 8 p64..128)"),
        mpatches.Patch(facecolor=C_3080, edgecolor="#24292F", label="Under-saturated (--j 4..6 / p30)"),
        mpatches.Patch(facecolor=C_ALT, edgecolor="#24292F", label="Oversized pool (--j 8 p256)"),
        mpatches.Patch(facecolor=C_WARN, edgecolor="#24292F", label="Oversubscribed (--j >= 12)"),
        mpatches.Patch(facecolor=C_STOCK, edgecolor="#24292F", label="--preread_images (150 GiB RAM)"),
    ]
    ax1.legend(handles=h_sw, loc="upper right", fontsize=7.8)

    # Right: Gold-Standard Cryo-EM Compliance Audit (linear 0..1.0)
    gs = data["fig6_tuning_gold"]["gold_standard"]
    mlabs = [g["metric"] for g in gs]
    mvals = [g["val"] for g in gs]
    role_col = {"pass": C_NEON, "info": C_3080, "alt": C_ALT}
    mcols = [role_col[g["role"]] for g in gs]
    y2 = np.arange(len(mlabs))

    ax2.barh(y2, mvals, 0.60, color=mcols, edgecolor="#24292F", linewidth=0.7)
    for yi, v in enumerate(mvals):
        lbl = f"{v:.6f}" if v > 0.99 else f"{v:.4f}"
        ax2.text(min(v + 0.025, 1.03), yi, lbl, va="center", ha="left", fontsize=8.3, fontweight="bold", color=C_TEXT)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(mlabs, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.28)
    ax2.set_xlabel("Correlation / FSC Value (linear scale)")
    ax2.set_title("Gold-Standard Cryo-EM Compliance Audit (100% PASS)")
    ax2.grid(axis="x", alpha=0.7)
    ax2.text(0.98, 0.03,
             "_rlnRandomSubset mismatches: 0 / 105,247\n"
             "Official Stock 5.1.1 PostProcess: 3.25946 A\n"
             "Half-2 Corruption Canary (H1 diff): 0.0000\n"
             "Catch2 Unit Suite: 109 / 109 assertions PASS",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#E6F7F2", edgecolor=C_NEON))

    fig.suptitle("RELION-5 Neon v5.0.0: Hardware Saturation Tuning & Gold-Standard Verification",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = HERE / "fig6_tuning_and_gold_standard.png"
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
    ]
    for p in outs:
        print(f"Generated {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
