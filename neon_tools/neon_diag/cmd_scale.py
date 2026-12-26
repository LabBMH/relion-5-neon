# -*- coding: utf-8 -*-
"""``relion_neon_diag scale`` — Per-particle scale diagnostics, GMM curation & comparison.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ._device import ComputeContext, init_headless_pyplot, write_json_report
from .gmm import GMM1DResult, fit_gmm_1d
from .io_star import (
    align_cs_passthrough,
    is_cs_file,
    read_cs,
    read_star_table,
    write_cs_subset,
    write_star_subset,
)


def _load_scale_columns(
    path: str,
    column: Optional[str] = None,
    passthrough: Optional[str] = None,
) -> Dict[str, Any]:
    """Load per-particle scale, optics group, half-set, micrograph, and key columns."""
    if is_cs_file(path):
        cs = read_cs(path)
        names = set(cs.dtype.names or ())
        col = column
        if col is None:
            for cand in ("alignments3D/alpha", "ctf/scale", "alignments2D/alpha"):
                if cand in names:
                    col = cand
                    break
            if col is None:
                raise KeyError(
                    f"No default scale field found in '{path}'. Pass --column explicitly "
                    f"(available: {sorted(names)})."
                )
        elif col not in names:
            raise KeyError(f"Column '{col}' not found in '{path}'.")

        vals = np.asarray(cs[col], dtype=np.float64)
        n = vals.shape[0]
        og = (
            np.asarray(cs["ctf/exp_group_id"], dtype=np.int64)
            if "ctf/exp_group_id" in names
            else np.ones(n, dtype=np.int64)
        )
        half = (
            np.asarray(cs["alignments3D/split"], dtype=np.int64) + 1
            if "alignments3D/split" in names
            else None
        )
        mics = None
        if passthrough is not None:
            pt = read_cs(passthrough)
            pt_names = set(pt.dtype.names or ())
            if "uid" in names and "uid" in pt_names:
                pt_idx, found = align_cs_passthrough(cs["uid"], pt)
                if "location/micrograph_uid" in pt_names:
                    m_uids = np.full(n, -1, dtype=np.int64)
                    m_uids[found] = np.asarray(pt["location/micrograph_uid"][pt_idx[found]], dtype=np.int64)
                    mics = m_uids
                if "ctf/exp_group_id" not in names and "location/exp_group_id" in pt_names:
                    og = np.ones(n, dtype=np.int64)
                    og[found] = np.asarray(pt["location/exp_group_id"][pt_idx[found]], dtype=np.int64)

        keys = np.asarray(cs["uid"], dtype=np.uint64) if "uid" in names else None
        return {
            "source_type": "cs",
            "column": col,
            "values": vals,
            "optics_group": og,
            "random_subset": half,
            "micrographs": mics,
            "keys": keys,
        }

    # RELION STAR file
    col = column or "_rlnCtfScalefactor"
    want = [
        col,
        "_rlnOpticsGroup",
        "_rlnRandomSubset",
        "_rlnMicrographName",
        "_rlnImageName",
    ]
    tbl = read_star_table(
        path,
        block_name="data_particles",
        fallback_blocks=("data_",),
        columns=want,
        float_columns=(col,),
        int_columns=("_rlnOpticsGroup", "_rlnRandomSubset"),
    )
    if col not in tbl:
        # Helpful fallback suggestion if default _rlnCtfScalefactor is missing
        avail = [c for c in tbl.all_columns if "scale" in c.lower() or "norm" in c.lower()]
        raise KeyError(
            f"Column '{col}' not found in '{path}' ({tbl.block_name}). "
            f"Scale-like columns present: {avail}. Pass --column explicitly."
        )
    vals = np.asarray(tbl[col], dtype=np.float64)
    n = vals.shape[0]
    og = (
        np.asarray(tbl["_rlnOpticsGroup"], dtype=np.int64)
        if "_rlnOpticsGroup" in tbl
        else np.ones(n, dtype=np.int64)
    )
    half = (
        np.asarray(tbl["_rlnRandomSubset"], dtype=np.int64)
        if "_rlnRandomSubset" in tbl
        else None
    )
    mics = tbl["_rlnMicrographName"] if "_rlnMicrographName" in tbl else None
    keys = tbl["_rlnImageName"] if "_rlnImageName" in tbl else None
    return {
        "source_type": "star",
        "column": col,
        "values": vals,
        "optics_group": og,
        "random_subset": half,
        "micrographs": mics,
        "keys": keys,
    }


def _summary_stats(vals: np.ndarray) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    fin = a[np.isfinite(a)]
    if fin.size == 0:
        return {"n": int(a.size), "n_finite": 0}
    mean = float(np.mean(fin))
    std = float(np.std(fin))
    skew = float(np.mean(((fin - mean) / std) ** 3)) if std > 0.0 else 0.0
    p = np.percentile(fin, [1, 5, 25, 50, 75, 95, 99])
    return {
        "n": int(a.size),
        "n_finite": int(fin.size),
        "mean": mean,
        "std": std,
        "skewness": skew,
        "min": float(np.min(fin)),
        "p01": float(p[0]),
        "p05": float(p[1]),
        "p25": float(p[2]),
        "p50": float(p[3]),
        "p75": float(p[4]),
        "p95": float(p[5]),
        "p99": float(p[6]),
        "max": float(np.max(fin)),
        "frac_lt_0_5": float(np.mean(fin < 0.5)),
        "frac_lt_0_25": float(np.mean(fin < 0.25)),
        "frac_le_0": float(np.mean(fin <= 0.0)),
    }


def _compute_micrograph_medians(vals: np.ndarray, mics: Any) -> Optional[np.ndarray]:
    if mics is None or len(mics) == 0:
        return None
    m_arr = np.asarray(mics)
    _, inv = np.unique(m_arr, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    inv_sorted = inv[order]
    v_sorted = vals[order]
    boundaries = np.flatnonzero(np.diff(inv_sorted)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(vals)]))
    meds = np.empty(starts.size, dtype=np.float64)
    for idx, (s0, s1) in enumerate(zip(starts, ends)):
        seg = v_sorted[s0:s1]
        seg = seg[np.isfinite(seg)]
        meds[idx] = float(np.median(seg)) if seg.size > 0 else np.nan
    meds = meds[np.isfinite(meds)]
    return meds if meds.size > 0 else None


def _compare_scales(
    primary: Dict[str, Any],
    other: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute global and per-OG Pearson & Spearman correlations between two scale vectors."""
    v1 = primary["values"]
    v2 = other["values"]
    og1 = primary["optics_group"]

    # Align if lengths differ or keys exist and order differs
    k1 = primary["keys"]
    k2 = other["keys"]
    aligned_by = "row_index"
    if (
        k1 is not None
        and k2 is not None
        and primary["source_type"] == other["source_type"]
        and (len(v1) != len(v2) or not np.array_equal(k1, k2))
    ):
        if primary["source_type"] == "cs":
            order = np.argsort(k2, kind="mergesort")
            sk2 = k2[order]
            pos = np.searchsorted(sk2, k1)
            ok = (pos < sk2.size)
            sp = np.where(ok, pos, 0)
            ok = ok & (sk2[sp] == k1)
            v1 = v1[ok]
            og1 = og1[ok]
            v2 = v2[order[sp[ok]]]
            aligned_by = "uid"
        else:
            lookup = {key: i for i, key in enumerate(k2)}
            idx1 = []
            idx2 = []
            for i, key in enumerate(k1):
                j = lookup.get(key)
                if j is not None:
                    idx1.append(i)
                    idx2.append(j)
            v1 = v1[idx1]
            og1 = og1[idx1]
            v2 = v2[idx2]
            aligned_by = "_rlnImageName"
    elif len(v1) != len(v2):
        raise ValueError(
            f"Cannot compare scale arrays of different lengths ({len(v1)} vs {len(v2)}) "
            "without matching particle keys."
        )

    valid = np.isfinite(v1) & np.isfinite(v2)
    v1 = v1[valid]
    v2 = v2[valid]
    og1 = og1[valid]

    def _corr(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        if a.size < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
            return {"n": int(a.size), "pearson_r": None, "spearman_r": None}
        pr = float(pearsonr(a, b)[0])
        sr = float(spearmanr(a, b)[0])
        return {"n": int(a.size), "pearson_r": pr, "spearman_r": sr}

    per_og: Dict[str, Any] = {}
    for g in np.unique(og1):
        m = og1 == g
        per_og[str(int(g))] = _corr(v1[m], v2[m])

    return {
        "aligned_by": aligned_by,
        "global": _corr(v1, v2),
        "per_optics_group": per_og,
    }


def _plot_scale_report(
    out_path: str,
    vals: np.ndarray,
    og: np.ndarray,
    col_name: str,
    gmm: GMM1DResult,
    threshold_lo: Optional[float],
    threshold_hi: Optional[float],
    mic_meds: Optional[np.ndarray],
) -> None:
    plt = init_headless_pyplot()
    fin = vals[np.isfinite(vals)]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # Panel 1: Histogram + GMM fit
    ax = axes[0, 0]
    if gmm.log_scale:
        z = np.log(fin[fin > 0.0])
        xlabel = f"ln({col_name})"
    else:
        z = fin
        xlabel = col_name

    lo_p, hi_p = np.percentile(z, [0.5, 99.5])
    if hi_p <= lo_p:
        lo_p, hi_p = float(z.min()) - 0.1, float(z.max()) + 0.1
    z_grid = np.linspace(lo_p, hi_p, 400)
    ax.hist(z, bins=80, range=(lo_p, hi_p), density=True, color="#4C78A8", alpha=0.45, label="Empirical")

    if gmm.std1 > 0.0:
        p_k1 = np.exp(-0.5 * ((z_grid - gmm.mu1) / gmm.std1) ** 2) / (gmm.std1 * math.sqrt(2.0 * math.pi))
        ax.plot(z_grid, p_k1, "--", color="#555555", lw=1.3, label="K=1 fit")
        w0, w1 = gmm.weights
        m0, m1 = gmm.means_z
        s0, s1 = gmm.stds_z
        if s0 > 0.0 and s1 > 0.0:
            c0 = w0 * np.exp(-0.5 * ((z_grid - m0) / s0) ** 2) / (s0 * math.sqrt(2.0 * math.pi))
            c1 = w1 * np.exp(-0.5 * ((z_grid - m1) / s1) ** 2) / (s1 * math.sqrt(2.0 * math.pi))
            ax.plot(z_grid, c0, color="#E45756", lw=1.6, label=f"Low comp (w={w0:.2f})")
            ax.plot(z_grid, c1, color="#54A24B", lw=1.6, label=f"High comp (w={w1:.2f})")
            ax.plot(z_grid, c0 + c1, color="#111111", lw=1.4, label="K=2 mixture")

    if gmm.boundary_z is not None:
        ax.axvline(gmm.boundary_z, color="#E45756", ls=":", lw=1.8, label=f"Bayes={gmm.boundary:.3g}")
    if threshold_lo is not None:
        t_plot = math.log(threshold_lo) if (gmm.log_scale and threshold_lo > 0) else threshold_lo
        ax.axvline(t_plot, color="#F58518", ls="-.", lw=1.6, label=f"Cut>={threshold_lo:.3g}")

    verdict = "BIMODAL" if gmm.is_bimodal else "UNIMODAL"
    ax.set_title(f"Scale Distribution ({verdict}: ΔBIC={gmm.delta_bic:.1f}, D={gmm.ashman_d:.2f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel 2: Per-optics-group distributions
    ax = axes[0, 1]
    unique_og = np.unique(og)
    if unique_og.size <= 16:
        data_og = [vals[(og == g) & np.isfinite(vals)] for g in unique_og]
        labels_og = [f"OG{int(g)}\n(n={d.size})" for g, d in zip(unique_og, data_og)]
        bp = ax.boxplot(
            data_og,
            labels=labels_og,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#72B7B2")
            patch.set_alpha(0.7)
        if threshold_lo is not None:
            ax.axhline(threshold_lo, color="#E45756", ls="--", lw=1.3)
        ax.set_title(f"Per-Optics-Group {col_name} ({unique_og.size} OGs)")
        ax.set_ylabel(col_name)
    else:
        og_meds = [float(np.median(vals[(og == g) & np.isfinite(vals)])) for g in unique_og]
        ax.hist(og_meds, bins=30, color="#72B7B2", edgecolor="white")
        ax.set_title(f"Optics-Group Medians ({unique_og.size} OGs)")
        ax.set_xlabel(f"Median {col_name}")
        ax.set_ylabel("Optics Groups")
    ax.grid(True)

    # Panel 3: Empirical CDF
    ax = axes[1, 0]
    s_fin = np.sort(fin)
    step = max(1, s_fin.size // 4000)
    xs = s_fin[::step]
    ys = np.linspace(0.0, 1.0, xs.size)
    ax.plot(xs, ys, color="#4C78A8", lw=1.8)
    for pct, col_c in ((5, "#888888"), (50, "#111111"), (95, "#888888")):
        pv = float(np.percentile(fin, pct))
        ax.axvline(pv, color=col_c, ls=":", lw=1.0)
    if threshold_lo is not None:
        frac_drop = float(np.mean(fin < threshold_lo)) * 100.0
        ax.axvline(threshold_lo, color="#E45756", ls="--", lw=1.5, label=f"Cut={threshold_lo:.3g} ({frac_drop:.1f}% below)")
        ax.legend(loc="lower right")
    ax.set_xlim(np.percentile(fin, 0.2), np.percentile(fin, 99.8))
    ax.set_title("Empirical CDF")
    ax.set_xlabel(col_name)
    ax.set_ylabel("Cumulative Fraction")
    ax.grid(True)

    # Panel 4: Per-micrograph median scale (or log-transformed histogram fallback)
    ax = axes[1, 1]
    if mic_meds is not None and mic_meds.size >= 2:
        ax.hist(mic_meds, bins=min(60, max(10, mic_meds.size // 10)), color="#54A24B", alpha=0.75, edgecolor="white")
        ax.axvline(float(np.median(mic_meds)), color="#111111", ls="--", lw=1.3, label=f"Median={np.median(mic_meds):.3g}")
        ax.set_title(f"Per-Micrograph Median {col_name} (M={mic_meds.size})")
        ax.set_xlabel(f"Micrograph Median {col_name}")
        ax.set_ylabel("Micrographs")
        ax.legend()
    else:
        pos = fin[fin > 0.0]
        if pos.size > 0:
            ax.hist(np.log10(pos), bins=60, color="#B279A2", alpha=0.75)
            ax.set_title(f"log10({col_name}) Distribution")
            ax.set_xlabel(f"log10({col_name})")
            ax.set_ylabel("Particles")
        else:
            ax.text(0.5, 0.5, "No micrograph or positive scale data", ha="center", va="center")
    ax.grid(True)

    fig.tight_layout()
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_scale_command(args, ctx: ComputeContext) -> int:
    """Execute ``relion_neon_diag scale``."""
    src_path = args.input
    if not src_path:
        raise ValueError("scale subcommand requires an input .star or .cs path (--input or positional).")

    loaded = _load_scale_columns(src_path, column=args.column, passthrough=args.passthrough)
    vals = loaded["values"]
    og = loaded["optics_group"]
    half = loaded["random_subset"]
    col_name = loaded["column"]

    global_stats = _summary_stats(vals)

    # Per-OG summary
    per_og_stats: Dict[str, Any] = {}
    unique_og = np.unique(og)
    for g in unique_og:
        per_og_stats[str(int(g))] = _summary_stats(vals[og == g])

    # Per-half-set gauge check
    per_half_stats: Dict[str, Any] = {}
    if half is not None:
        for h in np.unique(half):
            per_half_stats[str(int(h))] = _summary_stats(vals[half == h])

    # Global 1D K in {1, 2} EM-GMM
    gmm_global = fit_gmm_1d(
        vals,
        log_scale=bool(args.log_scale),
        min_delta_bic=float(args.min_delta_bic),
        min_ashman_d=float(args.min_ashman_d),
        min_weight=float(args.min_weight),
    )

    per_og_gmm: Dict[str, Any] = {}
    if args.per_optics_group and unique_og.size > 1:
        for g in unique_og:
            per_og_gmm[str(int(g))] = fit_gmm_1d(
                vals[og == g],
                log_scale=bool(args.log_scale),
                min_delta_bic=float(args.min_delta_bic),
                min_ashman_d=float(args.min_ashman_d),
                min_weight=float(args.min_weight),
            )

    # Optional comparison against another STAR / .cs file
    compare_info: Optional[Dict[str, Any]] = None
    if args.compare:
        other = _load_scale_columns(
            args.compare,
            column=args.compare_column,
            passthrough=args.compare_passthrough,
        )
        compare_info = _compare_scales(loaded, other)

    # Optional micrograph aggregation
    mic_meds = _compute_micrograph_medians(vals, loaded["micrographs"])
    mic_stats = _summary_stats(mic_meds) if mic_meds is not None else None

    # Optional filtering / curation
    filter_info: Optional[Dict[str, Any]] = None
    eff_lo: Optional[float] = args.min_scale
    eff_hi: Optional[float] = args.max_scale

    if args.filter_out:
        n = vals.shape[0]
        keep_mask = np.isfinite(vals)
        method = "manual"

        if eff_lo is not None or eff_hi is not None:
            if eff_lo is not None:
                keep_mask &= vals >= float(eff_lo)
            if eff_hi is not None:
                keep_mask &= vals <= float(eff_hi)
        elif args.per_optics_group and unique_og.size > 1:
            method = "gmm_per_optics_group"
            og_decisions: Dict[str, Any] = {}
            for g in unique_og:
                g_key = str(int(g))
                gm = per_og_gmm[g_key]
                m_g = og == g
                if gm.is_bimodal and gm.boundary is not None:
                    keep_mask[m_g] &= vals[m_g] >= gm.boundary
                    og_decisions[g_key] = {"filtered": True, "boundary": gm.boundary}
                elif args.force:
                    if gm.boundary is not None:
                        keep_mask[m_g] &= vals[m_g] >= gm.boundary
                        og_decisions[g_key] = {"filtered": True, "forced": True, "boundary": gm.boundary}
                    else:
                        post = gm.posterior_upper(vals[m_g])
                        keep_mask[m_g] &= post >= 0.5
                        og_decisions[g_key] = {"filtered": True, "forced_posterior": True}
                else:
                    og_decisions[g_key] = {
                        "filtered": False,
                        "reason": "; ".join(gm.unimodal_reasons),
                    }
            if not any(d.get("filtered") for d in og_decisions.values()):
                raise RuntimeError(
                    "Refusing to filter: no optics group passed the GMM bimodality guard. "
                    "Pass --force to override or specify explicit --min-scale."
                )
        else:
            method = "gmm_global"
            if not gmm_global.is_bimodal and not args.force:
                reasons = "; ".join(gmm_global.unimodal_reasons)
                raise RuntimeError(
                    f"Refusing to filter unimodal distribution ({reasons}). "
                    "Pass --force to override or specify an explicit --min-scale threshold."
                )
            if gmm_global.boundary is not None:
                eff_lo = float(gmm_global.boundary)
                keep_mask &= vals >= eff_lo
            else:
                # --force when no interior root exists: fall back to posterior >= 0.5
                method = "gmm_global_forced_posterior"
                keep_mask &= gmm_global.posterior_upper(vals) >= 0.5

        if loaded["source_type"] == "cs":
            n_kept, n_pt = write_cs_subset(
                src_path=src_path,
                dst_path=args.filter_out,
                keep_mask=keep_mask,
                passthrough_path=args.passthrough,
                passthrough_out_path=args.passthrough_out,
            )
            filter_info = {
                "method": method,
                "out_path": args.filter_out,
                "passthrough_out": args.passthrough_out if args.passthrough else None,
                "n_input": int(n),
                "n_kept": int(n_kept),
                "n_removed": int(n - n_kept),
                "frac_kept": float(n_kept) / max(1, n),
                "n_passthrough_kept": n_pt,
                "min_scale_applied": eff_lo,
                "max_scale_applied": eff_hi,
            }
        else:
            n_kept = write_star_subset(
                src_path=src_path,
                dst_path=args.filter_out,
                keep_mask=keep_mask,
                target_block="data_particles",
            )
            filter_info = {
                "method": method,
                "out_path": args.filter_out,
                "n_input": int(n),
                "n_kept": int(n_kept),
                "n_removed": int(n - n_kept),
                "frac_kept": float(n_kept) / max(1, n),
                "min_scale_applied": eff_lo,
                "max_scale_applied": eff_hi,
            }

    if args.plot:
        _plot_scale_report(
            out_path=args.plot,
            vals=vals,
            og=og,
            col_name=col_name,
            gmm=gmm_global,
            threshold_lo=eff_lo if eff_lo is not None else gmm_global.boundary,
            threshold_hi=eff_hi,
            mic_meds=mic_meds,
        )

    # Human-readable terminal summary
    print(f"=== relion_neon_diag scale ({col_name}) ===")
    if global_stats.get("n_finite", 0) > 0:
        print(
            f"  Particles : {global_stats['n']} (finite={global_stats['n_finite']}) | "
            f"mean={global_stats['mean']:.4f} ± {global_stats['std']:.4f} | "
            f"p05={global_stats['p05']:.4f} p50={global_stats['p50']:.4f} p95={global_stats['p95']:.4f} | "
            f"<0.5: {100.0 * global_stats['frac_lt_0_5']:.2f}%"
        )
    else:
        print(f"  Particles : {global_stats['n']} (finite=0) | N/A")
    if unique_og.size > 1:
        og_str = ", ".join(
            (
                f"OG{k}: {d['mean']:.3f}±{d['std']:.3f} (n={d['n']})"
                if d.get("n_finite", 0) > 0
                else f"OG{k}: N/A (n={d['n']}, finite=0)"
            )
            for k, d in per_og_stats.items()
        )
        print(f"  OpticsGrp : {og_str}")
    if per_half_stats:
        hs_str = ", ".join(
            (
                f"half{k}: {d['mean']:.5f}"
                if d.get("n_finite", 0) > 0
                else f"half{k}: N/A (finite=0)"
            )
            for k, d in per_half_stats.items()
        )
        print(f"  Half-sets : {hs_str}")
    verdict = "BIMODAL" if gmm_global.is_bimodal else f"UNIMODAL ({'; '.join(gmm_global.unimodal_reasons)})"
    b_str = f"{gmm_global.boundary:.4g}" if gmm_global.boundary is not None else "None"
    print(
        f"  1D EM-GMM : {verdict} | ΔBIC={gmm_global.delta_bic:.1f} | "
        f"Ashman D={gmm_global.ashman_d:.3f} | boundary={b_str} | "
        f"weights=({gmm_global.weights[0]:.3f}, {gmm_global.weights[1]:.3f})"
    )
    if compare_info is not None:
        cg = compare_info["global"]
        print(
            f"  Compare   : aligned_by={compare_info['aligned_by']} n={cg['n']} | "
            f"Pearson r={cg['pearson_r']} | Spearman r={cg['spearman_r']}"
        )
    if filter_info is not None:
        print(
            f"  Filtered  : kept {filter_info['n_kept']}/{filter_info['n_input']} "
            f"({100.0 * filter_info['frac_kept']:.2f}%) -> {filter_info['out_path']}"
        )

    if args.json:
        payload: Dict[str, Any] = {
            "command": "scale",
            "input": src_path,
            "column": col_name,
            "global_stats": global_stats,
            "per_optics_group": per_og_stats,
            "per_half_set": per_half_stats,
            "micrograph_medians_stats": mic_stats,
            "gmm": gmm_global.to_summary_dict(),
            "per_optics_group_gmm": {k: v.to_summary_dict() for k, v in per_og_gmm.items()},
            "comparison": compare_info,
            "filter": filter_info,
            "plot_path": args.plot,
        }
        write_json_report(args.json, payload)

    return 0
