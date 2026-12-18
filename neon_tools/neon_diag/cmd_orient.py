# -*- coding: utf-8 -*-
"""``relion_neon_diag orient`` — 3DFSC, cFAR, tFAR, SCF*, tilt sim & Friedel-ASU rebalancing.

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

from ._device import ComputeContext, init_headless_pyplot, write_json_report
from .fsc3d import FSC3DResult, compute_3dfsc
from .geometry import (
    assign_to_asu_bins,
    euler_to_vectors,
    fibonacci_asu_bins,
    fold_to_friedel_asu,
)
from .io_star import (
    cs_pose_to_vectors,
    is_cs_file,
    read_cs,
    read_star_table,
    write_cs_subset,
    write_star_subset,
)
from .scf import SCFResult, compute_scf, run_tilt_simulation


def _load_particle_orientations(
    path: str,
    rank_by: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    """Load unit viewing vectors + optional quality ranking scores from STAR or .cs."""
    if is_cs_file(path):
        cs = read_cs(path)
        names = set(cs.dtype.names or ())
        if "alignments3D/pose" not in names:
            raise KeyError(f"CryoSPARC .cs file '{path}' does not contain 'alignments3D/pose'.")
        vecs = cs_pose_to_vectors(cs["alignments3D/pose"])
        n = vecs.shape[0]
        scores: Dict[str, np.ndarray] = {}
        if "alignments3D/alpha" in names:
            scores["scale"] = np.asarray(cs["alignments3D/alpha"], dtype=np.float64)
        elif "ctf/scale" in names:
            scores["scale"] = np.asarray(cs["ctf/scale"], dtype=np.float64)
        if "alignments3D/class_posterior" in names:
            scores["pmax"] = np.asarray(cs["alignments3D/class_posterior"], dtype=np.float64)
        elif "alignments3D/pose_ess" in names:
            # Lower pose_ess = sharper pose posterior -> invert so higher is better
            pe = np.asarray(cs["alignments3D/pose_ess"], dtype=np.float64)
            scores["pmax"] = 1.0 / np.maximum(pe, 1e-12)
        if "alignments3D/cross_cor" in names:
            scores["ll"] = np.asarray(cs["alignments3D/cross_cor"], dtype=np.float64)
        return {
            "source_type": "cs",
            "n": n,
            "vectors": vecs,
            "scores": scores,
        }

    want = [
        "_rlnAngleRot",
        "_rlnAngleTilt",
        "_rlnCtfScalefactor",
        "_rlnMaxValueProbDistribution",
        "_rlnLogLikeliContribution",
    ]
    tbl = read_star_table(
        path,
        block_name="data_particles",
        fallback_blocks=("data_",),
        columns=want,
        float_columns=want,
    )
    if "_rlnAngleRot" not in tbl or "_rlnAngleTilt" not in tbl:
        raise KeyError(
            f"STAR file '{path}' ({tbl.block_name}) must contain _rlnAngleRot and _rlnAngleTilt."
        )
    vecs = euler_to_vectors(tbl["_rlnAngleRot"], tbl["_rlnAngleTilt"])
    scores = {}
    if "_rlnCtfScalefactor" in tbl:
        scores["scale"] = np.asarray(tbl["_rlnCtfScalefactor"], dtype=np.float64)
    if "_rlnMaxValueProbDistribution" in tbl:
        scores["pmax"] = np.asarray(tbl["_rlnMaxValueProbDistribution"], dtype=np.float64)
    if "_rlnLogLikeliContribution" in tbl:
        scores["ll"] = np.asarray(tbl["_rlnLogLikeliContribution"], dtype=np.float64)
    return {
        "source_type": "star",
        "n": int(vecs.shape[0]),
        "vectors": vecs,
        "scores": scores,
    }


def _select_rank_scores(
    n: int,
    scores: Dict[str, np.ndarray],
    rank_by: str,
    seed: int,
) -> Tuple[np.ndarray, str]:
    """Resolve particle ranking scores for Friedel-ASU rebalancing."""
    mode = (rank_by or "auto").strip().lower()
    rng = np.random.default_rng(int(seed))

    def _is_informative(arr: Optional[np.ndarray]) -> bool:
        if arr is None or arr.size != n:
            return False
        fin = arr[np.isfinite(arr)]
        return fin.size > 0 and float(np.std(fin)) > 1e-4

    if mode == "auto":
        for key in ("scale", "pmax", "ll"):
            if _is_informative(scores.get(key)):
                arr = np.where(np.isfinite(scores[key]), scores[key], -np.inf)
                return arr, key
        return rng.random(n), "random"

    if mode == "random":
        return rng.random(n), "random"

    if mode in scores:
        arr = np.where(np.isfinite(scores[mode]), scores[mode], -np.inf)
        return arr, mode

    print(
        f"[neon_diag] WARNING: --rank-by '{mode}' column not present in input; "
        "falling back to deterministic random ranking.",
        file=sys.stderr,
    )
    return rng.random(n), "random_fallback"


def _gini(counts: np.ndarray) -> float:
    c = np.sort(np.asarray(counts, dtype=np.float64))
    total = float(np.sum(c))
    n = c.size
    if n == 0 or total <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * c)) / (n * total) - (n + 1.0) / n)


def rebalance_friedel_asu(
    vecs: np.ndarray,
    scores: np.ndarray,
    symmetry: str = "C1",
    n_bins: int = 200,
    max_per_bin: int = 0,
    cap_multiplier: float = 2.0,
    target_n: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Scale/quality-aware Friedel-reduced ASU Fibonacci orientation rebalancing."""
    bin_centers = fibonacci_asu_bins(n_bins=n_bins, symmetry=symmetry)
    actual_bins = int(bin_centers.shape[0])
    bin_ids = assign_to_asu_bins(vecs, bin_centers, symmetry=symmetry)
    counts_before = np.bincount(bin_ids, minlength=actual_bins)

    if target_n > 0:
        if target_n >= vecs.shape[0]:
            cap = int(counts_before.max()) if counts_before.size else 0
        else:
            # Binary search water-filling cap so sum(min(count, cap)) <= target_n (closest)
            lo, hi = 1, int(counts_before.max())
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if int(np.sum(np.minimum(counts_before, mid))) <= target_n:
                    lo = mid
                else:
                    hi = mid - 1
            cap = lo
    elif max_per_bin > 0:
        cap = int(max_per_bin)
    else:
        nz = counts_before[counts_before > 0]
        med = float(np.median(nz)) if nz.size > 0 else 1.0
        cap = max(1, int(math.ceil(med * float(cap_multiplier))))

    # Group particles by bin and keep top-`cap` highest-scoring particles in each bin
    keep_mask = np.zeros(vecs.shape[0], dtype=bool)
    order = np.argsort(bin_ids, kind="mergesort")
    bins_sorted = bin_ids[order]
    split_pts = np.flatnonzero(np.diff(bins_sorted)) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [order.size]))

    for s0, s1 in zip(starts, ends):
        idx_bin = order[s0:s1]
        if idx_bin.size <= cap:
            keep_mask[idx_bin] = True
        else:
            sc = scores[idx_bin]
            # Partial top-k selection for speed, deterministic tie-breaking by index
            top_local = np.argpartition(sc, idx_bin.size - cap)[idx_bin.size - cap :]
            keep_mask[idx_bin[top_local]] = True

    counts_after = np.bincount(bin_ids[keep_mask], minlength=actual_bins)
    info = {
        "symmetry": symmetry.strip().upper() or "C1",
        "n_bins_requested": int(n_bins),
        "n_bins_actual": actual_bins,
        "cap_per_bin": int(cap),
        "n_before": int(vecs.shape[0]),
        "n_after": int(np.sum(keep_mask)),
        "frac_kept": float(np.mean(keep_mask)),
        "bin_counts_before": {
            "min": int(counts_before.min()),
            "median": float(np.median(counts_before)),
            "max": int(counts_before.max()),
            "n_empty": int(np.sum(counts_before == 0)),
            "gini": _gini(counts_before),
        },
        "bin_counts_after": {
            "min": int(counts_after.min()),
            "median": float(np.median(counts_after)),
            "max": int(counts_after.max()),
            "n_empty": int(np.sum(counts_after == 0)),
            "gini": _gini(counts_after),
        },
        "_counts_before": counts_before,
        "_counts_after": counts_after,
    }
    return keep_mask, info


def _dirs_to_az_el_deg(dirs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert unit vectors to azimuth in [-180, 180] deg and elevation in [-90, 90] deg."""
    az = np.rad2deg(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el = np.rad2deg(np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0)))
    return az, el


def _plot_orient_report(
    out_path: str,
    fsc_res: Optional[FSC3DResult],
    scf_res: Optional[SCFResult],
    vecs_folded: Optional[np.ndarray],
    tilt_rows: Optional[List[Dict[str, Any]]],
    rebal_info: Optional[Dict[str, Any]],
    scf_after: Optional[SCFResult],
) -> None:
    plt = init_headless_pyplot()
    has_fsc = fsc_res is not None
    has_part = scf_res is not None

    if has_fsc and has_part:
        nrows, ncols = 2, 3
        figsize = (15.0, 8.8)
    elif has_fsc:
        nrows, ncols = 1, 3
        figsize = (15.0, 4.6)
    else:
        nrows, ncols = 1, 2 if (tilt_rows or rebal_info) else 1
        figsize = (11.5 if ncols == 2 else 6.5, 4.8)

    fig, axes_raw = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes_raw).ravel()
    ax_i = 0

    if has_fsc and fsc_res is not None:
        # Panel A: Global FSC + cFSC envelope + directional 0.143 resolution histogram
        ax = axes[ax_i]
        ax_i += 1
        f_inv = fsc_res.freqs_inv_angst
        cfsc_mean = np.mean(fsc_res.cfsc, axis=1)
        cfsc_std = np.std(fsc_res.cfsc, axis=1)
        cfsc_min = np.min(fsc_res.cfsc, axis=1)
        cfsc_max = np.max(fsc_res.cfsc, axis=1)

        ax.fill_between(f_inv, cfsc_min, cfsc_max, color="#4C78A8", alpha=0.14, label="cFSC min–max")
        ax.fill_between(
            f_inv,
            np.clip(cfsc_mean - cfsc_std, -1.0, 1.0),
            np.clip(cfsc_mean + cfsc_std, -1.0, 1.0),
            color="#4C78A8",
            alpha=0.32,
            label="cFSC ±1σ",
        )
        ax.plot(f_inv, fsc_res.global_fsc, color="#111111", lw=1.8, label=f"Global ({fsc_res.global_res_0143:.2f} Å)")
        ax.axhline(fsc_res.fsc_cutoff, color="#E45756", ls="--", lw=1.1, label=f"FSC={fsc_res.fsc_cutoff}")

        # Overlay histogram of directional 0.143 frequencies on twin axis
        ax2 = ax.twinx()
        inv_dir_res = 1.0 / np.maximum(fsc_res.dir_res_interp, 1e-6)
        ax2.hist(inv_dir_res, bins=30, color="#54A24B", alpha=0.32, edgecolor="none")
        ax2.set_ylabel("Directional 0.143 count", color="#2E7D32")
        ax2.tick_params(axis="y", labelcolor="#2E7D32")
        ax2.spines["top"].set_visible(False)

        sph_txt = f"{fsc_res.sphericity:.3f}" if fsc_res.sphericity is not None else "N/A"
        ax.set_title(
            f"3DFSC | Sph={sph_txt} | cFAR={fsc_res.cfar:.3f} | tFAR={fsc_res.tfar:.3f}"
        )
        ax.set_xlabel("Spatial frequency (1/Å)")
        ax.set_ylabel("FSC")
        ax.set_ylim(-0.08, 1.05)
        ax.grid(True)
        ax.legend(loc="lower left", fontsize=7.5)

        # Panel B: Directional resolution map (conical axes on upper hemisphere)
        ax = axes[ax_i]
        ax_i += 1
        az, el = _dirs_to_az_el_deg(fsc_res.directions)
        sc = ax.scatter(
            az, el, c=fsc_res.dir_res_interp, s=11, cmap="viridis_r", edgecolors="none"
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Directional Res (Å)")
        ax.set_title(
            f"cFSC Resolution [{fsc_res.dir_res_stats_interp['min']:.2f}–"
            f"{fsc_res.dir_res_stats_interp['max']:.2f} Å]"
        )
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.set_xlim(-180, 180)
        ax.set_ylim(0, 90)
        ax.grid(True)

        # Panel C: Relative Signal (tFSC) by viewing direction
        ax = axes[ax_i]
        ax_i += 1
        sc2 = ax.scatter(
            az, el, c=fsc_res.relative_signal, s=11, cmap="magma", vmin=0.0, vmax=1.0, edgecolors="none"
        )
        cb2 = fig.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04)
        cb2.set_label("Relative Signal")
        ax.set_title(f"Relative Signal (tFSC) | tFAR={fsc_res.tfar:.3f}")
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.set_xlim(-180, 180)
        ax.set_ylim(0, 90)
        ax.grid(True)

    if has_part and scf_res is not None and vecs_folded is not None and ax_i < axes.size:
        # Panel D: Viewing direction density heatmap (hemisphere)
        ax = axes[ax_i]
        ax_i += 1
        az_v, el_v = _dirs_to_az_el_deg(vecs_folded)
        h = ax.hist2d(az_v, el_v, bins=[72, 24], range=[[-180, 180], [0, 90]], cmap="inferno")
        fig.colorbar(h[3], ax=ax, fraction=0.046, pad=0.04, label="Particles")
        ax.set_title(
            f"Viewing Density ({scf_res.symmetry}) | SCF*={scf_res.scf_star:.3f} (q={scf_res.q_unsampled:.3f})"
        )
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.grid(True)

    if tilt_rows and ax_i < axes.size:
        ax = axes[ax_i]
        ax_i += 1
        angs = [r["tilt_deg"] for r in tilt_rows]
        pure = [r["pure_tilt_scf_star"] for r in tilt_rows]
        mix = [r["mix_50_50_scf_star"] for r in tilt_rows]
        ax.plot(angs, pure, "o-", color="#4C78A8", lw=1.8, label="Pure tilt (α°)")
        ax.plot(angs, mix, "s--", color="#54A24B", lw=1.8, label="50% 0° + 50% α°")
        ax.axhline(0.81, color="#E45756", ls=":", lw=1.2, label="SCF*=0.81 ref")
        ax.set_title("Simulated Stage-Tilt SCF* Recovery")
        ax.set_xlabel("Stage Tilt Angle (deg)")
        ax.set_ylabel("SCF*")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True)
        ax.legend()

    if rebal_info is not None and ax_i < axes.size:
        ax = axes[ax_i]
        ax_i += 1
        cb_arr = rebal_info["_counts_before"]
        ca_arr = rebal_info["_counts_after"]
        bins_h = np.linspace(0, max(1, int(cb_arr.max())), 35)
        ax.hist(cb_arr, bins=bins_h, alpha=0.45, color="#E45756", label=f"Before (n={rebal_info['n_before']})")
        ax.hist(ca_arr, bins=bins_h, alpha=0.65, color="#54A24B", label=f"After (n={rebal_info['n_after']})")
        ax.axvline(rebal_info["cap_per_bin"], color="#111111", ls="--", lw=1.2, label=f"Cap={rebal_info['cap_per_bin']}")
        title_r = "Friedel-ASU Rebalancing"
        if scf_res is not None and scf_after is not None:
            title_r += f" | SCF*: {scf_res.scf_star:.3f} → {scf_after.scf_star:.3f}"
        ax.set_title(title_r)
        ax.set_xlabel("Particles per ASU Bin")
        ax.set_ylabel("Bins")
        ax.grid(True)
        ax.legend(fontsize=7.5)

    # Hide any unused subplot slots cleanly
    for j in range(ax_i, axes.size):
        axes[j].axis("off")

    fig.tight_layout()
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_orient_command(args, ctx: ComputeContext) -> int:
    """Execute ``relion_neon_diag orient``."""
    has_maps = bool(args.half1 or args.half2)
    has_particles = bool(args.particles)
    if not has_maps and not has_particles:
        raise ValueError(
            "orient subcommand requires (--half1 and --half2) and/or --particles."
        )
    if has_maps and not (args.half1 and args.half2):
        raise ValueError("Both --half1 and --half2 must be provided together.")
    if args.rebalance and not has_particles:
        raise ValueError("--rebalance requires --particles.")
    if args.rebalance and not args.out:
        raise ValueError("--rebalance requires --out PATH to write the rebalanced subset.")

    fsc_res: Optional[FSC3DResult] = None
    if has_maps:
        fsc_res = compute_3dfsc(
            half1_path=args.half1,
            half2_path=args.half2,
            ctx=ctx,
            mask_path=args.mask,
            apix=args.apix,
            cone_angle_deg=float(args.cone_angle),
            num_dirs=int(args.num_dirs),
            fsc_cutoff=float(args.fsc_cutoff),
            sphericity_threshold=float(args.sphericity_threshold),
            highpass_angst=float(args.highpass_angst),
            grid_ntheta=int(args.grid_ntheta),
            grid_nphi=int(args.grid_nphi),
            chunk_z=int(args.chunk_z),
            compute_sphericity=not bool(args.no_sphericity),
            write_3dfsc_mrc=args.write_3dfsc_mrc,
        )

    scf_res: Optional[SCFResult] = None
    scf_after: Optional[SCFResult] = None
    vecs_folded: Optional[np.ndarray] = None
    tilt_rows: Optional[List[Dict[str, Any]]] = None
    rebal_info: Optional[Dict[str, Any]] = None

    if has_particles:
        p_data = _load_particle_orientations(
            args.particles, rank_by=args.rank_by, seed=int(args.seed)
        )
        vecs = p_data["vectors"]
        vecs_folded = fold_to_friedel_asu(vecs, symmetry="C1")  # hemisphere for density plot
        scf_res = compute_scf(
            viewing_dirs=vecs,
            ctx=ctx,
            symmetry=args.sym,
            scf_n=int(args.scf_n),
            fourier_radius=float(args.scf_radius),
            n_eval_dirs=int(args.scf_eval_dirs),
            seed=int(args.seed),
        )

        if args.tilt_sim:
            if args.tilt_sim.strip().lower() == "auto":
                angles = [0.0, 15.0, 30.0, 40.0, 45.0]
            else:
                angles = [float(x) for x in args.tilt_sim.split(",") if x.strip()]
            tilt_rows = run_tilt_simulation(
                viewing_dirs=vecs,
                tilt_angles_deg=angles,
                ctx=ctx,
                symmetry=args.sym,
                scf_n=int(args.scf_n),
                fourier_radius=float(args.scf_radius),
                n_eval_dirs=int(args.scf_eval_dirs),
                seed=int(args.seed),
            )

        if args.rebalance:
            rank_scores, rank_used = _select_rank_scores(
                n=p_data["n"],
                scores=p_data["scores"],
                rank_by=args.rank_by,
                seed=int(args.seed),
            )
            keep_mask, rebal_info = rebalance_friedel_asu(
                vecs=vecs,
                scores=rank_scores,
                symmetry=args.sym,
                n_bins=int(args.rebalance_bins),
                max_per_bin=int(args.max_per_bin),
                cap_multiplier=float(args.cap_multiplier),
                target_n=int(args.target_n),
            )
            rebal_info["rank_by_used"] = rank_used
            if p_data["source_type"] == "cs":
                n_kept, n_pt = write_cs_subset(
                    src_path=args.particles,
                    dst_path=args.out,
                    keep_mask=keep_mask,
                    passthrough_path=args.passthrough,
                    passthrough_out_path=args.passthrough_out,
                )
                rebal_info["out_path"] = args.out
                rebal_info["n_passthrough_kept"] = n_pt
            else:
                n_kept = write_star_subset(
                    src_path=args.particles,
                    dst_path=args.out,
                    keep_mask=keep_mask,
                    target_block="data_particles",
                )
                rebal_info["out_path"] = args.out
            assert n_kept == rebal_info["n_after"]

            scf_after = compute_scf(
                viewing_dirs=vecs[keep_mask],
                ctx=ctx,
                symmetry=args.sym,
                scf_n=int(args.scf_n),
                fourier_radius=float(args.scf_radius),
                n_eval_dirs=int(args.scf_eval_dirs),
                seed=int(args.seed),
            )
            rebal_info["scf_star_before"] = float(scf_res.scf_star)
            rebal_info["scf_star_after"] = float(scf_after.scf_star)

    if args.plot:
        _plot_orient_report(
            out_path=args.plot,
            fsc_res=fsc_res,
            scf_res=scf_res,
            vecs_folded=vecs_folded,
            tilt_rows=tilt_rows,
            rebal_info=rebal_info,
            scf_after=scf_after,
        )

    # Terminal summary
    print("=== relion_neon_diag orient ===")
    if fsc_res is not None:
        sph_str = f"{fsc_res.sphericity:.4f} ({fsc_res.sphericity_method})" if fsc_res.sphericity is not None else "skipped"
        ds = fsc_res.dir_res_stats_interp
        print(
            f"  3DFSC     : box={fsc_res.box_size} apix={fsc_res.apix:.4f} Å | "
            f"global 0.143={fsc_res.global_res_0143:.2f} Å (0.5={fsc_res.global_res_0500:.2f} Å) | "
            f"backend={fsc_res.backend_used}"
        )
        print(
            f"  Anisotropy: Sphericity={sph_str} | cFAR={fsc_res.cfar:.4f} | tFAR={fsc_res.tfar:.4f} | "
            f"dir res [min, med, max]=[{ds['min']:.2f}, {ds['median']:.2f}, {ds['max']:.2f}] Å"
        )
    if scf_res is not None:
        print(
            f"  SCF*      : SCF*={scf_res.scf_star:.4f} (B&L half={scf_res.scf_star_bl:.4f}, "
            f"SCF+={scf_res.scf_plus:.4f}) | p={scf_res.p_sampled:.4f} q={scf_res.q_unsampled:.4f} | "
            f"sym={scf_res.symmetry} (|G|={scf_res.sym_order}) N_used={scf_res.n_particles_used}/{scf_res.n_particles_total} | "
            f"backend={scf_res.backend_used}"
        )
    if tilt_rows:
        t_str = ", ".join(
            f"{r['tilt_deg']:.0f}°: pure={r['pure_tilt_scf_star']:.3f}/mix={r['mix_50_50_scf_star']:.3f}"
            for r in tilt_rows
        )
        print(f"  Tilt Sim  : {t_str}")
    if rebal_info is not None:
        print(
            f"  Rebalance : kept {rebal_info['n_after']}/{rebal_info['n_before']} "
            f"({100.0 * rebal_info['frac_kept']:.1f}%) | bins={rebal_info['n_bins_actual']} "
            f"cap={rebal_info['cap_per_bin']} rank={rebal_info['rank_by_used']} | "
            f"Gini {rebal_info['bin_counts_before']['gini']:.3f} -> {rebal_info['bin_counts_after']['gini']:.3f} | "
            f"SCF* {rebal_info['scf_star_before']:.4f} -> {rebal_info['scf_star_after']:.4f} -> {rebal_info['out_path']}"
        )

    if args.json:
        rebal_clean = None
        if rebal_info is not None:
            rebal_clean = {k: v for k, v in rebal_info.items() if not k.startswith("_")}
        payload: Dict[str, Any] = {
            "command": "orient",
            "fsc3d": fsc_res.to_summary_dict() if fsc_res is not None else None,
            "scf": scf_res.to_summary_dict() if scf_res is not None else None,
            "tilt_simulation": tilt_rows,
            "rebalance": rebal_clean,
            "scf_after_rebalance": scf_after.to_summary_dict() if scf_after is not None else None,
            "plot_path": args.plot,
        }
        write_json_report(args.json, payload)

    return 0
