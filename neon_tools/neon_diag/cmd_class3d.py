# -*- coding: utf-8 -*-
"""``relion_neon_diag class3d`` — Class3D convergence, trajectory/population ESS & bounds.

Implements:
- Multi-iteration Class3D trajectory analysis: per-iteration class populations,
  Population ESS, class switch rates, empirical Markov transition matrix, and
  per-particle Trajectory ESS / stability over the last ``--window`` iterations.
- Single-iteration ``--skip_align`` ESS bounds using the exact sharp K > 2 lower
  bound:
      ESS_min(P_max) = (m * P_max^2 + r^2)^{-1},   m = floor(1 / P_max), r = 1 - m * P_max
  and sharp upper bound:
      ESS_max(P_max, K) = (P_max^2 + (1 - P_max)^2 / (K - 1))^{-1}
  with explicit aligned-Class3D guard refusing/warning when
  ``_rlnDoSkipAlign == 0`` or ``P_max < 1 / K``.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._device import ComputeContext, init_headless_pyplot, write_json_report
from .io_star import read_star_kv, read_star_table, write_star_subset

_ITER_RE = re.compile(r"it(\d+)_data\.star$")


def discover_class3d_files(
    job_dir: Optional[str],
    data_stars: Optional[List[str]],
) -> List[Tuple[int, str]]:
    """Return sorted list of ``(iter_num, data_star_path)`` pairs."""
    paths: List[str] = []
    if job_dir:
        paths.extend(glob.glob(os.path.join(job_dir, "*_it*_data.star")))
    if data_stars:
        for pat in data_stars:
            matches = glob.glob(pat)
            paths.extend(matches if matches else [pat])

    if not paths:
        raise FileNotFoundError(
            "No *_data.star files found. Pass --dir <Class3D/jobXXX> or --data-stars <files>."
        )

    # Deduplicate preserving iteration order
    uniq = sorted(set(paths))
    numbered: List[Tuple[int, str]] = []
    for idx, p in enumerate(uniq):
        m = _ITER_RE.search(os.path.basename(p))
        it_num = int(m.group(1)) if m else idx
        numbered.append((it_num, p))
    numbered.sort(key=lambda t: (t[0], t[1]))
    # RELION always writes run_it000_data.star (either missing _rlnClassNumber or carrying
    # stale upstream Class2D class IDs). Exclude it000 during --dir auto-discovery whenever
    # real Class3D iterations (it > 0) exist.
    if job_dir and not data_stars and any(it > 0 for it, _ in numbered):
        numbered = [(it, p) for it, p in numbered if it > 0]
    return numbered


def _sibling_star(data_star_path: str, kind: str) -> Optional[str]:
    """Locate sibling ``*_model.star`` or ``*_optimiser.star`` next to a ``*_data.star``."""
    if data_star_path.endswith("_data.star"):
        cand = data_star_path[: -len("_data.star")] + f"_{kind}.star"
        if os.path.isfile(cand):
            return cand
    return None


def compute_skip_align_ess_bounds(
    pmax: np.ndarray,
    n_classes: int,
    do_skip_align: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Compute exact sharp K>=2 single-iteration ESS bounds for ``--skip_align`` Class3D.

    Refuses when ``do_skip_align == 0`` (aligned Class3D) or when ``P_max < 1/K``
    (which proves joint pose+class marginalization rather than class-only posterior).
    """
    K = int(n_classes)
    p = np.asarray(pmax, dtype=np.float64)
    fin = p[np.isfinite(p)]
    if K < 2:
        return {
            "valid": False,
            "reason": f"n_classes={K} < 2 (single class has trivial ESS=1).",
            "do_skip_align": do_skip_align,
        }
    if fin.size == 0:
        return {
            "valid": False,
            "reason": "no_finite_pmax_values",
            "do_skip_align": do_skip_align,
        }

    if do_skip_align is not None and int(do_skip_align) == 0 and not force:
        msg = (
            "Aligned Class3D detected (_rlnDoSkipAlign == 0): _rlnMaxValueProbDistribution "
            "is a joint (class, pose, shift) posterior maximum, NOT a marginal class posterior. "
            "Refusing single-iteration P_max ESS bounds (use multi-iteration trajectory ESS instead)."
        )
        print(f"[neon_diag] WARNING: {msg}", file=sys.stderr)
        return {
            "valid": False,
            "reason": "aligned_class3d_rlnDoSkipAlign_0",
            "message": msg,
            "do_skip_align": 0,
            "n_classes": K,
            "pmax_median": float(np.median(fin)),
            "frac_below_inv_K": float(np.mean(fin < (1.0 / K - 1e-6))),
        }

    inv_k = 1.0 / float(K)
    below_mask = fin < (inv_k - 1e-6)
    frac_below = float(np.mean(below_mask))
    if frac_below > 0.0 and not force:
        msg = (
            f"{100.0 * frac_below:.2f}% of particles have P_max < 1/K ({inv_k:.4f}), which is "
            "mathematically impossible for class-only --skip_align posteriors (indicates aligned "
            "Class3D with pose/shift marginalization). Refusing single-iteration P_max ESS bounds."
        )
        print(f"[neon_diag] WARNING: {msg}", file=sys.stderr)
        return {
            "valid": False,
            "reason": "pmax_below_1_over_K_indicates_aligned_class3d",
            "message": msg,
            "do_skip_align": do_skip_align,
            "n_classes": K,
            "pmax_min": float(np.min(fin)),
            "pmax_median": float(np.median(fin)),
            "frac_below_inv_K": frac_below,
        }

    # Filter to valid [1/K, 1.0] domain (relevant if --force was passed)
    valid_p = fin[(fin >= inv_k - 1e-6) & (fin <= 1.0 + 1e-6)]
    if valid_p.size == 0:
        return {
            "valid": False,
            "reason": "no_pmax_in_valid_interval_[1/K,1]",
            "do_skip_align": do_skip_align,
            "n_classes": K,
        }
    vp = np.clip(valid_p, inv_k, 1.0)

    # Exact sharp lower bound: ESS_min = (m * P_max^2 + r^2)^{-1}
    # where m = floor(1 / P_max) (capped at K) and r = 1 - m * P_max.
    m = np.minimum(K, np.floor(1.0 / vp + 1e-12).astype(np.int64))
    r = np.maximum(0.0, 1.0 - m * vp)
    sum_sq_max = m * (vp ** 2) + (r ** 2)
    ess_min = 1.0 / sum_sq_max

    # Exact sharp upper bound: remaining mass (1 - P_max) distributed evenly over K - 1 classes
    sum_sq_min = (vp ** 2) + ((1.0 - vp) ** 2) / float(K - 1)
    ess_max = 1.0 / sum_sq_min

    return {
        "valid": True,
        "forced": bool(force and (do_skip_align == 0 or frac_below > 0.0)),
        "do_skip_align": do_skip_align,
        "n_classes": K,
        "n_evaluated": int(vp.size),
        "frac_below_inv_K": frac_below,
        "pmax_mean": float(np.mean(vp)),
        "pmax_median": float(np.median(vp)),
        "ess_min_mean": float(np.mean(ess_min)),
        "ess_min_median": float(np.median(ess_min)),
        "ess_min_p90": float(np.percentile(ess_min, 90)),
        "ess_max_mean": float(np.mean(ess_max)),
        "ess_max_median": float(np.median(ess_max)),
        "ess_max_p90": float(np.percentile(ess_max, 90)),
        "frac_confident_pmax_ge_0_9": float(np.mean(vp >= 0.9)),
        "_ess_min_arr": ess_min,
        "_ess_max_arr": ess_max,
    }


def _population_ess(counts: np.ndarray) -> float:
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 0.0
    f = counts.astype(np.float64) / tot
    denom = float(np.sum(f * f))
    return 1.0 / denom if denom > 0.0 else 0.0


def _compute_transition_matrix(
    prev_cls: np.ndarray,
    curr_cls: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Empirical KxK row-stochastic transition matrix T[a, b] = P(curr=b+1 | prev=a+1)."""
    K = int(n_classes)
    a = np.asarray(prev_cls, dtype=np.int64) - 1
    b = np.asarray(curr_cls, dtype=np.int64) - 1
    valid = (a >= 0) & (a < K) & (b >= 0) & (b < K)
    flat = a[valid] * K + b[valid]
    mat = np.bincount(flat, minlength=K * K).reshape(K, K).astype(np.float64)
    row_sums = mat.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0.0, mat / np.where(row_sums > 0.0, row_sums, 1.0), 0.0)


def _plot_class3d_report(
    out_path: str,
    iters: List[int],
    n_classes: int,
    frac_history: np.ndarray,
    pop_ess_history: List[float],
    switch_rates: List[float],
    trans_mat: Optional[np.ndarray],
    traj_ess: Optional[np.ndarray],
    traj_stab: Optional[np.ndarray],
    single_ess: Dict[str, Any],
) -> None:
    plt = init_headless_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))

    # Panel 1: Class population trajectories + Population ESS
    ax = axes[0, 0]
    x_it = np.asarray(iters, dtype=np.int64)
    for k in range(n_classes):
        ax.plot(x_it, 100.0 * frac_history[:, k], "o-", ms=3.5, lw=1.6, label=f"Class {k + 1}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Class Population (%)")
    ax.set_title(f"Class Populations (K={n_classes}) & Population ESS")
    ax.grid(True)
    if n_classes <= 10:
        ax.legend(loc="upper left", fontsize=7.5, ncol=2)

    ax2 = ax.twinx()
    ax2.plot(x_it, pop_ess_history, "k--", lw=1.6, alpha=0.8, label="Pop ESS")
    ax2.set_ylabel("Population ESS", color="#222222")
    ax2.set_ylim(0.5, max(float(n_classes) + 0.3, 1.5))
    ax2.spines["top"].set_visible(False)

    # Panel 2: Iteration-to-iteration class switch rate
    ax = axes[0, 1]
    if len(switch_rates) > 0:
        ax.plot(x_it[1:], 100.0 * np.asarray(switch_rates), "o-", color="#E45756", lw=1.8)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Particles Changing Class (%)")
        ax.set_title(f"Class Assignment Convergence (final={100.0 * switch_rates[-1]:.2f}%)")
        ax.set_ylim(bottom=0.0)
        ax.grid(True)
    else:
        # Single-iteration bar chart of class populations
        bars = np.arange(1, n_classes + 1)
        ax.bar(bars, 100.0 * frac_history[0], color="#4C78A8")
        ax.set_xlabel("Class")
        ax.set_ylabel("Population (%)")
        ax.set_title(f"Single-Iter Class Distribution (Pop ESS={pop_ess_history[0]:.2f})")
        ax.grid(True, axis="y")

    # Panel 3: Markov transition matrix heatmap
    ax = axes[1, 0]
    if trans_mat is not None:
        im = ax.imshow(100.0 * trans_mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Transition (%)")
        ticks = np.arange(n_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([f"C{k+1}" for k in ticks])
        ax.set_yticklabels([f"C{k+1}" for k in ticks])
        if n_classes <= 10:
            for r_i in range(n_classes):
                for c_i in range(n_classes):
                    val = 100.0 * trans_mat[r_i, c_i]
                    color = "white" if val > 55.0 else "#111111"
                    ax.text(c_i, r_i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=7.5)
        ax.set_xlabel("Class at t")
        ax.set_ylabel("Class at t-1")
        ax.set_title("Empirical Markov Transition Matrix (Last Window)")
    else:
        ax.text(0.5, 0.5, "Transition matrix requires >= 2 iterations", ha="center", va="center")
        ax.axis("off")

    # Panel 4: Trajectory ESS / Stability OR single-iter --skip_align ESS bounds
    ax = axes[1, 1]
    if traj_ess is not None and traj_stab is not None:
        ax.hist(traj_ess, bins=30, color="#54A24B", alpha=0.75, edgecolor="white")
        ax.axvline(float(np.median(traj_ess)), color="#111111", ls="--", lw=1.4, label=f"Median={np.median(traj_ess):.2f}")
        frac_stable = float(np.mean(traj_stab >= 0.999)) * 100.0
        ax.set_title(f"Per-Particle Trajectory ESS ({frac_stable:.1f}% 100%-stable)")
        ax.set_xlabel("Trajectory ESS (1.0 = rock solid)")
        ax.set_ylabel("Particles")
        ax.grid(True)
        ax.legend()
    elif single_ess.get("valid"):
        e_min = single_ess["_ess_min_arr"]
        e_max = single_ess["_ess_max_arr"]
        ax.hist(e_min, bins=35, alpha=0.55, color="#4C78A8", label=f"ESS_min (med={np.median(e_min):.2f})")
        ax.hist(e_max, bins=35, alpha=0.45, color="#F58518", label=f"ESS_max (med={np.median(e_max):.2f})")
        ax.set_title("Single-Iter --skip_align Sharp ESS Bounds")
        ax.set_xlabel("Effective Number of Classes (ESS)")
        ax.set_ylabel("Particles")
        ax.grid(True)
        ax.legend()
    else:
        reason = single_ess.get("reason", "unavailable")
        ax.text(0.5, 0.5, f"Single-iter ESS skipped:\n{reason}", ha="center", va="center", fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_class3d_command(args, ctx: ComputeContext) -> int:
    """Execute ``relion_neon_diag class3d``."""
    data_list = list(args.data_stars or [])
    if args.input:
        data_list.append(args.input)
    iter_files = discover_class3d_files(args.dir, data_list)

    iters: List[int] = []
    class_series: List[np.ndarray] = []
    last_pmax: Optional[np.ndarray] = None
    n_particles = 0
    max_class_seen = 1

    for idx, (it_num, path) in enumerate(iter_files):
        is_last = idx == len(iter_files) - 1
        want = ["_rlnClassNumber"]
        float_cols: Tuple[str, ...] = ()
        if is_last:
            want.append("_rlnMaxValueProbDistribution")
            float_cols = ("_rlnMaxValueProbDistribution",)
        tbl = read_star_table(
            path,
            block_name="data_particles",
            fallback_blocks=("data_",),
            columns=want,
            int_columns=("_rlnClassNumber",),
            float_columns=float_cols,
        )
        if "_rlnClassNumber" not in tbl:
            raise KeyError(f"STAR file '{path}' does not contain _rlnClassNumber.")
        cls = np.asarray(tbl["_rlnClassNumber"], dtype=np.int64)
        if idx == 0:
            n_particles = int(cls.size)
        elif cls.size != n_particles:
            raise ValueError(
                f"Particle count changed between iterations: {n_particles} vs {cls.size} in '{path}'."
            )
        if cls.size > 0:
            max_class_seen = max(max_class_seen, int(np.max(cls)))
        iters.append(it_num)
        class_series.append(cls)
        if is_last and "_rlnMaxValueProbDistribution" in tbl:
            last_pmax = np.asarray(tbl["_rlnMaxValueProbDistribution"], dtype=np.float64)

    last_path = iter_files[-1][1]

    # Inspect model.star and optimiser.star if available
    model_path = args.model_star or _sibling_star(last_path, "model")
    opt_path = args.optimiser_star or _sibling_star(last_path, "optimiser")

    n_classes = max_class_seen
    model_info: Optional[Dict[str, Any]] = None
    if model_path and os.path.isfile(model_path):
        try:
            mg = read_star_kv(model_path, "data_model_general")
            if "_rlnNrClasses" in mg:
                n_classes = max(n_classes, int(float(mg["_rlnNrClasses"])))
            mc = read_star_table(
                model_path,
                block_name="data_model_classes",
                columns=(
                    "_rlnReferenceImage",
                    "_rlnClassDistribution",
                    "_rlnAccuracyRotations",
                    "_rlnAccuracyTranslationsAngst",
                    "_rlnEstimatedResolution",
                    "_rlnOverallFourierCompleteness",
                ),
                float_columns=(
                    "_rlnClassDistribution",
                    "_rlnAccuracyRotations",
                    "_rlnAccuracyTranslationsAngst",
                    "_rlnEstimatedResolution",
                    "_rlnOverallFourierCompleteness",
                ),
            )
            cls_rows = []
            for k in range(mc.row_count):
                cls_rows.append(
                    {
                        "class": k + 1,
                        "reference": mc["_rlnReferenceImage"][k] if "_rlnReferenceImage" in mc else None,
                        "distribution": float(mc["_rlnClassDistribution"][k]) if "_rlnClassDistribution" in mc else None,
                        "estimated_res_A": float(mc["_rlnEstimatedResolution"][k]) if "_rlnEstimatedResolution" in mc else None,
                        "accuracy_rot_deg": float(mc["_rlnAccuracyRotations"][k]) if "_rlnAccuracyRotations" in mc else None,
                        "accuracy_trans_A": float(mc["_rlnAccuracyTranslationsAngst"][k]) if "_rlnAccuracyTranslationsAngst" in mc else None,
                    }
                )
            model_info = {
                "path": model_path,
                "current_resolution_A": float(mg["_rlnCurrentResolution"]) if "_rlnCurrentResolution" in mg else None,
                "log_likelihood": float(mg["_rlnLogLikelihood"]) if "_rlnLogLikelihood" in mg else None,
                "nr_classes": int(n_classes),
                "classes": cls_rows,
            }
        except Exception as exc:
            print(f"[neon_diag] WARNING: Failed reading model.star '{model_path}': {exc}", file=sys.stderr)

    do_skip_align: Optional[int] = None
    if opt_path and os.path.isfile(opt_path):
        try:
            og_kv = read_star_kv(opt_path, "data_optimiser_general")
            if "_rlnDoSkipAlign" in og_kv:
                do_skip_align = int(float(og_kv["_rlnDoSkipAlign"]))
        except Exception as exc:
            print(f"[neon_diag] WARNING: Failed reading optimiser.star '{opt_path}': {exc}", file=sys.stderr)

    # Per-iteration population counts, fractions, Population ESS, and switch rates
    T = len(class_series)
    counts_history = np.zeros((T, n_classes), dtype=np.int64)
    frac_history = np.zeros((T, n_classes), dtype=np.float64)
    pop_ess_history: List[float] = []
    switch_rates: List[float] = []

    for t_i, cls in enumerate(class_series):
        valid = (cls >= 1) & (cls <= n_classes)
        c = np.bincount(cls[valid] - 1, minlength=n_classes)
        counts_history[t_i] = c
        tot = float(c.sum())
        frac_history[t_i] = c / tot if tot > 0.0 else 0.0
        pop_ess_history.append(_population_ess(c))
        if t_i > 0:
            switch_rates.append(float(np.mean(cls != class_series[t_i - 1])) if cls.size > 0 else 0.0)

    # Trajectory ESS, modal stability & Markov transition matrix over last --window iters
    window = max(2, int(args.window))
    traj_summary: Optional[Dict[str, Any]] = None
    trans_mat: Optional[np.ndarray] = None
    traj_ess_arr: Optional[np.ndarray] = None
    traj_stab_arr: Optional[np.ndarray] = None

    if T >= 2 and n_particles > 0 and n_classes > 0:
        w_eff = min(T, window)
        win_cls = np.stack(class_series[-w_eff:], axis=0)  # (W, N)
        # Count visits per particle to each class k in 1..K
        sum_p2 = np.zeros(n_particles, dtype=np.float64)
        max_p = np.zeros(n_particles, dtype=np.float64)
        for k in range(1, n_classes + 1):
            pk = np.mean(win_cls == k, axis=0)
            sum_p2 += pk * pk
            max_p = np.maximum(max_p, pk)
        traj_ess_arr = 1.0 / np.maximum(sum_p2, 1e-12)
        traj_stab_arr = max_p

        # Average transition matrix across last (w_eff - 1) transitions
        t_sum = np.zeros((n_classes, n_classes), dtype=np.float64)
        for t_i in range(T - w_eff + 1, T):
            t_sum += _compute_transition_matrix(class_series[t_i - 1], class_series[t_i], n_classes)
        trans_mat = t_sum / float(w_eff - 1)
        last_trans = _compute_transition_matrix(class_series[-2], class_series[-1], n_classes)

        traj_summary = {
            "n_iterations": T,
            "window_iterations": w_eff,
            "final_switch_rate": float(switch_rates[-1]),
            "mean_window_switch_rate": float(np.mean(switch_rates[-(w_eff - 1) :])),
            "trajectory_ess_mean": float(np.mean(traj_ess_arr)),
            "trajectory_ess_median": float(np.median(traj_ess_arr)),
            "trajectory_ess_p90": float(np.percentile(traj_ess_arr, 90)),
            "stability_mean": float(np.mean(traj_stab_arr)),
            "frac_100pct_stable": float(np.mean(traj_stab_arr >= 1.0 - 1e-12)),
            "frac_ge_80pct_stable": float(np.mean(traj_stab_arr >= 0.8 - 1e-12)),
            "transition_matrix_window": trans_mat.tolist(),
            "transition_matrix_last": last_trans.tolist(),
        }

    # Single-iteration --skip_align sharp ESS bounds
    if last_pmax is not None and last_pmax.size > 0 and n_classes > 0:
        single_ess = compute_skip_align_ess_bounds(
            pmax=last_pmax,
            n_classes=n_classes,
            do_skip_align=do_skip_align,
            force=bool(args.force_skip_align_ess),
        )
    else:
        single_ess = {
            "valid": False,
            "reason": "no_particles" if n_particles == 0 else "missing_rlnMaxValueProbDistribution",
            "do_skip_align": do_skip_align,
        }

    # Optional lossless class selection curation
    select_info: Optional[Dict[str, Any]] = None
    if args.select_classes:
        if not args.out:
            raise ValueError("--select-classes requires --out PATH.")
        chosen = set(int(c) for c in args.select_classes)
        last_cls = class_series[-1]
        keep = np.isin(last_cls, list(chosen))
        if args.min_stability is not None:
            if traj_stab_arr is None:
                raise ValueError("--min-stability requires >= 2 iterations.")
            keep &= traj_stab_arr >= float(args.min_stability)
        if args.min_pmax is not None:
            if last_pmax is None:
                raise ValueError("--min-pmax requires _rlnMaxValueProbDistribution in data.star.")
            keep &= last_pmax >= float(args.min_pmax)

        n_kept = write_star_subset(
            src_path=last_path,
            dst_path=args.out,
            keep_mask=keep,
            target_block="data_particles",
        )
        select_info = {
            "selected_classes": sorted(chosen),
            "source_data_star": last_path,
            "out_path": args.out,
            "n_input": int(n_particles),
            "n_kept": int(n_kept),
            "frac_kept": float(n_kept) / max(1, n_particles),
            "min_stability": args.min_stability,
            "min_pmax": args.min_pmax,
        }

    if args.plot:
        _plot_class3d_report(
            out_path=args.plot,
            iters=iters,
            n_classes=n_classes,
            frac_history=frac_history,
            pop_ess_history=pop_ess_history,
            switch_rates=switch_rates,
            trans_mat=trans_mat,
            traj_ess=traj_ess_arr,
            traj_stab=traj_stab_arr,
            single_ess=single_ess,
        )

    # Terminal summary
    print(f"=== relion_neon_diag class3d (K={n_classes}, N={n_particles}, iters={T}) ===")
    pop_str = ", ".join(
        f"C{k+1}={100.0 * frac_history[-1, k]:.1f}% ({counts_history[-1, k]})"
        for k in range(n_classes)
    )
    print(f"  Final Pop : {pop_str} | Pop ESS={pop_ess_history[-1]:.3f}/{n_classes}")
    if traj_summary is not None:
        print(
            f"  Trajectory: last switch={100.0 * traj_summary['final_switch_rate']:.2f}% | "
            f"window({traj_summary['window_iterations']}) mean traj ESS={traj_summary['trajectory_ess_mean']:.3f} | "
            f"100%-stable={100.0 * traj_summary['frac_100pct_stable']:.1f}%"
        )
    if single_ess.get("valid"):
        print(
            f"  SkipAlign : sharp ESS_min mean={single_ess['ess_min_mean']:.3f} "
            f"(med={single_ess['ess_min_median']:.3f}) | "
            f"ESS_max mean={single_ess['ess_max_mean']:.3f} | "
            f"P_max>=0.9: {100.0 * single_ess['frac_confident_pmax_ge_0_9']:.1f}%"
        )
    else:
        print(f"  SkipAlign : skipped ({single_ess.get('reason')})")
    if select_info is not None:
        print(
            f"  Selected  : classes {select_info['selected_classes']} -> kept "
            f"{select_info['n_kept']}/{select_info['n_input']} ({100.0 * select_info['frac_kept']:.1f}%) "
            f"-> {select_info['out_path']}"
        )

    if args.json:
        single_clean = {k: v for k, v in single_ess.items() if not k.startswith("_")}
        payload: Dict[str, Any] = {
            "command": "class3d",
            "iterations": iters,
            "n_classes": int(n_classes),
            "n_particles": int(n_particles),
            "do_skip_align": do_skip_align,
            "final_class_counts": counts_history[-1].tolist(),
            "final_class_fractions": frac_history[-1].tolist(),
            "population_ess_history": pop_ess_history,
            "switch_rate_history": switch_rates,
            "trajectory": traj_summary,
            "single_iter_skip_align_ess": single_clean,
            "model_summary": model_info,
            "selection": select_info,
            "plot_path": args.plot,
        }
        write_json_report(args.json, payload)

    return 0
