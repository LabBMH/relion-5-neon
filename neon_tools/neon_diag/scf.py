# -*- coding: utf-8 -*-
"""Clean-room GPU/CPU vectorized Baldwin & Lyumkis (2020/2021) SCF / SCF*.

Derived strictly from the published Fourier central-slice sampling formulas
(Baldwin & Lyumkis, Prog. Biophys. Mol. Biol. 2020; IUCrJ 2021 orientation
Orientation Diagnostics):

    S_j = sum_{i=1}^{N_eff} 1( |k_j . v_i| <= 1 / (2 R) )

Let p = |{S_j > 0}| / M, q = 1 - p, S_bar_+ = mean(S_j | S_j > 0), and
<S^{-1}>_+ = mean(S_j^{-1} | S_j > 0). Then:

    SCF_+    = ( S_bar_+ * <S^{-1}>_+ )^{-1}                       in (0, 1]
    SCF*     = ( S_bar_+ * <S^{-1}>_+ + (q / p) * S_bar_+ )^{-1}   in (0, 1]
    SCF*_BL  = ( S_bar_+ * <S^{-1}>_+ + (q / p) * S_bar_+ / 2 )^{-1} in (0, 1]

Using S_bar_+ (NEVER S_bar_all) guarantees SCF_+ and SCF* are strictly <= 1
for every q >= 0. 2D chunking (chunk_m=512, chunk_n=32768) caps temporary
GPU/CPU memory at <= 64 MiB even for icosahedral symmetry (|G|=60) or --scf-n 0.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._device import ComputeContext, clear_cuda_cache, run_with_cuda_fallback
from .geometry import fibonacci_hemisphere, point_group_matrices


@dataclass
class SCFResult:
    """Sampling Compensation Factor (SCF / SCF*) diagnostic output."""

    scf_star: float  # Sampling compensation factor SCF* in (0, 1] (0 if p == 0)
    scf_star_bl: float  # Baldwin & Lyumkis (2021) half-scaled q/p * S_bar_+ / 2 variant
    scf_plus: float  # Non-zero-bin SCF_+ in (0, 1]
    p_sampled: float  # Fraction of Fourier hemisphere bins with S_j > 0
    q_unsampled: float  # Fraction of Fourier hemisphere bins with S_j == 0
    mean_S_pos: float  # Mean hit count over sampled bins (S_j > 0)
    mean_inv_S_pos: float  # Mean reciprocal hit count over sampled bins
    n_particles_total: int
    n_particles_used: int
    symmetry: str
    sym_order: int
    n_views_effective: int
    fourier_radius: float
    n_eval_dirs: int
    backend_used: str
    warnings: List[str]
    eval_dirs: np.ndarray  # (M, 3)
    sampling_counts: np.ndarray  # (M,) int64

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "scf_star": float(self.scf_star),
            "scf_star_bl_half": float(self.scf_star_bl),
            "scf_plus": float(self.scf_plus),
            "p_sampled": float(self.p_sampled),
            "q_unsampled": float(self.q_unsampled),
            "mean_S_pos": float(self.mean_S_pos),
            "mean_inv_S_pos": float(self.mean_inv_S_pos),
            "n_particles_total": int(self.n_particles_total),
            "n_particles_used": int(self.n_particles_used),
            "symmetry": self.symmetry,
            "sym_order": int(self.sym_order),
            "n_views_effective": int(self.n_views_effective),
            "fourier_radius": float(self.fourier_radius),
            "n_eval_dirs": int(self.n_eval_dirs),
            "backend_used": self.backend_used,
            "warnings": list(self.warnings),
            "sampling_min": int(np.min(self.sampling_counts)) if self.sampling_counts.size else 0,
            "sampling_median": (
                float(np.median(self.sampling_counts)) if self.sampling_counts.size else 0.0
            ),
            "sampling_max": int(np.max(self.sampling_counts)) if self.sampling_counts.size else 0,
        }


def scf_metrics_from_counts(counts: np.ndarray) -> Dict[str, float]:
    """Compute q>0-safe SCF_+, SCF*, and B&L half-scaled SCF* from S_j."""
    s = np.asarray(counts, dtype=np.int64)
    M = int(s.size)
    if M == 0:
        raise ValueError("Fourier sampling count array must be non-empty.")

    pos = s > 0
    n_pos = int(np.sum(pos))
    p = float(n_pos) / float(M)
    q = 1.0 - p

    if n_pos == 0:
        return {
            "scf_plus": 0.0,
            "scf_star": 0.0,
            "scf_star_bl": 0.0,
            "p_sampled": 0.0,
            "q_unsampled": 1.0,
            "mean_S_pos": 0.0,
            "mean_inv_S_pos": float("inf"),
        }

    s_pos = s[pos].astype(np.float64)
    mean_s_pos = float(np.mean(s_pos))
    mean_inv_s_pos = float(np.mean(1.0 / s_pos))
    denom_plus = mean_s_pos * mean_inv_s_pos
    # By Cauchy-Schwarz / AM-HM, denom_plus >= 1.0; guard only against 1e-15 FP rounding
    if denom_plus < 1.0 and denom_plus > 1.0 - 1e-12:
        denom_plus = 1.0

    scf_plus = 1.0 / denom_plus
    qp_s = (q / p) * mean_s_pos if q > 0.0 else 0.0
    scf_star = 1.0 / (denom_plus + qp_s)
    scf_star_bl = 1.0 / (denom_plus + 0.5 * qp_s)

    return {
        "scf_plus": float(scf_plus),
        "scf_star": float(scf_star),
        "scf_star_bl": float(scf_star_bl),
        "p_sampled": float(p),
        "q_unsampled": float(q),
        "mean_S_pos": float(mean_s_pos),
        "mean_inv_S_pos": float(mean_inv_s_pos),
    }


def _count_slabs_torch(
    eval_dirs: np.ndarray,
    view_dirs: np.ndarray,
    slab_thresh: float,
    ctx: ComputeContext,
    chunk_m: int,
    chunk_n: int,
) -> np.ndarray:
    """2D-chunked FP32 slab counter on PyTorch GPU/CPU (<= 64 MiB temporary matrix)."""
    import torch  # type: ignore

    device = torch.device(ctx.device)
    M = eval_dirs.shape[0]
    N = view_dirs.shape[0]
    counts = np.zeros(M, dtype=np.int64)
    thresh_f32 = float(slab_thresh)

    with torch.inference_mode():
        K_all = torch.from_numpy(np.ascontiguousarray(eval_dirs, dtype=np.float32)).to(device)
        for n0 in range(0, N, chunk_n):
            n1 = min(N, n0 + chunk_n)
            V_chunk = torch.from_numpy(
                np.ascontiguousarray(view_dirs[n0:n1], dtype=np.float32)
            ).to(device)
            Vt = V_chunk.T.contiguous()
            del V_chunk

            for m0 in range(0, M, chunk_m):
                m1 = min(M, m0 + chunk_m)
                dots = torch.matmul(K_all[m0:m1], Vt)
                dots.abs_()
                hits = (dots <= thresh_f32).sum(dim=1, dtype=torch.int64)
                counts[m0:m1] += hits.cpu().numpy()
                del dots, hits
            del Vt
        del K_all

    if ctx.backend == "torch-cuda":
        clear_cuda_cache(ctx.gpu_id)
    return counts


def _count_slabs_numpy(
    eval_dirs: np.ndarray,
    view_dirs: np.ndarray,
    slab_thresh: float,
    chunk_m: int,
    chunk_n: int,
) -> np.ndarray:
    """2D-chunked FP32 slab counter using NumPy BLAS."""
    M = eval_dirs.shape[0]
    N = view_dirs.shape[0]
    K_all = np.ascontiguousarray(eval_dirs, dtype=np.float32)
    V_all = np.ascontiguousarray(view_dirs, dtype=np.float32)
    counts = np.zeros(M, dtype=np.int64)
    thresh = np.float32(slab_thresh)

    for n0 in range(0, N, chunk_n):
        Vt = np.ascontiguousarray(V_all[n0 : min(N, n0 + chunk_n)].T)
        for m0 in range(0, M, chunk_m):
            m1 = min(M, m0 + chunk_m)
            dots = np.abs(K_all[m0:m1] @ Vt)
            counts[m0:m1] += np.sum(dots <= thresh, axis=1, dtype=np.int64)
    return counts


def compute_scf(
    viewing_dirs: np.ndarray,
    ctx: ComputeContext,
    symmetry: str = "C1",
    scf_n: int = 10000,
    fourier_radius: float = 23.0,
    n_eval_dirs: int = 0,
    seed: int = 42,
    chunk_m: int = 512,
    chunk_n: int = 32768,
) -> SCFResult:
    """Compute Baldwin & Lyumkis SCF / SCF* with exact symmetry expansion & 2D chunking.

    Parameters
    ----------
    viewing_dirs:
        Unit viewing directions ``(N, 3)``.
    ctx:
        Compute context (GPU/CPU).
    symmetry:
        RELION point group string (e.g., ``C1``, ``D2``, ``T``, ``O``, ``I2``).
    scf_n:
        Canonical particle subsample size (default ``10000``). Pass ``0`` to use
        all particles (a warning is emitted if ``q > 0`` since ``S_bar_+`` scales
        with ``N_sub``).
    fourier_radius:
        Fourier shell radius ``R`` defining slab half-width ``1 / (2 * R)``
        (default ``23.0``, standard Fourier-radius cutoff for SCF* diagnostics).
    n_eval_dirs:
        Number of Fibonacci hemisphere evaluation points ``M``. If ``<= 0``,
        uses ``max(2048, int(round(2 * pi * R^2)))``.
    seed:
        Deterministic RNG seed for subsampling.
    chunk_m, chunk_n:
        2D chunk sizes keeping peak memory <= 64 MiB.
    """
    vecs = np.asarray(viewing_dirs, dtype=np.float64)
    if vecs.ndim != 2 or vecs.shape[1] != 3 or vecs.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 3) viewing vectors, got shape {vecs.shape}.")
    if fourier_radius <= 0.5:
        raise ValueError(f"fourier_radius must be > 0.5, got {fourier_radius}.")

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms > 0.0, norms, 1.0)

    n_total = int(vecs.shape[0])
    warnings_list: List[str] = []

    if scf_n > 0 and n_total > scf_n:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(n_total, size=int(scf_n), replace=False)
        idx.sort()
        vecs_sub = vecs[idx]
    else:
        vecs_sub = vecs
    n_used = int(vecs_sub.shape[0])

    # Expand viewing directions by point-group symmetry G
    sym_str = symmetry.strip().upper() or "C1"
    G = point_group_matrices(sym_str)
    sym_order = int(G.shape[0])
    if sym_order == 1:
        v_eff = np.ascontiguousarray(vecs_sub, dtype=np.float32)
    else:
        # (sym_order, N_used, 3) -> (sym_order * N_used, 3) in FP32 to cut host RAM ~3x
        v_eff = np.einsum(
            "kij,nj->kni",
            G.astype(np.float32, copy=False),
            vecs_sub.astype(np.float32, copy=False),
        ).reshape(sym_order * n_used, 3)
    n_eff = int(v_eff.shape[0])

    M = (
        int(n_eval_dirs)
        if n_eval_dirs > 0
        else max(2048, int(round(2.0 * math.pi * (fourier_radius ** 2))))
    )
    eval_dirs = fibonacci_hemisphere(M)
    slab_thresh = 1.0 / (2.0 * float(fourier_radius))

    backend_used = ctx.backend

    def _run_counts(run_ctx: ComputeContext) -> np.ndarray:
        nonlocal backend_used
        backend_used = run_ctx.backend
        if run_ctx.has_torch:
            return _count_slabs_torch(
                eval_dirs=eval_dirs,
                view_dirs=v_eff,
                slab_thresh=slab_thresh,
                ctx=run_ctx,
                chunk_m=chunk_m,
                chunk_n=chunk_n,
            )
        return _count_slabs_numpy(
            eval_dirs=eval_dirs,
            view_dirs=v_eff,
            slab_thresh=slab_thresh,
            chunk_m=chunk_m,
            chunk_n=chunk_n,
        )

    counts = run_with_cuda_fallback(ctx, _run_counts, label="SCF slab counting")
    metrics = scf_metrics_from_counts(counts)

    if scf_n <= 0 and metrics["q_unsampled"] > 0.0:
        msg = (
            f"--scf-n 0 (all {n_total} particles) used with q={metrics['q_unsampled']:.4f} > 0: "
            "note that SCF* depends on N_sub via S_bar_+ when unsampled Fourier bins exist "
            "(use canonical --scf-n 10000 for cross-dataset comparisons)."
        )
        warnings_list.append(msg)
        print(f"[neon_diag] WARNING: {msg}", file=sys.stderr)

    return SCFResult(
        scf_star=metrics["scf_star"],
        scf_star_bl=metrics["scf_star_bl"],
        scf_plus=metrics["scf_plus"],
        p_sampled=metrics["p_sampled"],
        q_unsampled=metrics["q_unsampled"],
        mean_S_pos=metrics["mean_S_pos"],
        mean_inv_S_pos=metrics["mean_inv_S_pos"],
        n_particles_total=n_total,
        n_particles_used=n_used,
        symmetry=sym_str,
        sym_order=sym_order,
        n_views_effective=n_eff,
        fourier_radius=float(fourier_radius),
        n_eval_dirs=M,
        backend_used=backend_used,
        warnings=warnings_list,
        eval_dirs=eval_dirs,
        sampling_counts=counts,
    )


def simulate_stage_tilt(
    viewing_dirs: np.ndarray,
    tilt_deg: float,
    seed: int = 42,
) -> np.ndarray:
    """Simulate a microscope stage tilt of ``tilt_deg`` with random in-plane azimuths.

    Rotates each viewing direction ``v_i`` on S^2 by ``tilt_deg`` along a
    uniformly random tangent direction orthogonal to ``v_i``.
    """
    v = np.asarray(viewing_dirs, dtype=np.float64)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / np.where(norms > 0.0, norms, 1.0)
    if abs(tilt_deg) < 1e-12:
        return v.copy()

    # Construct an orthonormal tangent frame (e1, e2) orthogonal to each v_i
    ref = np.where(
        np.abs(v[:, 2:3]) < 0.9,
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0]]),
    )
    e1 = np.cross(v, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(v, e1)

    rng = np.random.default_rng(int(seed))
    gamma = rng.uniform(0.0, 2.0 * math.pi, size=v.shape[0])
    alpha = math.radians(float(tilt_deg))
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    v_tilted = (
        ca * v
        + sa * (np.cos(gamma)[:, None] * e1 + np.sin(gamma)[:, None] * e2)
    )
    v_tilted /= np.linalg.norm(v_tilted, axis=1, keepdims=True)
    return v_tilted


def run_tilt_simulation(
    viewing_dirs: np.ndarray,
    tilt_angles_deg: Sequence[float],
    ctx: ComputeContext,
    symmetry: str = "C1",
    scf_n: int = 10000,
    fourier_radius: float = 23.0,
    n_eval_dirs: int = 0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Evaluate SCF* for pure stage tilt and 50/50 untitled+tilted collection strategies."""
    vecs = np.asarray(viewing_dirs, dtype=np.float64)
    n_total = vecs.shape[0]
    rng = np.random.default_rng(int(seed))
    if scf_n > 0 and n_total > scf_n:
        idx = rng.choice(n_total, size=int(scf_n), replace=False)
        idx.sort()
        base = vecs[idx]
    else:
        base = vecs

    rows: List[Dict[str, Any]] = []
    for k, ang in enumerate(tilt_angles_deg):
        ang_f = float(ang)
        tilted = simulate_stage_tilt(base, ang_f, seed=seed + 101 * (k + 1))
        res_pure = compute_scf(
            tilted,
            ctx=ctx,
            symmetry=symmetry,
            scf_n=0 if scf_n <= 0 else base.shape[0],
            fourier_radius=fourier_radius,
            n_eval_dirs=n_eval_dirs,
            seed=seed,
        )
        # 50% 0-deg + 50% tilted (same total N_sub so S_bar_+ is directly comparable!)
        if abs(ang_f) < 1e-12:
            res_mix = res_pure
        else:
            # Interleaved 50/50 split avoids micrograph/optics-group ordering bias from idx.sort()
            mix = np.concatenate([base[::2], tilted[1::2]], axis=0)
            res_mix = compute_scf(
                mix,
                ctx=ctx,
                symmetry=symmetry,
                scf_n=0 if scf_n <= 0 else mix.shape[0],
                fourier_radius=fourier_radius,
                n_eval_dirs=n_eval_dirs,
                seed=seed,
            )
        rows.append(
            {
                "tilt_deg": ang_f,
                "pure_tilt_scf_star": float(res_pure.scf_star),
                "pure_tilt_q": float(res_pure.q_unsampled),
                "mix_50_50_scf_star": float(res_mix.scf_star),
                "mix_50_50_q": float(res_mix.q_unsampled),
            }
        )
    return rows
