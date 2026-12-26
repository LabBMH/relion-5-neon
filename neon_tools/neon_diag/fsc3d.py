# -*- coding: utf-8 -*-
"""Slice-streamed GPU/CPU 3DFSC, global FSC, cFAR, tFAR & Wadell Sphericity.

100% clean-room GPL-2.0-or-later implementation derived from published formulas and
community diagnostic conventions:
- Conical 3DFSC & Wadell Sphericity (Tan et al., Nature Methods 2017;
  Wadell, J. Geol. 1935)
- Conical FSC Area Ratio (cFAR) & Toroidal FSC Area Ratio / Relative Signal
  (tFAR), conceptually inspired by Peretroukhin, McLean & Punjani (2026,
  bioRxiv, https://doi.org/10.64898/2026.08.11.744264) and CryoSPARC
  Orientation Diagnostics (Structura Biotechnology Inc.)

Memory & performance invariants:
- Sequential ``rfftn``: copies read-only ``mrcfile`` mmap to writable FP32,
  deletes ``vol1`` BEFORE moving ``vol2`` to GPU (<= 2.2 GB VRAM at 512^3),
  wrapped in ``torch.inference_mode()`` with automatic CUDA->CPU OOM fallback.
- Exact Friedel half-space deduplication (both ``kx == 0`` and even
  ``kx == N/2`` conjugate planes; DC ``r == 0`` excluded from directional counts).
- Uniform-in-theta pre-binning ``(n_theta=48, n_phi=96)`` streamed in
  ``chunk_z=32`` Z-slices using FP32 ``torch.bincount`` per chunk upcast to
  FP64 across chunks, followed by FP64 BLAS cone/torus matmuls.
- Memory-safe Wadell Sphericity: frees ``F1, F2`` first, streams centered
  ``(N-1)^3`` volume into a single pre-allocated FP32 ``(N-1+20)^3`` buffer
  (~0.6 GB at 512^3), applies in-place FP32 Gaussian blur (sigma=1), computes
  exact closed-mesh divergence volume with ``skimage.measure.marching_cubes``
  (and falls back to exact spherical-surface metric integration if ``skimage``
  is unavailable).

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import mrcfile
import numpy as np
from scipy.ndimage import gaussian_filter

from ._device import ComputeContext, clear_cuda_cache, run_with_cuda_fallback
from .geometry import fibonacci_hemisphere


@dataclass
class FSC3DResult:
    """Complete directional and global FSC diagnostics for a half-map pair."""

    box_size: int
    apix: float
    fsc_cutoff: float
    sphericity_threshold: float
    cone_angle_deg: float
    num_dirs: int
    grid_ntheta: int
    grid_nphi: int
    highpass_angst: float
    backend_used: str

    # 1D spectral arrays (length r_max + 1, shells 0..N//2)
    shells: np.ndarray
    freqs_inv_angst: np.ndarray
    global_fsc: np.ndarray
    global_counts: np.ndarray
    global_res_0143: float
    global_res_0143_discrete: float
    global_res_0500: float

    # Directional hemisphere arrays (K directions)
    directions: np.ndarray  # (K, 3) upper-hemisphere Fibonacci unit vectors
    cfsc: np.ndarray  # (n_shells, K)
    tfsc: np.ndarray  # (n_shells, K)
    dir_res_interp: np.ndarray  # (K,) Angstrom
    dir_res_discrete: np.ndarray  # (K,) Angstrom
    cfsc_wauc: np.ndarray  # (K,)
    tfsc_wauc: np.ndarray  # (K,)
    relative_signal: np.ndarray  # (K,) in [0, 1]

    # Scalar anisotropy summary metrics
    cfar: float
    tfar: float
    sphericity: Optional[float]
    sphericity_method: str
    sphericity_volume: Optional[float]
    sphericity_area: Optional[float]

    # Summary statistics dictionaries
    dir_res_stats_interp: Dict[str, float]
    dir_res_stats_discrete: Dict[str, float]
    rel_signal_stats: Dict[str, float]
    mrc_out_path: Optional[str] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary (excluding large 2D arrays)."""
        return {
            "box_size": int(self.box_size),
            "apix": float(self.apix),
            "fsc_cutoff": float(self.fsc_cutoff),
            "sphericity_threshold": float(self.sphericity_threshold),
            "cone_angle_deg": float(self.cone_angle_deg),
            "num_dirs": int(self.num_dirs),
            "grid_ntheta": int(self.grid_ntheta),
            "grid_nphi": int(self.grid_nphi),
            "highpass_angst": float(self.highpass_angst),
            "backend_used": self.backend_used,
            "global_res_0143_A": float(self.global_res_0143),
            "global_res_0143_discrete_A": float(self.global_res_0143_discrete),
            "global_res_0500_A": float(self.global_res_0500),
            "cfar": float(self.cfar),
            "tfar": float(self.tfar),
            "sphericity": None if self.sphericity is None else float(self.sphericity),
            "sphericity_method": self.sphericity_method,
            "sphericity_volume_vox3": (
                None if self.sphericity_volume is None else float(self.sphericity_volume)
            ),
            "sphericity_area_vox2": (
                None if self.sphericity_area is None else float(self.sphericity_area)
            ),
            "directional_res_interp_A": self.dir_res_stats_interp,
            "directional_res_discrete_A": self.dir_res_stats_discrete,
            "relative_signal": self.rel_signal_stats,
            "cfsc_wauc_min": float(np.min(self.cfsc_wauc)),
            "cfsc_wauc_median": float(np.median(self.cfsc_wauc)),
            "cfsc_wauc_max": float(np.max(self.cfsc_wauc)),
            "tfsc_wauc_min": float(np.min(self.tfsc_wauc)),
            "tfsc_wauc_median": float(np.median(self.tfsc_wauc)),
            "tfsc_wauc_max": float(np.max(self.tfsc_wauc)),
            "mrc_out_path": self.mrc_out_path,
        }


def _load_mrc_writable_fp32(path: str) -> Tuple[np.ndarray, float]:
    """Read an MRC volume into a single writable contiguous FP32 array + voxel size.

    For uncompressed little-endian IEEE float32 MRC files (mode 2, standard in
    RELION/CryoSPARC), streams directly into one writable buffer via ``np.fromfile``
    to avoid holding a duplicate 512 MiB read-only copy during load at 512^3.
    Falls back to ``mrcfile.open`` for FP16, big-endian, or compressed files.
    """
    is_compressed = path.lower().endswith((".gz", ".bz2", ".xz"))
    if not is_compressed:
        try:
            with mrcfile.open(path, mode="r", header_only=True, permissive=True) as mrc:
                mode = int(mrc.header.mode)
                nx, ny, nz = int(mrc.header.nx), int(mrc.header.ny), int(mrc.header.nz)
                nsymbt = int(mrc.header.nsymbt)
                machst0 = int(mrc.header.machst[0])
                try:
                    vx = float(mrc.voxel_size.x)
                except Exception:
                    vx = 0.0
            # mode 2 = float32; machst[0] == 0x44 (68) or 0x00 indicates little-endian IEEE
            if mode == 2 and machst0 in (68, 0) and nx > 0 and ny > 0 and nz > 0:
                if not (nx == ny == nz):
                    raise ValueError(
                        f"Expected cubic MRC volume in '{path}', got shape {(nz, ny, nx)}."
                    )
                count = nx * ny * nz
                with open(path, "rb") as fh:
                    fh.seek(1024 + nsymbt)
                    raw = np.fromfile(fh, dtype="<f4", count=count)
                if raw.size == count:
                    vol = raw.astype(np.float32, copy=False).reshape((nz, ny, nx))
                    if not np.isfinite(vol).all():
                        raise ValueError(f"Non-finite voxel(s) (NaN/Inf) detected in MRC volume '{path}'.")
                    return vol, vx
        except ValueError:
            raise
        except Exception:
            pass

    with mrcfile.open(path, mode="r", permissive=True) as mrc:
        vol = np.array(mrc.data, dtype=np.float32, copy=True)
        try:
            vx = float(mrc.voxel_size.x)
        except Exception:
            vx = 0.0
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D MRC volume in '{path}', got shape {vol.shape}.")
    if not (vol.shape[0] == vol.shape[1] == vol.shape[2]):
        raise ValueError(f"Expected cubic MRC volume in '{path}', got shape {vol.shape}.")
    if not np.isfinite(vol).all():
        raise ValueError(f"Non-finite voxel(s) (NaN/Inf) detected in MRC volume '{path}'.")
    return vol, vx


def _rescale_in_place_fp32(vol: np.ndarray, label: str) -> None:
    """Scale FP32 volume in-place by 1/max|vol| with zero extra full-volume copies."""
    # Compute max(|vol|) per Z-slice to avoid allocating a full |vol| array
    max_val = 0.0
    for iz in range(vol.shape[0]):
        s = vol[iz]
        if not np.isfinite(s).all():
            raise ValueError(f"Non-finite voxel(s) (NaN/Inf) detected in volume '{label}'.")
        v_min = float(s.min())
        v_max = float(s.max())
        m = max(-v_min, v_max)
        if m > max_val:
            max_val = m
    if max_val <= 0.0 or not math.isfinite(max_val):
        raise ValueError(f"Volume '{label}' is identically zero or non-finite (after masking).")
    vol *= np.float32(1.0 / max_val)


def _bin_fourier_grid_torch(
    half1_path: str,
    half2_path: str,
    mask_path: Optional[str],
    ctx: ComputeContext,
    n_theta: int,
    n_phi: int,
    chunk_z: int,
) -> Tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sequential FP32 rfftn + Z-chunked FP32 bincount upcast to FP64 on PyTorch."""
    import torch  # type: ignore

    device = torch.device(ctx.device)
    mask_arr: Optional[np.ndarray] = None
    if mask_path is not None:
        mask_arr, _ = _load_mrc_writable_fp32(mask_path)

    with torch.inference_mode():
        # --- Volume 1: load -> mask -> normalize -> move to device -> rfftn -> free vol1 ---
        vol1, apix1 = _load_mrc_writable_fp32(half1_path)
        N = int(vol1.shape[0])
        if mask_arr is not None:
            if mask_arr.shape != vol1.shape:
                raise ValueError(f"Mask shape {mask_arr.shape} != half1 shape {vol1.shape}.")
            vol1 *= mask_arr
        _rescale_in_place_fp32(vol1, half1_path)
        v1_t = torch.from_numpy(vol1).to(device=device, non_blocking=False)
        del vol1
        F1 = torch.fft.rfftn(v1_t)
        del v1_t

        # --- Volume 2: load -> mask -> normalize -> move to device -> rfftn -> free vol2 ---
        vol2, apix2 = _load_mrc_writable_fp32(half2_path)
        if vol2.shape != (N, N, N):
            raise ValueError(f"Half-map shapes differ: {(N, N, N)} vs {vol2.shape}.")
        if mask_arr is not None:
            vol2 *= mask_arr
            del mask_arr
        _rescale_in_place_fp32(vol2, half2_path)
        v2_t = torch.from_numpy(vol2).to(device=device, non_blocking=False)
        del vol2
        F2 = torch.fft.rfftn(v2_t)
        del v2_t

        r_max = N // 2
        n_shells = r_max + 1
        n_ang = n_theta * n_phi
        total_bins = n_shells * n_ang
        is_even = (N % 2) == 0
        half_n = N // 2

        # FP64 accumulators across Z-chunks
        G_num = torch.zeros(total_bins, dtype=torch.float64, device=device)
        G_d1 = torch.zeros(total_bins, dtype=torch.float64, device=device)
        G_d2 = torch.zeros(total_bins, dtype=torch.float64, device=device)
        G_cnt = torch.zeros(total_bins, dtype=torch.float64, device=device)

        # Integer Fourier coordinates along each axis
        kz_1d = torch.round(torch.fft.fftfreq(N, device=device) * N).to(torch.int32)
        ky_1d = torch.round(torch.fft.fftfreq(N, device=device) * N).to(torch.int32)
        kx_1d = torch.arange(0, r_max + 1, dtype=torch.int32, device=device)

        ky_2d = ky_1d[:, None]  # (N, 1)
        kx_2d = kx_1d[None, :]  # (1, N//2+1)
        ky2_kx2 = (ky_2d.to(torch.float32) ** 2) + (kx_2d.to(torch.float32) ** 2)

        inv_half_pi = float(n_theta) / (0.5 * math.pi)
        inv_two_pi = float(n_phi) / (2.0 * math.pi)
        two_pi = 2.0 * math.pi

        for z0 in range(0, N, chunk_z):
            z1 = min(N, z0 + chunk_z)
            kz_c = kz_1d[z0:z1, None, None]  # (dz, 1, 1)
            r_f = torch.sqrt(ky2_kx2[None, :, :] + (kz_c.to(torch.float32) ** 2))
            r_idx = torch.floor(r_f + 0.5).to(torch.int64)

            # Exact Friedel half-space deduplication:
            # Keep 0 < kx < N/2, and canonical half-plane (ky > 0) | ((ky == 0) & (kz > 0))
            # on kx == 0 (and kx == N/2 when N is even). Exclude DC (r_idx == 0).
            canon_plane = (ky_2d[None, :, :] > 0) | ((ky_2d[None, :, :] == 0) & (kz_c > 0))
            if is_even:
                half_ok = ((kx_2d[None, :, :] > 0) & (kx_2d[None, :, :] < half_n)) | (
                    ((kx_2d[None, :, :] == 0) | (kx_2d[None, :, :] == half_n)) & canon_plane
                )
            else:
                half_ok = (kx_2d[None, :, :] > 0) | ((kx_2d[None, :, :] == 0) & canon_plane)

            valid = half_ok & (r_idx >= 1) & (r_idx <= r_max)
            nz = torch.nonzero(valid, as_tuple=True)
            if nz[0].numel() == 0:
                continue

            iz_v, iy_v, ix_v = nz
            kx_v = kx_1d[ix_v].to(torch.float32)
            ky_v = ky_1d[iy_v].to(torch.float32)
            kz_v = kz_1d[z0 + iz_v].to(torch.float32)
            r_fv = r_f[iz_v, iy_v, ix_v]
            r_iv = r_idx[iz_v, iy_v, ix_v]

            # Map uniquely onto upper hemisphere S^2_+ (kz >= 0)
            flip = (kz_v < 0.0) | ((kz_v == 0.0) & (ky_v < 0.0)) | (
                (kz_v == 0.0) & (ky_v == 0.0) & (kx_v < 0.0)
            )
            inv_r = 1.0 / r_fv
            ux = torch.where(flip, -kx_v, kx_v) * inv_r
            uy = torch.where(flip, -ky_v, ky_v) * inv_r
            uz = torch.clamp(torch.where(flip, -kz_v, kz_v) * inv_r, 0.0, 1.0)

            theta = torch.acos(uz)
            phi = torch.atan2(uy, ux)
            phi = torch.where(phi < 0.0, phi + two_pi, phi)

            it = torch.clamp(torch.floor(theta * inv_half_pi).to(torch.int64), 0, n_theta - 1)
            ip = torch.clamp(torch.floor(phi * inv_two_pi).to(torch.int64), 0, n_phi - 1)
            flat_idx = r_iv * n_ang + (it * n_phi + ip)

            f1_v = F1[z0:z1][iz_v, iy_v, ix_v]
            f2_v = F2[z0:z1][iz_v, iy_v, ix_v]

            # FP32 bincount per chunk (fast on Turing sm_75+), upcast to FP64 across chunks
            w_num = f1_v.real * f2_v.real + f1_v.imag * f2_v.imag
            w_d1 = f1_v.real * f1_v.real + f1_v.imag * f1_v.imag
            w_d2 = f2_v.real * f2_v.real + f2_v.imag * f2_v.imag

            G_num += torch.bincount(flat_idx, weights=w_num, minlength=total_bins).to(torch.float64)
            G_d1 += torch.bincount(flat_idx, weights=w_d1, minlength=total_bins).to(torch.float64)
            G_d2 += torch.bincount(flat_idx, weights=w_d2, minlength=total_bins).to(torch.float64)
            G_cnt += torch.bincount(flat_idx, minlength=total_bins).to(torch.float64)

        # Immediately release FFT volumes & GPU cache before returning to CPU
        del F1, F2
        G_num_np = G_num.cpu().numpy().reshape(n_shells, n_ang)
        G_d1_np = G_d1.cpu().numpy().reshape(n_shells, n_ang)
        G_d2_np = G_d2.cpu().numpy().reshape(n_shells, n_ang)
        G_cnt_np = G_cnt.cpu().numpy().reshape(n_shells, n_ang)
        del G_num, G_d1, G_d2, G_cnt

    if ctx.backend == "torch-cuda":
        clear_cuda_cache(ctx.gpu_id)

    apix_hdr = apix1 if apix1 > 0.0 else apix2
    return N, apix_hdr, G_num_np, G_d1_np, G_d2_np, G_cnt_np


def _bin_fourier_grid_numpy(
    half1_path: str,
    half2_path: str,
    mask_path: Optional[str],
    n_theta: int,
    n_phi: int,
    chunk_z: int,
) -> Tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy/SciPy fallback for sequential rfftn + Z-chunked uniform-in-theta binning."""
    from scipy.fft import rfftn as sp_rfftn

    mask_arr: Optional[np.ndarray] = None
    if mask_path is not None:
        mask_arr, _ = _load_mrc_writable_fp32(mask_path)

    vol1, apix1 = _load_mrc_writable_fp32(half1_path)
    N = int(vol1.shape[0])
    if mask_arr is not None:
        if mask_arr.shape != vol1.shape:
            raise ValueError(f"Mask shape {mask_arr.shape} != half1 shape {vol1.shape}.")
        vol1 *= mask_arr
    _rescale_in_place_fp32(vol1, half1_path)
    F1 = sp_rfftn(vol1, overwrite_x=True)
    del vol1

    vol2, apix2 = _load_mrc_writable_fp32(half2_path)
    if vol2.shape != (N, N, N):
        raise ValueError(f"Half-map shapes differ: {(N, N, N)} vs {vol2.shape}.")
    if mask_arr is not None:
        vol2 *= mask_arr
        del mask_arr
    _rescale_in_place_fp32(vol2, half2_path)
    F2 = sp_rfftn(vol2, overwrite_x=True)
    del vol2

    r_max = N // 2
    n_shells = r_max + 1
    n_ang = n_theta * n_phi
    total_bins = n_shells * n_ang
    is_even = (N % 2) == 0
    half_n = N // 2

    G_num = np.zeros(total_bins, dtype=np.float64)
    G_d1 = np.zeros(total_bins, dtype=np.float64)
    G_d2 = np.zeros(total_bins, dtype=np.float64)
    G_cnt = np.zeros(total_bins, dtype=np.float64)

    kz_1d = np.round(np.fft.fftfreq(N) * N).astype(np.int32)
    ky_1d = np.round(np.fft.fftfreq(N) * N).astype(np.int32)
    kx_1d = np.arange(0, r_max + 1, dtype=np.int32)

    ky_2d = ky_1d[:, None]
    kx_2d = kx_1d[None, :]
    ky2_kx2 = (ky_2d.astype(np.float32) ** 2) + (kx_2d.astype(np.float32) ** 2)

    inv_half_pi = float(n_theta) / (0.5 * math.pi)
    inv_two_pi = float(n_phi) / (2.0 * math.pi)
    two_pi = 2.0 * math.pi

    for z0 in range(0, N, chunk_z):
        z1 = min(N, z0 + chunk_z)
        kz_c = kz_1d[z0:z1, None, None]
        r_f = np.sqrt(ky2_kx2[None, :, :] + (kz_c.astype(np.float32) ** 2))
        r_idx = np.floor(r_f + 0.5).astype(np.int64)

        canon_plane = (ky_2d[None, :, :] > 0) | ((ky_2d[None, :, :] == 0) & (kz_c > 0))
        if is_even:
            half_ok = ((kx_2d[None, :, :] > 0) & (kx_2d[None, :, :] < half_n)) | (
                ((kx_2d[None, :, :] == 0) | (kx_2d[None, :, :] == half_n)) & canon_plane
            )
        else:
            half_ok = (kx_2d[None, :, :] > 0) | ((kx_2d[None, :, :] == 0) & canon_plane)

        valid = half_ok & (r_idx >= 1) & (r_idx <= r_max)
        iz_v, iy_v, ix_v = np.nonzero(valid)
        if iz_v.size == 0:
            continue

        kx_v = kx_1d[ix_v].astype(np.float32)
        ky_v = ky_1d[iy_v].astype(np.float32)
        kz_v = kz_1d[z0 + iz_v].astype(np.float32)
        r_fv = r_f[iz_v, iy_v, ix_v]
        r_iv = r_idx[iz_v, iy_v, ix_v]

        flip = (kz_v < 0.0) | ((kz_v == 0.0) & (ky_v < 0.0)) | (
            (kz_v == 0.0) & (ky_v == 0.0) & (kx_v < 0.0)
        )
        inv_r = 1.0 / r_fv
        ux = np.where(flip, -kx_v, kx_v) * inv_r
        uy = np.where(flip, -ky_v, ky_v) * inv_r
        uz = np.clip(np.where(flip, -kz_v, kz_v) * inv_r, 0.0, 1.0)

        theta = np.arccos(uz)
        phi = np.arctan2(uy, ux)
        phi = np.where(phi < 0.0, phi + two_pi, phi)

        it = np.clip(np.floor(theta * inv_half_pi).astype(np.int64), 0, n_theta - 1)
        ip = np.clip(np.floor(phi * inv_two_pi).astype(np.int64), 0, n_phi - 1)
        flat_idx = r_iv * n_ang + (it * n_phi + ip)

        f1_v = F1[z0:z1][iz_v, iy_v, ix_v]
        f2_v = F2[z0:z1][iz_v, iy_v, ix_v]

        w_num = (f1_v.real * f2_v.real + f1_v.imag * f2_v.imag).astype(np.float64)
        w_d1 = (f1_v.real * f1_v.real + f1_v.imag * f1_v.imag).astype(np.float64)
        w_d2 = (f2_v.real * f2_v.real + f2_v.imag * f2_v.imag).astype(np.float64)

        G_num += np.bincount(flat_idx, weights=w_num, minlength=total_bins)
        G_d1 += np.bincount(flat_idx, weights=w_d1, minlength=total_bins)
        G_d2 += np.bincount(flat_idx, weights=w_d2, minlength=total_bins)
        G_cnt += np.bincount(flat_idx, minlength=total_bins)

    del F1, F2
    apix_hdr = apix1 if apix1 > 0.0 else apix2
    return (
        N,
        apix_hdr,
        G_num.reshape(n_shells, n_ang),
        G_d1.reshape(n_shells, n_ang),
        G_d2.reshape(n_shells, n_ang),
        G_cnt.reshape(n_shells, n_ang),
    )


def _angular_bin_centers(n_theta: int, n_phi: int) -> np.ndarray:
    """Return ``(n_theta * n_phi, 3)`` unit vectors for uniform-in-theta hemisphere bins."""
    theta_c = (np.arange(n_theta, dtype=np.float64) + 0.5) * (0.5 * math.pi / n_theta)
    phi_c = (np.arange(n_phi, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_phi)
    tt, pp = np.meshgrid(theta_c, phi_c, indexing="ij")
    st = np.sin(tt)
    g = np.stack((st * np.cos(pp), st * np.sin(pp), np.cos(tt)), axis=-1)
    return g.reshape(n_theta * n_phi, 3)


def _first_cutoff_shell(
    fsc_curves: np.ndarray,
    cutoff: float,
    r_start: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find first shell <= cutoff (discrete and linearly interpolated) per curve.

    Parameters
    ----------
    fsc_curves:
        Shape ``(n_shells, K)`` (or 1D ``(n_shells,)``).
    cutoff:
        FSC threshold (e.g., 0.143 or 0.5).
    r_start:
        First shell index to check (>= 1).

    Returns
    -------
    ``(r_discrete, r_interp)`` of shape ``(K,)`` (or scalars if 1D input).
    ``r_discrete`` equals ``n_shells`` if a curve never drops to ``<= cutoff``.
    """
    is_1d = fsc_curves.ndim == 1
    curves = fsc_curves[:, None] if is_1d else fsc_curves
    n_shells, K = curves.shape
    r0 = max(1, min(int(r_start), n_shells - 1))

    below = curves[r0:, :] <= cutoff
    has_drop = np.any(below, axis=0)
    first_rel = np.argmax(below, axis=0)  # 0 when no True
    r_disc = np.where(has_drop, r0 + first_rel, n_shells)

    r_interp = np.full(K, float(n_shells - 1), dtype=np.float64)
    for k in range(K):
        rc = int(r_disc[k])
        if rc >= n_shells:
            r_interp[k] = float(n_shells - 1)
        elif rc <= 1:
            r_interp[k] = 1.0
        else:
            y0 = float(curves[rc - 1, k])
            y1 = float(curves[rc, k])
            if y0 > cutoff and y0 > y1:
                frac = (y0 - cutoff) / (y0 - y1)
                r_interp[k] = (rc - 1) + max(0.0, min(1.0, frac))
            else:
                r_interp[k] = float(rc)

    if is_1d:
        return int(r_disc[0]), float(r_interp[0])  # type: ignore[return-value]
    return r_disc, r_interp


def _compute_wauc(fsc_curves: np.ndarray, cutoff: float, r_start: int = 1) -> np.ndarray:
    """Compute volume-weighted directional FSC area-under-curve per direction.

    wAuC(u) = sum_{r=0}^{r_c(u)-1} 4*pi*r^2 * max(FSC(u, r), 0)
    where r_c(u) is the first shell >= r_start with FSC(u, r) <= cutoff.
    """
    n_shells, K = fsc_curves.shape
    r_disc, _ = _first_cutoff_shell(fsc_curves, cutoff, r_start=r_start)
    shells = np.arange(n_shells, dtype=np.float64)
    weights = 4.0 * math.pi * (shells ** 2)  # (n_shells,)
    pos_fsc = np.maximum(fsc_curves, 0.0)
    in_range = shells[:, None] < r_disc[None, :]
    return np.sum(weights[:, None] * pos_fsc * in_range, axis=0)


def _compute_sphericity_marching_cubes(
    box_size: int,
    r_cut_ang: np.ndarray,
    n_theta: int,
    n_phi: int,
    chunk_z: int = 16,
) -> Tuple[float, float, float]:
    """Memory-safe Wadell Sphericity via Z-chunked FP32 buffer + marching cubes.

    Streams the centered ``(M, M, M)`` (``M = N - 1`` if N even, else N)
    monotonically thresholded volume into a pre-allocated FP32 ``(M + 20)^3``
    buffer (~0.6 GB at 512^3), applies an in-place FP32 Gaussian blur (sigma=1),
    extracts the 0.5 isosurface with ``skimage.measure.marching_cubes``,
    and computes exact closed-mesh divergence volume and surface area.
    """
    from skimage.measure import marching_cubes  # type: ignore

    N = box_size
    r_max = float(N // 2)
    M = N - 1 if (N % 2 == 0) else N
    center = M // 2
    pad = 10
    P = M + 2 * pad

    buf = np.zeros((P, P, P), dtype=np.float32)
    r_cut_f32 = np.asarray(r_cut_ang, dtype=np.float32)

    coords_1d = (np.arange(M, dtype=np.float32) - np.float32(center))
    ky_2d = coords_1d[:, None]
    kx_2d = coords_1d[None, :]
    ky2_kx2 = (ky_2d ** 2) + (kx_2d ** 2)

    inv_half_pi = np.float32(float(n_theta) / (0.5 * math.pi))
    inv_two_pi = np.float32(float(n_phi) / (2.0 * math.pi))
    two_pi = np.float32(2.0 * math.pi)
    r_max_f32 = np.float32(r_max)

    for z0 in range(0, M, chunk_z):
        z1 = min(M, z0 + chunk_z)
        kz_c = coords_1d[z0:z1, None, None]  # (dz, 1, 1)
        r_f = np.sqrt(ky2_kx2[None, :, :] + (kz_c ** 2))

        out_slice = buf[pad + z0 : pad + z1, pad : pad + M, pad : pad + M]
        origin_mask = r_f == 0.0
        if np.any(origin_mask):
            out_slice[origin_mask] = 1.0

        valid = (r_f > 0.0) & (r_f <= r_max_f32)
        iz_v, iy_v, ix_v = np.nonzero(valid)
        if iz_v.size == 0:
            continue

        kx_v = coords_1d[ix_v]
        ky_v = coords_1d[iy_v]
        kz_v = coords_1d[z0 + iz_v]
        r_fv = r_f[iz_v, iy_v, ix_v]
        inv_r = np.float32(1.0) / r_fv

        flip = (kz_v < 0.0) | ((kz_v == 0.0) & (ky_v < 0.0)) | (
            (kz_v == 0.0) & (ky_v == 0.0) & (kx_v < 0.0)
        )
        ux = np.where(flip, -kx_v, kx_v) * inv_r
        uy = np.where(flip, -ky_v, ky_v) * inv_r
        uz = np.clip(np.where(flip, -kz_v, kz_v) * inv_r, np.float32(0.0), np.float32(1.0))

        theta = np.arccos(uz)
        phi = np.arctan2(uy, ux)
        phi = np.where(phi < 0.0, phi + two_pi, phi)

        it = np.clip(np.floor(theta * inv_half_pi).astype(np.int32), 0, n_theta - 1)
        ip = np.clip(np.floor(phi * inv_two_pi).astype(np.int32), 0, n_phi - 1)
        ang_idx = it * n_phi + ip

        out_slice[iz_v, iy_v, ix_v] = (r_fv <= r_cut_f32[ang_idx]).astype(np.float32)

    # In-place FP32 separable Gaussian smoothing (sigma=1.0), zero extra 3D copy
    gaussian_filter(buf, sigma=1.0, output=buf, mode="constant", cval=0.0)

    bmax = float(buf.max())
    bmin = float(buf.min())
    if not (bmin < 0.5 < bmax):
        del buf
        return 0.0, 0.0, 0.0

    verts, faces, _, _ = marching_cubes(buf, level=0.5)
    del buf

    # Shift vertices to centroid for high-precision FP64 divergence volume
    v = verts.astype(np.float64)
    v -= v.mean(axis=0, keepdims=True)
    v0 = v[faces[:, 0]]
    v1 = v[faces[:, 1]]
    v2 = v[faces[:, 2]]

    area = 0.5 * float(np.sum(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)))
    vol = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))) / 6.0
    if area <= 0.0 or vol <= 0.0:
        return 0.0, vol, area

    sph = (math.pi ** (1.0 / 3.0)) * ((6.0 * vol) ** (2.0 / 3.0)) / area
    return float(min(1.0, max(0.0, sph))), float(vol), float(area)


def compute_sphericity_spherical_surface(
    r_hemi: np.ndarray,
    n_theta: int,
    n_phi: int,
) -> Tuple[float, float, float]:
    """Full spherical-surface Riemannian metric fallback when ``skimage`` is absent.

    Integrates over the full sphere ``(2 * n_theta, n_phi)`` (using Friedel
    symmetry ``r(pi - theta, phi + pi) = r(theta, phi)``):
        V = (1/3) int r^3 sin(theta) dtheta dphi
        A = int r * sqrt(r^2 + r_theta^2 + r_phi^2 / sin^2(theta)) sin(theta) dtheta dphi
    """
    r_upper = np.asarray(r_hemi, dtype=np.float64).reshape(n_theta, n_phi)
    # Friedel reflection to lower hemisphere: theta -> pi - theta, phi -> phi + pi
    r_lower = np.roll(r_upper[::-1, :], shift=n_phi // 2, axis=1)
    r_full = np.concatenate([r_upper, r_lower], axis=0)  # (2*n_theta, n_phi)

    nt_full = 2 * n_theta
    dtheta = math.pi / nt_full
    dphi = 2.0 * math.pi / n_phi
    theta = (np.arange(nt_full, dtype=np.float64) + 0.5) * dtheta
    sin_t = np.sin(theta)[:, None]

    # Periodic central differences in phi
    r_phi = (np.roll(r_full, -1, axis=1) - np.roll(r_full, 1, axis=1)) / (2.0 * dphi)

    # Central differences in theta with across-pole antipodal extension
    r_pad_top = np.roll(r_full[0:1, :], shift=n_phi // 2, axis=1)
    r_pad_bot = np.roll(r_full[-1:, :], shift=n_phi // 2, axis=1)
    r_ext = np.concatenate([r_pad_top, r_full, r_pad_bot], axis=0)
    r_theta = (r_ext[2:, :] - r_ext[:-2, :]) / (2.0 * dtheta)

    vol = float(np.sum((r_full ** 3) * sin_t) * (dtheta * dphi / 3.0))
    metric = r_full * np.sqrt(r_full ** 2 + r_theta ** 2 + (r_phi / sin_t) ** 2)
    area = float(np.sum(metric * sin_t) * (dtheta * dphi))
    if area <= 0.0 or vol <= 0.0:
        return 0.0, vol, area

    sph = (math.pi ** (1.0 / 3.0)) * ((6.0 * vol) ** (2.0 / 3.0)) / area
    return float(min(1.0, max(0.0, sph))), vol, area


def _write_3dfsc_mrc(
    out_path: str,
    box_size: int,
    apix: float,
    cfsc_ang: np.ndarray,
    n_theta: int,
    n_phi: int,
    chunk_z: int = 16,
) -> None:
    """Stream-write a centered FP32 3DFSC MRC volume."""
    N = box_size
    r_max = cfsc_ang.shape[0] - 1
    M = N - 1 if (N % 2 == 0) else N
    center = M // 2

    vol = np.zeros((M, M, M), dtype=np.float32)
    coords_1d = np.arange(M, dtype=np.float32) - np.float32(center)
    ky_2d = coords_1d[:, None]
    kx_2d = coords_1d[None, :]
    ky2_kx2 = (ky_2d ** 2) + (kx_2d ** 2)

    inv_half_pi = np.float32(float(n_theta) / (0.5 * math.pi))
    inv_two_pi = np.float32(float(n_phi) / (2.0 * math.pi))
    two_pi = np.float32(2.0 * math.pi)
    cfsc_f32 = cfsc_ang.astype(np.float32, copy=False)

    for z0 in range(0, M, chunk_z):
        z1 = min(M, z0 + chunk_z)
        kz_c = coords_1d[z0:z1, None, None]
        r_f = np.sqrt(ky2_kx2[None, :, :] + (kz_c ** 2))
        r_i = np.floor(r_f + np.float32(0.5)).astype(np.int32)

        sl = vol[z0:z1]
        origin_mask = r_i == 0
        if np.any(origin_mask):
            sl[origin_mask] = 1.0

        valid = (r_i >= 1) & (r_i <= r_max)
        iz_v, iy_v, ix_v = np.nonzero(valid)
        if iz_v.size == 0:
            continue

        kx_v = coords_1d[ix_v]
        ky_v = coords_1d[iy_v]
        kz_v = coords_1d[z0 + iz_v]
        inv_r = np.float32(1.0) / r_f[iz_v, iy_v, ix_v]

        flip = (kz_v < 0.0) | ((kz_v == 0.0) & (ky_v < 0.0)) | (
            (kz_v == 0.0) & (ky_v == 0.0) & (kx_v < 0.0)
        )
        ux = np.where(flip, -kx_v, kx_v) * inv_r
        uy = np.where(flip, -ky_v, ky_v) * inv_r
        uz = np.clip(np.where(flip, -kz_v, kz_v) * inv_r, np.float32(0.0), np.float32(1.0))

        theta = np.arccos(uz)
        phi = np.arctan2(uy, ux)
        phi = np.where(phi < 0.0, phi + two_pi, phi)

        it = np.clip(np.floor(theta * inv_half_pi).astype(np.int32), 0, n_theta - 1)
        ip = np.clip(np.floor(phi * inv_two_pi).astype(np.int32), 0, n_phi - 1)
        ang_idx = it * n_phi + ip
        sl[iz_v, iy_v, ix_v] = cfsc_f32[r_i[iz_v, iy_v, ix_v], ang_idx]

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with mrcfile.new(out_path, overwrite=True) as mrc:
        mrc.set_data(vol)
        mrc.voxel_size = float(apix)
    del vol


def _quantiles_dict(arr: np.ndarray) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "min": float(np.min(a)),
        "p05": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def compute_3dfsc(
    half1_path: str,
    half2_path: str,
    ctx: ComputeContext,
    mask_path: Optional[str] = None,
    apix: Optional[float] = None,
    cone_angle_deg: float = 20.0,
    num_dirs: int = 1536,
    fsc_cutoff: float = 0.143,
    sphericity_threshold: float = 0.5,
    highpass_angst: float = 0.0,
    grid_ntheta: int = 48,
    grid_nphi: int = 96,
    chunk_z: int = 32,
    compute_sphericity: bool = True,
    force_spherical_fallback: bool = False,
    write_3dfsc_mrc: Optional[str] = None,
) -> FSC3DResult:
    """Compute global FSC, 3DFSC, cFAR, tFAR / Relative Signal, and Wadell Sphericity."""
    if not (0.0 < cone_angle_deg < 90.0):
        raise ValueError(f"cone_angle_deg must be in (0, 90), got {cone_angle_deg}.")
    if grid_ntheta < 4 or grid_nphi < 8:
        raise ValueError(f"Angular grid too coarse: ({grid_ntheta}, {grid_nphi}).")
    if grid_nphi % 2 != 0:
        raise ValueError(f"grid_nphi must be even for exact Friedel reflection, got {grid_nphi}.")

    backend_used = ctx.backend

    def _run_binning(run_ctx: ComputeContext):
        nonlocal backend_used
        backend_used = run_ctx.backend
        if run_ctx.has_torch:
            return _bin_fourier_grid_torch(
                half1_path=half1_path,
                half2_path=half2_path,
                mask_path=mask_path,
                ctx=run_ctx,
                n_theta=grid_ntheta,
                n_phi=grid_nphi,
                chunk_z=chunk_z,
            )
        return _bin_fourier_grid_numpy(
            half1_path=half1_path,
            half2_path=half2_path,
            mask_path=mask_path,
            n_theta=grid_ntheta,
            n_phi=grid_nphi,
            chunk_z=chunk_z,
        )

    N, apix_hdr, G_num, G_d1, G_d2, G_cnt = run_with_cuda_fallback(
        ctx, _run_binning, label="3DFSC rfftn/binning"
    )

    eff_apix = float(apix) if (apix is not None and apix > 0.0) else float(apix_hdr)
    if eff_apix <= 0.0:
        raise ValueError(
            "Could not determine pixel size from MRC header; please pass --apix explicitly."
        )

    r_max = N // 2
    n_shells = r_max + 1
    shells = np.arange(n_shells, dtype=np.int64)
    freqs_inv = shells.astype(np.float64) / (float(N) * eff_apix)

    # --- Global FSC (exact Friedel-deduplicated sum over angular bins) ---
    g_num = G_num.sum(axis=1)
    g_d1 = G_d1.sum(axis=1)
    g_d2 = G_d2.sum(axis=1)
    g_cnt = G_cnt.sum(axis=1)
    g_denom = np.sqrt(np.maximum(g_d1 * g_d2, 0.0))
    global_fsc = np.zeros(n_shells, dtype=np.float64)
    nz_g = g_denom > 0.0
    global_fsc[nz_g] = np.clip(g_num[nz_g] / g_denom[nz_g], -1.0, 1.0)
    global_fsc[0] = 1.0

    # High-pass shell (optional protection against very low-res artifacts)
    r_hp = 0
    if highpass_angst > 0.0:
        r_hp = int(math.floor(float(N) * eff_apix / float(highpass_angst)))
        r_hp = max(0, min(r_hp, r_max - 1))
    r_start = max(1, r_hp + 1)

    g_rc_0143, g_ri_0143 = _first_cutoff_shell(global_fsc, fsc_cutoff, r_start=r_start)
    _, g_ri_0500 = _first_cutoff_shell(global_fsc, 0.5, r_start=r_start)
    global_res_0143 = float(N) * eff_apix / max(1.0, float(g_ri_0143))
    global_res_0143_disc = (
        float(N) * eff_apix / float(g_rc_0143)
        if int(g_rc_0143) < n_shells
        else 2.0 * eff_apix
    )
    global_res_0500 = float(N) * eff_apix / max(1.0, float(g_ri_0500))

    # --- FP64 BLAS Conical (cFSC) & Equal-Solid-Angle Toroidal (tFSC) Matmuls ---
    g_centers = _angular_bin_centers(grid_ntheta, grid_nphi)  # (n_ang, 3)
    dirs = fibonacci_hemisphere(num_dirs)  # (K, 3)
    dots = np.abs(dirs @ g_centers.T)  # (K, n_ang), handles equatorial double-cone wrap

    cos_cone = math.cos(math.radians(cone_angle_deg))
    W_cone = (dots >= cos_cone).astype(np.float64)  # (K, n_ang)
    W_torus = (dots <= (1.0 - cos_cone)).astype(np.float64)  # (K, n_ang) equal solid angle

    # Conical FSC
    C_num = G_num @ W_cone.T
    C_d1 = G_d1 @ W_cone.T
    C_d2 = G_d2 @ W_cone.T
    C_cnt = G_cnt @ W_cone.T
    del W_cone
    c_denom = np.sqrt(np.maximum(C_d1 * C_d2, 0.0))
    empty_c = (C_cnt <= 0.5) | (c_denom <= 0.0)
    cfsc = np.where(empty_c, global_fsc[:, None], np.divide(C_num, np.where(empty_c, 1.0, c_denom)))
    cfsc = np.clip(cfsc, -1.0, 1.0)
    cfsc[0, :] = 1.0
    del C_num, C_d1, C_d2, C_cnt, c_denom, empty_c

    # Toroidal FSC (Relative Signal & tFAR)
    T_num = G_num @ W_torus.T
    T_d1 = G_d1 @ W_torus.T
    T_d2 = G_d2 @ W_torus.T
    T_cnt = G_cnt @ W_torus.T
    del W_torus, G_num, G_d1, G_d2, G_cnt
    t_denom = np.sqrt(np.maximum(T_d1 * T_d2, 0.0))
    empty_t = (T_cnt <= 0.5) | (t_denom <= 0.0)
    tfsc = np.where(empty_t, global_fsc[:, None], np.divide(T_num, np.where(empty_t, 1.0, t_denom)))
    tfsc = np.clip(tfsc, -1.0, 1.0)
    tfsc[0, :] = 1.0
    del T_num, T_d1, T_d2, T_cnt, t_denom, empty_t

    # Map each angular bin to its nearest Fibonacci cone and free dots immediately
    ang_to_cone = np.argmax(dots, axis=0)  # (n_ang,)
    del dots, g_centers

    # Directional resolutions (discrete & linearly interpolated)
    r_disc_dir, r_interp_dir = _first_cutoff_shell(cfsc, fsc_cutoff, r_start=r_start)
    dir_res_disc = np.where(
        r_disc_dir < n_shells,
        (float(N) * eff_apix) / np.maximum(1.0, r_disc_dir.astype(np.float64)),
        2.0 * eff_apix,
    )
    dir_res_interp = (float(N) * eff_apix) / np.maximum(1.0, r_interp_dir)

    # Volume-weighted directional cFAR & tFAR / Relative Signal
    cfsc_wauc = _compute_wauc(cfsc, fsc_cutoff, r_start=r_start)
    max_cw = float(np.max(cfsc_wauc))
    cfar = float(np.min(cfsc_wauc) / max_cw) if max_cw > 0.0 else 0.0

    tfsc_wauc = _compute_wauc(tfsc, fsc_cutoff, r_start=r_start)
    max_tw = float(np.max(tfsc_wauc))
    relative_signal = tfsc_wauc / max_tw if max_tw > 0.0 else np.zeros_like(tfsc_wauc)
    tfar = float(np.min(relative_signal)) if max_tw > 0.0 else 0.0

    # Optional 3DFSC MRC output
    if write_3dfsc_mrc is not None:
        cfsc_ang = cfsc[:, ang_to_cone]
        _write_3dfsc_mrc(
            out_path=write_3dfsc_mrc,
            box_size=N,
            apix=eff_apix,
            cfsc_ang=cfsc_ang,
            n_theta=grid_ntheta,
            n_phi=grid_nphi,
            chunk_z=16,
        )

    # --- Memory-Safe Wadell Sphericity ---
    sphericity: Optional[float] = None
    sph_method = "skipped"
    sph_vol: Optional[float] = None
    sph_area: Optional[float] = None

    if compute_sphericity:
        # Radial monotonicity via cumprod(cfsc >= sph_thresh), True for r <= r_hp
        # Linearly interpolate crossing radius at the first failing shell of pass_mask
        pass_mask = np.ones((n_shells, num_dirs), dtype=bool)
        if r_hp + 1 < n_shells:
            pass_mask[r_hp + 1 :, :] = np.cumprod(
                cfsc[r_hp + 1 :, :] >= sphericity_threshold, axis=0
            ).astype(bool)
        # First shell where pass_mask turns False (radial-monotone crossing)
        r_last_pass = np.sum(pass_mask, axis=0) - 1  # in [r_hp, r_max]
        r_cut_sph = np.empty(num_dirs, dtype=np.float64)
        for k in range(num_dirs):
            rl = int(r_last_pass[k])
            if rl >= r_max:
                r_cut_sph[k] = float(r_max)
            else:
                y0 = float(cfsc[rl, k])
                y1 = float(cfsc[rl + 1, k])
                if y0 >= sphericity_threshold and y0 > y1:
                    frac = (y0 - sphericity_threshold) / (y0 - y1)
                    r_cut_sph[k] = float(rl) + max(0.0, min(1.0, frac))
                else:
                    r_cut_sph[k] = float(rl)

        use_mc = not force_spherical_fallback
        if use_mc:
            try:
                import skimage.measure  # type: ignore  # noqa: F401
            except Exception:
                use_mc = False
                print(
                    "[neon_diag] INFO: scikit-image unavailable; using exact spherical-surface "
                    "metric integral for Wadell sphericity.",
                    file=sys.stderr,
                )

        r_cut_ang = r_cut_sph[ang_to_cone]
        if use_mc:
            sphericity, sph_vol, sph_area = _compute_sphericity_marching_cubes(
                box_size=N,
                r_cut_ang=r_cut_ang,
                n_theta=grid_ntheta,
                n_phi=grid_nphi,
                chunk_z=4,
            )
            sph_method = "marching_cubes_fp32"
        else:
            sphericity, sph_vol, sph_area = compute_sphericity_spherical_surface(
                r_hemi=r_cut_ang,
                n_theta=grid_ntheta,
                n_phi=grid_nphi,
            )
            sph_method = "spherical_surface_metric"

    return FSC3DResult(
        box_size=N,
        apix=eff_apix,
        fsc_cutoff=float(fsc_cutoff),
        sphericity_threshold=float(sphericity_threshold),
        cone_angle_deg=float(cone_angle_deg),
        num_dirs=int(num_dirs),
        grid_ntheta=int(grid_ntheta),
        grid_nphi=int(grid_nphi),
        highpass_angst=float(highpass_angst),
        backend_used=backend_used,
        shells=shells,
        freqs_inv_angst=freqs_inv,
        global_fsc=global_fsc,
        global_counts=g_cnt,
        global_res_0143=global_res_0143,
        global_res_0143_discrete=global_res_0143_disc,
        global_res_0500=global_res_0500,
        directions=dirs,
        cfsc=cfsc,
        tfsc=tfsc,
        dir_res_interp=dir_res_interp,
        dir_res_discrete=dir_res_disc,
        cfsc_wauc=cfsc_wauc,
        tfsc_wauc=tfsc_wauc,
        relative_signal=relative_signal,
        cfar=cfar,
        tfar=tfar,
        sphericity=sphericity,
        sphericity_method=sph_method,
        sphericity_volume=sph_vol,
        sphericity_area=sph_area,
        dir_res_stats_interp=_quantiles_dict(dir_res_interp),
        dir_res_stats_discrete=_quantiles_dict(dir_res_disc),
        rel_signal_stats=_quantiles_dict(relative_signal),
        mrc_out_path=write_3dfsc_mrc,
    )
