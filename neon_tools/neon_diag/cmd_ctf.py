# -*- coding: utf-8 -*-
"""``relion_neon_diag ctf`` — Defocus, astigmatism, optics groups & Huber 2D plane fits.

Implements:
- Global and per-optics-group defocus ``0.5*(U+V)``, astigmatism ``|U-V|``,
  astigmatism angle, phase shift, CTF B-factor, and max resolution summaries.
- ``--fit-planes``: deterministic per-micrograph robust Huber IRLS 2D plane fit
  of per-particle defocus vs lateral coordinates (Angstrom), reporting implied
  ice/stage tilt angles, azimuths, plane residual RMS, and variance explained R^2.
- Optional lossless STAR / CryoSPARC ``.cs`` outlier curation.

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
from .io_star import (
    align_cs_passthrough,
    inspect_star_blocks,
    is_cs_file,
    read_cs,
    read_optics_pixel_size,
    read_star_table,
    write_cs_subset,
    write_star_subset,
)


def fit_huber_plane_2d(
    x_angst: np.ndarray,
    y_angst: np.ndarray,
    defocus_angst: np.ndarray,
    huber_delta: float = 0.0,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> Optional[Dict[str, Any]]:
    """Deterministic robust Huber IRLS fit of ``d(x, y) = b0 + bx*(x-x0) + by*(y-y0)``.

    Returns ``None`` if coordinates are degenerate (rank < 3 or zero spatial spread).
    """
    x = np.asarray(x_angst, dtype=np.float64)
    y = np.asarray(y_angst, dtype=np.float64)
    d = np.asarray(defocus_angst, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(d)
    x, y, d = x[valid], y[valid], d[valid]
    n = x.size
    if n < 4:
        return None

    x0 = float(np.mean(x))
    y0 = float(np.mean(y))
    xc = x - x0
    yc = y - y0

    # Check non-collinearity / spatial spread in Angstrom
    sx = float(np.std(xc))
    sy = float(np.std(yc))
    if sx < 1e-3 or sy < 1e-3:
        return None

    # Scale lateral coordinates for well-conditioned 3x3 normal equations
    L = max(sx, sy)
    X = np.column_stack((np.ones(n, dtype=np.float64), xc / L, yc / L))
    svals = np.linalg.svd(X, compute_uv=False)
    if svals.size < 3 or svals[-1] < 1e-6 * svals[0]:
        return None

    # OLS initialization
    beta, _, _, _ = np.linalg.lstsq(X, d, rcond=None)
    resid = d - X @ beta

    if huber_delta > 0.0:
        delta = float(huber_delta)
        mad_sigma = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), 1e-6)
    else:
        mad_sigma = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), 10.0)
        delta = 1.345 * mad_sigma

    eye_reg = np.diag([0.0, 1e-12, 1e-12])
    for _ in range(max_iter):
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        Xw = X * w[:, None]
        A = Xw.T @ X + eye_reg
        rhs = Xw.T @ d
        try:
            beta_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            break
        diff = float(np.linalg.norm(beta_new - beta)) / max(1.0, float(np.linalg.norm(beta)))
        beta = beta_new
        resid = d - X @ beta
        if diff < tol:
            break

    b0 = float(beta[0])
    bx = float(beta[1] / L)  # Angstrom defocus / Angstrom lateral X
    by = float(beta[2] / L)  # Angstrom defocus / Angstrom lateral Y
    grad = math.hypot(bx, by)
    tilt_deg = math.degrees(math.atan(grad))
    azimuth_deg = math.degrees(math.atan2(by, bx))

    raw_std = float(np.std(d))
    resid_rms = float(np.sqrt(np.mean(resid * resid)))
    resid_mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    ss_tot = float(np.sum((d - np.mean(d)) ** 2))
    ss_res = float(np.sum(resid * resid))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    sigma_ref = max(resid_mad, 10.0)
    n_outliers = int(np.sum(np.abs(resid) > 3.0 * sigma_ref))

    return {
        "n": int(n),
        "b0_A": b0,
        "bx": bx,
        "by": by,
        "grad": grad,
        "tilt_deg": tilt_deg,
        "azimuth_deg": azimuth_deg,
        "raw_std_A": raw_std,
        "resid_rms_A": resid_rms,
        "resid_mad_A": resid_mad,
        "r2": r2,
        "n_outliers_3sigma": n_outliers,
        "residuals": resid,
    }


def _load_ctf_data(
    path: str,
    passthrough: Optional[str] = None,
    coord_apix: Optional[float] = None,
) -> Dict[str, Any]:
    """Load CTF + optional coordinate/micrograph columns from STAR or CryoSPARC .cs."""
    if is_cs_file(path):
        cs = read_cs(path)
        names = set(cs.dtype.names or ())
        if "ctf/df1_A" not in names or "ctf/df2_A" not in names:
            raise KeyError(f"CryoSPARC .cs '{path}' lacks ctf/df1_A and ctf/df2_A.")
        dfu = np.asarray(cs["ctf/df1_A"], dtype=np.float64)
        dfv = np.asarray(cs["ctf/df2_A"], dtype=np.float64)
        n = dfu.shape[0]
        ang = (
            np.rad2deg(np.asarray(cs["ctf/df_angle_rad"], dtype=np.float64))
            if "ctf/df_angle_rad" in names
            else np.zeros(n, dtype=np.float64)
        )
        phase = (
            np.rad2deg(np.asarray(cs["ctf/phase_shift_rad"], dtype=np.float64))
            if "ctf/phase_shift_rad" in names
            else np.zeros(n, dtype=np.float64)
        )
        bfac = (
            np.asarray(cs["ctf/bfactor"], dtype=np.float64)
            if "ctf/bfactor" in names
            else None
        )
        og = (
            np.asarray(cs["ctf/exp_group_id"], dtype=np.int64)
            if "ctf/exp_group_id" in names
            else np.ones(n, dtype=np.int64)
        )

        mics = None
        x_ang = None
        y_ang = None
        if passthrough is not None:
            pt = read_cs(passthrough)
            pt_names = set(pt.dtype.names or ())
            if "uid" in names and "uid" in pt_names:
                pt_idx, found = align_cs_passthrough(cs["uid"], pt)
                if "location/micrograph_uid" in pt_names:
                    m_uids = np.full(n, -1, dtype=np.int64)
                    m_uids[found] = np.asarray(pt["location/micrograph_uid"][pt_idx[found]], dtype=np.int64)
                    mics = m_uids
                if (
                    "location/center_x_frac" in pt_names
                    and "location/center_y_frac" in pt_names
                    and "location/micrograph_shape" in pt_names
                    and "location/micrograph_psize_A" in pt_names
                ):
                    x_ang = np.full(n, np.nan, dtype=np.float64)
                    y_ang = np.full(n, np.nan, dtype=np.float64)
                    sel = pt_idx[found]
                    m_shape = np.asarray(pt["location/micrograph_shape"][sel], dtype=np.float64)
                    m_ps = np.asarray(pt["location/micrograph_psize_A"][sel], dtype=np.float64)
                    # CryoSPARC micrograph_shape is (ny, nx)
                    x_ang[found] = np.asarray(pt["location/center_x_frac"][sel], dtype=np.float64) * m_shape[:, 1] * m_ps
                    y_ang[found] = np.asarray(pt["location/center_y_frac"][sel], dtype=np.float64) * m_shape[:, 0] * m_ps

        return {
            "source_type": "cs",
            "target_block": None,
            "dfu": dfu,
            "dfv": dfv,
            "df_angle_deg": ang,
            "phase_shift_deg": phase,
            "ctf_bfactor": bfac,
            "ctf_max_res": None,
            "optics_group": og,
            "optics_table": None,
            "micrographs": mics,
            "x_angst": x_ang,
            "y_angst": y_ang,
        }

    # RELION STAR file (supports data_particles, data_micrographs, or legacy data_)
    blocks = inspect_star_blocks(path)
    loop_names = [b.name for b in blocks if b.is_loop]
    target_block = None
    for cand in ("data_particles", "data_micrographs", "data_"):
        if cand in loop_names:
            target_block = cand
            break
    if target_block is None:
        raise KeyError(f"No particle or micrograph loop_ block found in '{path}'.")

    optics_info: Optional[Dict[str, Any]] = None
    apix_by_og: Dict[int, float] = {}
    if "data_optics" in loop_names:
        opt_cols = (
            "_rlnOpticsGroup",
            "_rlnOpticsGroupName",
            "_rlnVoltage",
            "_rlnSphericalAberration",
            "_rlnAmplitudeContrast",
            "_rlnImagePixelSize",
            "_rlnMicrographPixelSize",
            "_rlnMicrographOriginalPixelSize",
            "_rlnBeamTiltX",
            "_rlnBeamTiltY",
            "_rlnOddZernike",
            "_rlnEvenZernike",
        )
        opt_tbl = read_star_table(
            path,
            block_name="data_optics",
            columns=opt_cols,
            int_columns=("_rlnOpticsGroup",),
            float_columns=(
                "_rlnVoltage",
                "_rlnSphericalAberration",
                "_rlnAmplitudeContrast",
                "_rlnImagePixelSize",
                "_rlnMicrographPixelSize",
                "_rlnMicrographOriginalPixelSize",
                "_rlnBeamTiltX",
                "_rlnBeamTiltY",
            ),
        )
        og_rows = []
        for i in range(opt_tbl.row_count):
            g_id = int(opt_tbl["_rlnOpticsGroup"][i]) if "_rlnOpticsGroup" in opt_tbl else (i + 1)
            row: Dict[str, Any] = {"optics_group": g_id}
            for cname in opt_tbl.columns:
                if cname != "_rlnOpticsGroup":
                    v = opt_tbl[cname][i]
                    row[cname] = float(v) if isinstance(v, (np.floating, float)) else str(v)
            og_rows.append(row)
            # Coordinate pixel size: RELION _rlnCoordinateX/Y is in micrograph original pixels if present
            for pcol in ("_rlnMicrographOriginalPixelSize", "_rlnMicrographPixelSize", "_rlnImagePixelSize"):
                if pcol in opt_tbl and float(opt_tbl[pcol][i]) > 0.0:
                    apix_by_og[g_id] = float(opt_tbl[pcol][i])
                    break
        optics_info = {"rows": og_rows}

    want = [
        "_rlnDefocusU",
        "_rlnDefocusV",
        "_rlnDefocusAngle",
        "_rlnPhaseShift",
        "_rlnCtfBfactor",
        "_rlnCtfMaxResolution",
        "_rlnOpticsGroup",
        "_rlnMicrographName",
        "_rlnCoordinateX",
        "_rlnCoordinateY",
    ]
    tbl = read_star_table(
        path,
        block_name=target_block,
        columns=want,
        float_columns=(
            "_rlnDefocusU",
            "_rlnDefocusV",
            "_rlnDefocusAngle",
            "_rlnPhaseShift",
            "_rlnCtfBfactor",
            "_rlnCtfMaxResolution",
            "_rlnCoordinateX",
            "_rlnCoordinateY",
        ),
        int_columns=("_rlnOpticsGroup",),
    )
    if "_rlnDefocusU" not in tbl or "_rlnDefocusV" not in tbl:
        raise KeyError(f"STAR file '{path}' ({target_block}) lacks _rlnDefocusU/_rlnDefocusV.")

    dfu = np.asarray(tbl["_rlnDefocusU"], dtype=np.float64)
    dfv = np.asarray(tbl["_rlnDefocusV"], dtype=np.float64)
    n = dfu.shape[0]
    ang = (
        np.asarray(tbl["_rlnDefocusAngle"], dtype=np.float64)
        if "_rlnDefocusAngle" in tbl
        else np.zeros(n, dtype=np.float64)
    )
    phase = (
        np.asarray(tbl["_rlnPhaseShift"], dtype=np.float64)
        if "_rlnPhaseShift" in tbl
        else np.zeros(n, dtype=np.float64)
    )
    bfac = np.asarray(tbl["_rlnCtfBfactor"], dtype=np.float64) if "_rlnCtfBfactor" in tbl else None
    max_res = (
        np.asarray(tbl["_rlnCtfMaxResolution"], dtype=np.float64)
        if "_rlnCtfMaxResolution" in tbl
        else None
    )
    og = (
        np.asarray(tbl["_rlnOpticsGroup"], dtype=np.int64)
        if "_rlnOpticsGroup" in tbl
        else np.ones(n, dtype=np.int64)
    )
    mics = tbl["_rlnMicrographName"] if "_rlnMicrographName" in tbl else None

    x_ang = None
    y_ang = None
    if "_rlnCoordinateX" in tbl and "_rlnCoordinateY" in tbl:
        cx = np.asarray(tbl["_rlnCoordinateX"], dtype=np.float64)
        cy = np.asarray(tbl["_rlnCoordinateY"], dtype=np.float64)
        if coord_apix is not None and coord_apix > 0.0:
            ps_arr = np.full(n, float(coord_apix), dtype=np.float64)
        elif apix_by_og:
            default_ps = next(iter(apix_by_og.values()))
            ps_arr = np.array([apix_by_og.get(int(g), default_ps) for g in og], dtype=np.float64)
        else:
            fallback_ps = read_optics_pixel_size(path) or 1.0
            ps_arr = np.full(n, float(fallback_ps), dtype=np.float64)
        x_ang = cx * ps_arr
        y_ang = cy * ps_arr

    return {
        "source_type": "star",
        "target_block": target_block,
        "dfu": dfu,
        "dfv": dfv,
        "df_angle_deg": ang,
        "phase_shift_deg": phase,
        "ctf_bfactor": bfac,
        "ctf_max_res": max_res,
        "optics_group": og,
        "optics_table": optics_info,
        "micrographs": mics,
        "x_angst": x_ang,
        "y_angst": y_ang,
    }


def _stats_1d(arr: np.ndarray) -> Dict[str, Any]:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"n": int(arr.size), "n_finite": 0}
    p = np.percentile(fin, [5, 25, 50, 75, 95])
    return {
        "n": int(arr.size),
        "n_finite": int(fin.size),
        "mean": float(np.mean(fin)),
        "std": float(np.std(fin)),
        "min": float(np.min(fin)),
        "p05": float(p[0]),
        "p25": float(p[1]),
        "median": float(p[2]),
        "p75": float(p[3]),
        "p95": float(p[4]),
        "max": float(np.max(fin)),
    }


def _plot_ctf_report(
    out_path: str,
    df_mean: np.ndarray,
    astig: np.ndarray,
    df_angle: np.ndarray,
    og: np.ndarray,
    plane_fits: Optional[List[Dict[str, Any]]],
    plane_resids_all: Optional[np.ndarray],
) -> None:
    plt = init_headless_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4))

    # Panel 1: Mean defocus distribution (um), split by OG if 2..8 OGs
    ax = axes[0, 0]
    df_um = df_mean / 1e4
    unique_og = np.unique(og)
    if 1 < unique_og.size <= 8:
        lo, hi = np.percentile(df_um[np.isfinite(df_um)], [0.5, 99.5])
        for g in unique_og:
            sub = df_um[(og == g) & np.isfinite(df_um)]
            ax.hist(sub, bins=60, range=(lo, hi), alpha=0.45, density=True, label=f"OG{int(g)} (med={np.median(sub):.2f} μm)")
        ax.legend(fontsize=7.5)
    else:
        fin = df_um[np.isfinite(df_um)]
        ax.hist(fin, bins=70, color="#4C78A8", alpha=0.75)
    ax.set_title(f"Mean Defocus Distribution (med={np.nanmedian(df_um):.2f} μm)")
    ax.set_xlabel("Mean Defocus (μm)")
    ax.set_ylabel("Density" if (1 < unique_og.size <= 8) else "Count")
    ax.grid(True)

    # Panel 2: Astigmatism vs Mean Defocus
    ax = axes[0, 1]
    valid = np.isfinite(df_um) & np.isfinite(astig)
    step = max(1, int(np.sum(valid)) // 15000)
    ax.scatter(df_um[valid][::step], astig[valid][::step], s=4, alpha=0.28, color="#72B7B2", edgecolors="none")
    ax.set_title(f"Astigmatism |U - V| (med={np.nanmedian(astig):.1f} Å, p95={np.nanpercentile(astig, 95):.1f} Å)")
    ax.set_xlabel("Mean Defocus (μm)")
    ax.set_ylabel("Astigmatism |U - V| (Å)")
    ax.set_ylim(bottom=0.0, top=max(100.0, float(np.nanpercentile(astig, 99.5))))
    ax.grid(True)

    # Panel 3: Tilted-plane implied tilt angles OR astigmatism angle histogram
    ax = axes[1, 0]
    if plane_fits and len(plane_fits) > 0:
        tilts = np.array([f["tilt_deg"] for f in plane_fits], dtype=np.float64)
        ax.hist(tilts, bins=min(50, max(10, tilts.size // 10)), color="#E45756", alpha=0.75, edgecolor="white")
        ax.axvline(float(np.median(tilts)), color="#111111", ls="--", lw=1.4, label=f"Median={np.median(tilts):.2f}°")
        ax.set_title(f"Huber 2D Plane Implied Ice/Stage Tilt (M={tilts.size} mics)")
        ax.set_xlabel("Implied Tilt Angle arctan(||∇d||) (deg)")
        ax.set_ylabel("Micrographs")
        ax.legend()
    else:
        ang_fin = df_angle[np.isfinite(df_angle)]
        ax.hist(ang_fin, bins=60, color="#B279A2", alpha=0.75)
        ax.set_title("Defocus Astigmatism Angle Distribution")
        ax.set_xlabel("Defocus Angle (deg)")
        ax.set_ylabel("Count")
    ax.grid(True)

    # Panel 4: Plane residuals / before-vs-after RMS OR per-OG boxplot
    ax = axes[1, 1]
    if plane_fits and len(plane_fits) > 0:
        raw_s = np.array([f["raw_std_A"] for f in plane_fits], dtype=np.float64)
        res_s = np.array([f["resid_rms_A"] for f in plane_fits], dtype=np.float64)
        lim = max(100.0, float(np.percentile(np.concatenate([raw_s, res_s]), 98)))
        ax.scatter(raw_s, res_s, s=9, alpha=0.45, color="#54A24B", edgecolors="none")
        ax.plot([0, lim], [0, lim], "k--", lw=1.1, alpha=0.6, label="y = x (no tilt)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        med_r2 = float(np.median([f["r2"] for f in plane_fits]))
        ax.set_title(f"Within-Mic Defocus RMS: Raw vs Plane Resid (med R²={med_r2:.2f})")
        ax.set_xlabel("Raw Within-Micrograph Defocus Std (Å)")
        ax.set_ylabel("Huber 2D Plane Residual RMS (Å)")
        ax.legend()
    elif unique_og.size > 1:
        data_og = [df_um[(og == g) & np.isfinite(df_um)] for g in unique_og[:16]]
        ax.boxplot(data_og, labels=[f"OG{int(g)}" for g in unique_og[:16]], showfliers=False)
        ax.set_title("Defocus by Optics Group")
        ax.set_ylabel("Mean Defocus (μm)")
    else:
        ax.text(0.5, 0.5, "Run with --fit-planes to inspect\n2D tilted-ice defocus planes", ha="center", va="center")
    ax.grid(True)

    fig.tight_layout()
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_ctf_command(args, ctx: ComputeContext) -> int:
    """Execute ``relion_neon_diag ctf``."""
    src_path = args.input
    if not src_path:
        raise ValueError("ctf subcommand requires an input .star or .cs path (--input or positional).")

    data = _load_ctf_data(
        src_path,
        passthrough=args.passthrough,
        coord_apix=args.coord_apix or args.apix,
    )
    dfu = data["dfu"]
    dfv = data["dfv"]
    df_mean = 0.5 * (dfu + dfv)
    astig = np.abs(dfu - dfv)
    og = data["optics_group"]
    n = df_mean.shape[0]

    defocus_stats = _stats_1d(df_mean)
    astig_stats = _stats_1d(astig)
    phase_stats = _stats_1d(data["phase_shift_deg"])
    bfac_stats = _stats_1d(data["ctf_bfactor"]) if data["ctf_bfactor"] is not None else None
    maxres_stats = _stats_1d(data["ctf_max_res"]) if data["ctf_max_res"] is not None else None

    per_og: Dict[str, Any] = {}
    for g in np.unique(og):
        m = og == g
        per_og[str(int(g))] = {
            "n": int(np.sum(m)),
            "defocus_mean_A": _stats_1d(df_mean[m]),
            "astigmatism_A": _stats_1d(astig[m]),
        }

    # Optional robust Huber 2D plane fit per micrograph
    plane_summary: Optional[Dict[str, Any]] = None
    plane_fits: Optional[List[Dict[str, Any]]] = None
    particle_plane_resid: Optional[np.ndarray] = None

    if args.fit_planes:
        if data["micrographs"] is None or data["x_angst"] is None or data["y_angst"] is None:
            raise ValueError(
                "--fit-planes requires per-particle micrograph IDs and X/Y coordinates "
                "(_rlnMicrographName + _rlnCoordinateX/Y in STAR, or --passthrough in .cs)."
            )
        mics_arr = np.asarray(data["micrographs"])
        x_ang = data["x_angst"]
        y_ang = data["y_angst"]
        min_pts = max(4, int(args.min_particles_per_mic))

        _, inv = np.unique(mics_arr, return_inverse=True)
        order = np.argsort(inv, kind="mergesort")
        inv_s = inv[order]
        splits = np.flatnonzero(np.diff(inv_s)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n]))

        plane_fits = []
        particle_plane_resid = np.full(n, np.nan, dtype=np.float64)
        n_mics_total = int(starts.size)
        n_mics_skipped = 0

        for s0, s1 in zip(starts, ends):
            idx = order[s0:s1]
            if idx.size < min_pts:
                n_mics_skipped += 1
                continue
            fit = fit_huber_plane_2d(
                x_ang[idx],
                y_ang[idx],
                df_mean[idx],
                huber_delta=float(args.huber_delta),
            )
            if fit is None:
                n_mics_skipped += 1
                continue
            res_vec = fit.pop("residuals")
            # Map residuals back to original valid particle indices
            valid_loc = np.isfinite(x_ang[idx]) & np.isfinite(y_ang[idx]) & np.isfinite(df_mean[idx])
            particle_plane_resid[idx[valid_loc]] = res_vec
            plane_fits.append(fit)

        if plane_fits:
            tilts = np.array([f["tilt_deg"] for f in plane_fits], dtype=np.float64)
            raw_stds = np.array([f["raw_std_A"] for f in plane_fits], dtype=np.float64)
            res_rms = np.array([f["resid_rms_A"] for f in plane_fits], dtype=np.float64)
            r2s = np.array([f["r2"] for f in plane_fits], dtype=np.float64)
            plane_summary = {
                "n_micrographs_total": n_mics_total,
                "n_micrographs_fitted": len(plane_fits),
                "n_micrographs_skipped": n_mics_skipped,
                "min_particles_per_mic": min_pts,
                "tilt_deg": _stats_1d(tilts),
                "raw_within_mic_std_A": _stats_1d(raw_stds),
                "plane_resid_rms_A": _stats_1d(res_rms),
                "r2": _stats_1d(r2s),
                "abs_particle_resid_A": _stats_1d(np.abs(particle_plane_resid)),
            }
        else:
            plane_summary = {
                "n_micrographs_total": n_mics_total,
                "n_micrographs_fitted": 0,
                "n_micrographs_skipped": n_mics_skipped,
                "min_particles_per_mic": min_pts,
            }

    # Optional lossless curation
    filter_info: Optional[Dict[str, Any]] = None
    if args.filter_out:
        keep = np.isfinite(df_mean) & np.isfinite(astig)
        if args.min_defocus is not None:
            keep &= df_mean >= float(args.min_defocus)
        if args.max_defocus is not None:
            keep &= df_mean <= float(args.max_defocus)
        if args.max_astigmatism is not None:
            keep &= astig <= float(args.max_astigmatism)
        if args.max_ctf_res is not None:
            if data["ctf_max_res"] is None:
                raise ValueError("--max-ctf-res requested but _rlnCtfMaxResolution is not present.")
            keep &= data["ctf_max_res"] <= float(args.max_ctf_res)
        if args.max_plane_residual is not None:
            if particle_plane_resid is None:
                raise ValueError("--max-plane-residual requires --fit-planes.")
            # Keep particles from unfitted sparse micrographs or within residual bound
            keep &= np.isnan(particle_plane_resid) | (
                np.abs(particle_plane_resid) <= float(args.max_plane_residual)
            )

        if data["source_type"] == "cs":
            n_kept, n_pt = write_cs_subset(
                src_path=src_path,
                dst_path=args.filter_out,
                keep_mask=keep,
                passthrough_path=args.passthrough,
                passthrough_out_path=args.passthrough_out,
            )
            filter_info = {
                "out_path": args.filter_out,
                "n_input": int(n),
                "n_kept": int(n_kept),
                "frac_kept": float(n_kept) / max(1, n),
                "n_passthrough_kept": n_pt,
            }
        else:
            n_kept = write_star_subset(
                src_path=src_path,
                dst_path=args.filter_out,
                keep_mask=keep,
                target_block=data["target_block"] or "data_particles",
            )
            filter_info = {
                "out_path": args.filter_out,
                "block": data["target_block"],
                "n_input": int(n),
                "n_kept": int(n_kept),
                "frac_kept": float(n_kept) / max(1, n),
            }

    if args.plot:
        _plot_ctf_report(
            out_path=args.plot,
            df_mean=df_mean,
            astig=astig,
            df_angle=data["df_angle_deg"],
            og=og,
            plane_fits=plane_fits,
            plane_resids_all=particle_plane_resid,
        )

    # Terminal summary
    print(f"=== relion_neon_diag ctf (N={n}, OGs={len(per_og)}) ===")
    if defocus_stats.get("n_finite", 0) > 0 and astig_stats.get("n_finite", 0) > 0:
        print(
            f"  Defocus   : med={defocus_stats['median']:.1f} Å ({defocus_stats['median']/1e4:.3f} μm) | "
            f"p05-p95=[{defocus_stats['p05']:.0f}, {defocus_stats['p95']:.0f}] Å | "
            f"astig med={astig_stats['median']:.1f} Å (p95={astig_stats['p95']:.1f} Å)"
        )
    else:
        print(
            f"  Defocus   : N/A (n={defocus_stats.get('n', n)}, "
            f"finite={defocus_stats.get('n_finite', 0)})"
        )
    if maxres_stats is not None:
        if maxres_stats.get("n_finite", 0) > 0:
            print(
                f"  CtfMaxRes : med={maxres_stats['median']:.2f} Å | p95={maxres_stats['p95']:.2f} Å"
            )
        else:
            print(
                f"  CtfMaxRes : N/A (n={maxres_stats.get('n', n)}, finite=0)"
            )
    if plane_summary is not None:
        if plane_summary["n_micrographs_fitted"] > 0:
            print(
                f"  2D Planes : fitted {plane_summary['n_micrographs_fitted']}/{plane_summary['n_micrographs_total']} mics | "
                f"tilt med={plane_summary['tilt_deg']['median']:.2f}° (p95={plane_summary['tilt_deg']['p95']:.2f}°) | "
                f"RMS {plane_summary['raw_within_mic_std_A']['median']:.1f} -> {plane_summary['plane_resid_rms_A']['median']:.1f} Å | "
                f"med R²={plane_summary['r2']['median']:.3f}"
            )
        else:
            print(
                f"  2D Planes : 0/{plane_summary['n_micrographs_total']} micrographs met "
                f"min_particles_per_mic={plane_summary['min_particles_per_mic']}"
            )
    if filter_info is not None:
        print(
            f"  Filtered  : kept {filter_info['n_kept']}/{filter_info['n_input']} "
            f"({100.0 * filter_info['frac_kept']:.2f}%) -> {filter_info['out_path']}"
        )

    if args.json:
        payload: Dict[str, Any] = {
            "command": "ctf",
            "input": src_path,
            "n_records": int(n),
            "defocus_mean_A": defocus_stats,
            "astigmatism_A": astig_stats,
            "phase_shift_deg": phase_stats,
            "ctf_bfactor": bfac_stats,
            "ctf_max_res_A": maxres_stats,
            "per_optics_group": per_og,
            "optics_table": data["optics_table"],
            "plane_fits": plane_summary,
            "filter": filter_info,
            "plot_path": args.plot,
        }
        write_json_report(args.json, payload)

    return 0
