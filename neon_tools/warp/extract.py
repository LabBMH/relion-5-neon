# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Flexible Warp particle extraction (--source movie|micrograph) emitting RELION-5 particles.star
ready for Class2D, Refine3D, CtfRefine, and direct Bayesian Polishing."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .env_probe import _sanitized_env, choose_safe_perdevice, ensure_warp_runtime_ready, probe_warp_environment
from .motion_ctf import _probe_movie_dims, discover_warp_meta_dir
from .perf_io import (
    ProgressReporter,
    TelemetryTracker,
    atomic_copy_file,
    check_job_aborted,
    is_enospc_error,
    local_task_dir,
    parse_stage_movie_limits,
    run_subprocess_checked,
    select_next_staging_batch,
    stage_gain_corrected_movie_streaming,
    verify_mrcs_integrity,
    wait_for_mrcs_ready,
)
from .star_io import (
    StarBlock,
    get_primary_table,
    make_default_optics_block,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    resolve_uniform_warp_optics,
    write_output_nodes_star,
    write_star_blocks,
)
from .xml_bridge import read_warp_movie_xml, write_warp_settings_xml


def _find_relion_preprocess() -> Path:
    bin_dir = os.environ.get("RELION_NEON_BIN_DIR")
    if bin_dir:
        cand = Path(bin_dir) / "relion_preprocess"
        if cand.is_file():
            return cand
    found = shutil.which("relion_preprocess")
    if found:
        return Path(found)
    raise RuntimeError("Could not locate relion_preprocess binary for micrograph extraction.")


def _stage_per_micrograph_coord_stars(
    *,
    in_coords: str | None,
    in_particles: str | None,
    stage_dir: Path,
    mic_by_stem: dict[str, dict[str, str]],
    mic_px: float = 1.0,
    recenter: bool = False,
    skip_stems: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, str], StarBlock | None]:
    """Normalize RELION autopick.star, coords dir, or particles.star into clean per-micrograph STARs.

    Returns (rows_by_stem, original_mic_name_by_stem, input_optics_block).
    When ``in_particles`` is provided and ``recenter`` is True, applies integer recentering
    shifts ``dx = round(ox_ang / mic_px)``, ``dy = round(oy_ang / mic_px)`` to
    ``_rlnCoordinateX/Y`` and updates each staged row's ``_rlnOriginXAngst/_rlnOriginYAngst``
    to the exact sub-pixel residual ``ox_ang - dx * mic_px``.
    Temporary ``<stem>_coords.star`` files written for WarpTools omit ``_rlnOrigin*`` columns
    so WarpTools never double-applies residual sub-pixel shifts or fails on legacy origins,
    while ``rows_by_stem`` retains exact coordinates and origins for post-export restoration.
    Using exact <stem>_coords.star files avoids Warp <= dev41 single-STAR and _1/_10 matching bugs.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    rows_by_stem: dict[str, list[dict[str, str]]] = {}
    in_optics: StarBlock | None = None

    if in_particles:
        blks = read_star_blocks(in_particles)
        in_optics = blks.get("optics")
        ptbl = get_primary_table(blks, ("particles", ""))
        if ptbl is None or not ptbl.rows:
            raise ValueError(f"No particles found in {in_particles}")
        for r in ptbl.rows:
            st = movie_stem(r.get("_rlnMicrographName", ""))
            if st in mic_by_stem:
                rows_by_stem.setdefault(st, []).append(dict(r))
    elif in_coords:
        cp = Path(in_coords)
        if cp.is_file():
            blks = read_star_blocks(cp)
            if "coordinate_files" in blks:
                for row in blks["coordinate_files"].rows:
                    mname = row.get("_rlnMicrographName", "")
                    cfile = Path(row.get("_rlnMicrographCoordinates", ""))
                    st = movie_stem(mname)
                    if st not in mic_by_stem or not cfile.is_file():
                        continue
                    cblks = read_star_blocks(cfile)
                    ctbl = get_primary_table(cblks, ("coordinates", ""))
                    if ctbl and ctbl.rows:
                        rows_by_stem[st] = [dict(r) for r in ctbl.rows]
            else:
                in_optics = blks.get("optics")
                ptbl = get_primary_table(blks, ("particles", "coordinates", ""))
                if ptbl:
                    for r in ptbl.rows:
                        st = movie_stem(r.get("_rlnMicrographName", ""))
                        if st in mic_by_stem:
                            rows_by_stem.setdefault(st, []).append(dict(r))
        elif cp.is_dir():
            for sf in sorted(cp.glob("*.star")):
                # Match longest stem prefix
                fname = sf.stem
                matched = None
                for st in sorted(mic_by_stem.keys(), key=len, reverse=True):
                    if fname == st or fname.startswith(st + "_"):
                        matched = st
                        break
                if matched is None:
                    continue
                cblks = read_star_blocks(sf)
                ctbl = get_primary_table(cblks, ("coordinates", "particles", ""))
                if ctbl and ctbl.rows:
                    rows_by_stem[matched] = [dict(r) for r in ctbl.rows]
        else:
            raise FileNotFoundError(f"Coordinate input not found: {in_coords}")
    else:
        raise ValueError("Specify either --coords (autopick.star) or --reextract (particles.star).")

    # Write clean per-movie STAR files with exact _rlnMicrographName = <stem>.mrc
    eff_px = float(mic_px) if float(mic_px) > 1e-9 else 1.0
    for st, rows in list(rows_by_stem.items()):
        if not rows:
            continue
        cols: list[str] = []
        clean_rows: list[dict[str, str]] = []
        for r in rows:
            nr = dict(r)
            nr["_rlnMicrographName"] = f"{st}.mrc"
            if in_particles and ("_rlnOriginXAngst" in nr or "_rlnOriginYAngst" in nr):
                ox_ang = float(nr.get("_rlnOriginXAngst", "0") or 0.0)
                oy_ang = float(nr.get("_rlnOriginYAngst", "0") or 0.0)
                if recenter:
                    x_val = float(nr.get("_rlnCoordinateX", "0") or 0.0)
                    y_val = float(nr.get("_rlnCoordinateY", "0") or 0.0)
                    dx = round(ox_ang / eff_px)
                    dy = round(oy_ang / eff_px)
                    x_new = x_val - dx
                    y_new = y_val - dy
                    ox_new = ox_ang - dx * eff_px
                    oy_new = oy_ang - dy * eff_px
                    nr["_rlnCoordinateX"] = f"{x_new:.6f}"
                    nr["_rlnCoordinateY"] = f"{y_new:.6f}"
                    nr["_rlnOriginXAngst"] = f"{ox_new:.6f}"
                    nr["_rlnOriginYAngst"] = f"{oy_new:.6f}"
                else:
                    nr["_rlnOriginXAngst"] = f"{ox_ang:.6f}"
                    nr["_rlnOriginYAngst"] = f"{oy_ang:.6f}"
            for k in nr.keys():
                if k not in cols:
                    cols.append(k)
            clean_rows.append(nr)
        if "_rlnMicrographName" not in cols:
            cols.append("_rlnMicrographName")
        rows_by_stem[st] = clean_rows
        if skip_stems and st in skip_stems:
            continue
        # Omit _rlnOrigin* from temporary <stem>_coords.star consumed by WarpTools so it never
        # double-applies residual sub-pixel shifts (or crashes on legacy _rlnOriginX/Y).
        origin_strip_cols = {"_rlnOriginXAngst", "_rlnOriginYAngst", "_rlnOriginX", "_rlnOriginY"}
        warp_cols = [c for c in cols if c not in origin_strip_cols]
        warp_rows = [{k: v for k, v in nr.items() if k not in origin_strip_cols} for nr in clean_rows]
        write_star_blocks(stage_dir / f"{st}_coords.star", [StarBlock(name="", columns=warp_cols, rows=warp_rows)])

    orig_mic_by_stem = {st: r.get("_rlnMicrographName", f"{st}.mrc") for st, r in mic_by_stem.items()}
    return rows_by_stem, orig_mic_by_stem, in_optics


def run_extract(args: argparse.Namespace) -> int:
    """Extract particles via Warp movie-level extraction (--source movie) or fast RELION GPU (--source micrograph)."""
    in_mics = Path(args.in_mics)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caps = probe_warp_environment(explicit_bin=args.warp_bin, gpu_ids=args.gpu)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "extract",
                    "source": args.source,
                    "in_mics": str(in_mics),
                    "in_coords": args.in_coords,
                    "in_particles": args.in_particles,
                    "out_dir": str(out_dir),
                    "box_size": args.box_size,
                    "angpix_out": args.angpix_out,
                    "flip_phases": args.flip_phases,
                    "has_gain_fix": caps.has_gain_fix,
                },
                indent=2,
            )
        )
        return 0

    mic_blks = read_star_blocks(in_mics)
    mic_opt = mic_blks.get("optics")
    mic_tbl = get_primary_table(mic_blks, ("micrographs", "movies", ""))
    if mic_tbl is None or not mic_tbl.rows:
        raise ValueError(f"No micrographs found in {in_mics}")

    mic_by_stem: dict[str, dict[str, str]] = {}
    for r in mic_tbl.rows:
        mn = r.get("_rlnMicrographName", "")
        st = movie_stem(mn)
        if st in mic_by_stem and mic_by_stem[st].get("_rlnMicrographName") != mn:
            raise ValueError(f"Duplicate micrograph stem '{st}' in {in_mics}")
        mic_by_stem[st] = r
    opt_by_id = {r.get("_rlnOpticsGroup", "1"): r for r in (mic_opt.rows if mic_opt else [])}
    first_opt = resolve_uniform_warp_optics(
        mic_opt,
        mic_tbl.rows,
        pixel_keys=("_rlnMicrographOriginalPixelSize", "_rlnMicrographPixelSize"),
        check_ctf_params=False,
        context="relion_warp extract",
    )
    orig_px = float(first_opt.get("_rlnMicrographOriginalPixelSize") or first_opt.get("_rlnMicrographPixelSize") or 1.0)
    mic_px = float(first_opt.get("_rlnMicrographPixelSize") or orig_px)

    # Compute target box size & output pixel size cleanly
    box_extract = int(args.box_size)
    if args.rescale and int(args.rescale) > 0 and int(args.rescale) != box_extract:
        box_out = int(args.rescale)
        angpix_out = mic_px * (box_extract / float(box_out))
    elif args.angpix_out and float(args.angpix_out) > 0:
        angpix_out = float(args.angpix_out)
        box_out = box_extract
    else:
        angpix_out = mic_px
        box_out = box_extract

    # =========================================================================
    # Mode A: Micrograph-level fast GPU extraction via RELION-5 Neon
    # =========================================================================
    if args.source == "micrograph":
        relion_pre = _find_relion_preprocess()
        eff_out_box = box_out
        if box_out == box_extract and args.angpix_out and float(args.angpix_out) > mic_px * 1.001:
            eff_out_box = max(4, int(round(box_extract * mic_px / float(args.angpix_out) / 2.0)) * 2)
        raw_bg_r = max(4, int(round((args.diameter / 2.0) / max(1e-6, angpix_out))))
        max_bg_r = max(4, (eff_out_box // 2) - 2)
        bg_r = min(raw_bg_r, max_bg_r)
        if bg_r < raw_bg_r:
            print(
                f"[relion_warp extract] Clamped --bg_radius from {raw_bg_r} to {bg_r} px "
                f"for output box size {eff_out_box} px.",
                flush=True,
            )
        cmd = [
            str(relion_pre),
            "--i",
            str(in_mics),
            "--part_dir",
            str(out_dir) + "/",
            "--part_star",
            str(out_dir / "particles.star"),
            "--extract",
            "--extract_size",
            str(box_extract),
            "--bg_radius",
            str(bg_r),
            "--white_dust",
            "-1",
            "--black_dust",
            "-1",
            "--j",
            str(int(args.nr_threads)),
        ]
        if args.in_particles:
            cmd.extend(["--reextract_data_star", str(args.in_particles)])
            if not args.dont_center:
                cmd.append("--recenter")
        elif args.in_coords:
            cmd.extend(["--coord_list", str(args.in_coords)])
        if not args.dont_invert:
            cmd.append("--invert_contrast")
        if not args.dont_normalize:
            cmd.append("--norm")
        if bool(getattr(args, "only_do_unfinished", False)):
            cmd.append("--only_do_unfinished")
        if eff_out_box != box_extract:
            cmd.extend(["--scale", str(eff_out_box)])
        if caps.gpus:
            cmd.append("--gpu")
            if args.gpu:
                cmd.append(args.gpu)

        with TelemetryTracker("extract_micrograph", task_dir_local=True) as tel:
            print(f"[relion_warp extract] Extracting particles from aligned micrographs via relion_preprocess...", flush=True)
            p = run_subprocess_checked(cmd, env=_sanitized_env())
            if p.returncode != 0:
                raise RuntimeError(f"relion_preprocess micrograph extraction failed (rc={p.returncode})")

        pstar = out_dir / "particles.star"
        write_output_nodes_star(out_dir, [(relion_project_relpath(pstar), "ParticleGroupMetadata.star.relion")])
        if args.telemetry_json:
            Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
        print(f"[relion_warp extract] Micrograph extraction complete ({tel.wall_seconds:.1f}s) -> {pstar}")
        return 0

    # =========================================================================
    # Mode B: True Movie-Level Local-Motion + Dose-Weighted Extraction (WarpTools)
    # =========================================================================
    ensure_warp_runtime_ready(caps)

    warp_meta = discover_warp_meta_dir(in_mics, args.warp_meta_dir)
    if warp_meta is None:
        raise RuntimeError(
            f"Could not locate warp_meta/ from {in_mics}. Movie-level extraction requires Warp motion XMLs "
            "(run Warp Motion+CTF first, or pass --warp-meta-dir, or use --source micrograph)."
        )

    settings_override = getattr(args, "settings_override", None)
    if settings_override:
        settings_path = Path(settings_override)
        if not settings_path.is_file():
            raise FileNotFoundError(f"Explicit Warp settings override not found: {settings_path}")
    else:
        settings_candidates = [
            warp_meta / "warp_frameseries.settings",
            warp_meta / "align_and_ctf_frameseries.settings",
            warp_meta / "previous.settings",
        ]
        settings_path = next((p for p in settings_candidates if p.is_file()), None)
        if settings_path is None:
            raise FileNotFoundError(f"No Warp .settings file found in {warp_meta}")

    manifest_path = warp_meta / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    has_gain_ref = bool(manifest.get("gain_path"))

    out_particles_dir_override = getattr(args, "out_particles_dir", None)
    particles_out_dir = Path(out_particles_dir_override) if out_particles_dir_override else (out_dir / "Particles")
    particles_out_dir.mkdir(parents=True, exist_ok=True)
    raw_warp_star = out_dir / "warp_raw_particles.star"

    only_unfinished = bool(getattr(args, "only_do_unfinished", False))
    existing_rows_by_stem: dict[str, list[dict[str, str]]] = {}
    existing_cols: list[str] = []
    if only_unfinished and (out_dir / "particles.star").is_file():
        try:
            prev_blks = read_star_blocks(out_dir / "particles.star")
            prev_ptbl = get_primary_table(prev_blks, ("particles", ""))
            if prev_ptbl and prev_ptbl.rows:
                existing_cols = list(prev_ptbl.columns)
                for pr in prev_ptbl.rows:
                    img_n = pr.get("_rlnImageName", "")
                    pst = movie_stem(img_n.split("@", 1)[1]) if "@" in img_n else movie_stem(pr.get("_rlnMicrographName", ""))
                    if pst:
                        existing_rows_by_stem.setdefault(pst, []).append(dict(pr))
        except Exception:
            existing_rows_by_stem = {}
            existing_cols = []

    # Stage clean per-micrograph STARs (applying integer recentering on --reextract unless --dont_center)
    coord_stage = out_dir / "warp_extract_coords"
    rows_by_stem, orig_mic_by_stem, in_part_optics = _stage_per_micrograph_coord_stars(
        in_coords=args.in_coords,
        in_particles=args.in_particles,
        stage_dir=coord_stage,
        mic_by_stem=mic_by_stem,
        mic_px=mic_px,
        recenter=bool(args.in_particles and not args.dont_center),
    )
    n_total_coords = sum(len(v) for v in rows_by_stem.values())
    if n_total_coords == 0:
        shutil.rmtree(coord_stage, ignore_errors=True)
        if bool(getattr(args, "allow_empty", False)):
            print("[relion_warp extract] Zero matching particle coordinates in batch; skipping extraction.", flush=True)
            return 0
        raise RuntimeError("Zero matching particle coordinates found for input micrographs.")

    # Under --only_do_unfinished, skip stems whose .mrcs stack and prior particles.star rows are already complete
    reused_rows_by_stem: dict[str, list[dict[str, str]]] = {}
    active_rows_by_stem: dict[str, list[dict[str, str]]] = {}
    for st, srows in rows_by_stem.items():
        if (
            only_unfinished
            and st in existing_rows_by_stem
            and len(existing_rows_by_stem[st]) == len(srows)
            and verify_mrcs_integrity(particles_out_dir / f"{st}.mrcs", expected_particles=len(srows), expected_box=box_out)[0]
        ):
            reused_rows_by_stem[st] = existing_rows_by_stem[st]
            try:
                (coord_stage / f"{st}_coords.star").unlink()
            except OSError:
                pass
        else:
            active_rows_by_stem[st] = srows

    if only_unfinished and reused_rows_by_stem:
        print(
            f"[relion_warp extract] --only_do_unfinished: skipping {len(reused_rows_by_stem)} completed micrograph(s), "
            f"extracting {len(active_rows_by_stem)} remaining.",
            flush=True,
        )

    # Check whether <= dev41 gain-safe staging is needed
    need_gain_stage = False
    if has_gain_ref and not caps.has_gain_fix:
        if args.gain_safe_stage == "off":
            print(
                "[relion_warp extract] WARNING: --gain-safe-stage=off on WarpTools <= dev41 with gain reference! "
                "Particles will NOT be gain-corrected.",
                flush=True,
            )
        else:
            need_gain_stage = True
    elif args.gain_safe_stage == "force" and has_gain_ref:
        need_gain_stage = True

    gpu_ids = [g.logical_index for g in caps.gpus]
    perdevice = choose_safe_perdevice(caps.gpus, max(1, len(active_rows_by_stem)), "extract", args.perdevice)

    def _run_fs_export_once(
        active_settings: Path,
        active_proc_dir: Path,
        coord_dir: Path,
        star_out: Path,
        batch_stems: dict[str, list[dict[str, str]]],
        queue_dir: Path,
    ) -> StarBlock:
        n_batch_coords = sum(len(v) for v in batch_stems.values())
        cmd = [
            caps.warp_tools,
            "fs_export_particles",
            "--settings",
            str(active_settings),
            "--input",
            str(coord_dir),
            "--patterns",
            "*_coords.star",
            "--output",
            str(star_out),
            "--box",
            str(box_out),
            "--diameter",
            str(int(round(args.diameter))),
            "--averages",
            "--angpix_coords",
            f"{mic_px:.6f}",
            "--angpix_out",
            f"{angpix_out:.6f}",
            "--skip_first_frames",
            str(int(args.skip_first)),
            "--skip_last_frames",
            str(int(args.skip_last)),
            "--perdevice",
            str(int(perdevice)),
        ]
        if args.flip_phases:
            print(
                "[relion_warp extract] WARNING: --flip_phases pre-flips particle phases by sign(CTF). "
                "Standard RELION Refine3D/CtfRefine/Polish expect un-flipped particles (downstream "
                "relion_refine requires --ctf_phase_flipped when --flip_phases is used).",
                file=sys.stderr,
            )
            cmd.append("--flip_phases")
        if args.dont_invert:
            cmd.append("--dont_invert")
        if args.dont_normalize:
            cmd.append("--dont_normalize")
        # Always pass --dont_center during re-extraction: Python already applied RELION-exact
        # integer recentering (when not args.dont_center) or intentionally disabled it.
        if args.dont_center or args.in_particles:
            cmd.append("--dont_center")
        if args.keep_ctf:
            cmd.append("--keep_ctf")
        if gpu_ids:
            cmd.append("--device_list")
            cmd.extend(str(g) for g in gpu_ids)
        if caps.has_task_dir:
            queue_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--task_dir", str(queue_dir)])

        print(
            f"[relion_warp extract] Running WarpTools fs_export_particles "
            f"({n_batch_coords} particles across {len(batch_stems)} movie(s), box={box_out})...",
            flush=True,
        )
        p = run_subprocess_checked(cmd, env=_sanitized_env())
        if p.returncode != 0 and perdevice > 1:
            print("[relion_warp extract] Retrying fs_export_particles with --perdevice 1...", flush=True)
            idx_pd = cmd.index("--perdevice") + 1
            cmd[idx_pd] = "1"
            p = run_subprocess_checked(cmd, env=_sanitized_env())
        if p.returncode != 0:
            raise RuntimeError(f"WarpTools fs_export_particles failed (rc={p.returncode})")

        blks = read_star_blocks(star_out)
        ptbl = get_primary_table(blks, ("particles", ""))
        if ptbl is None or not ptbl.rows:
            raise RuntimeError(f"Warp fs_export_particles produced an empty STAR file: {star_out}")

        exported_count_by_stem: dict[str, int] = {}
        for pr in ptbl.rows:
            img_n = pr.get("_rlnImageName", "")
            pst = movie_stem(img_n.split("@", 1)[1]) if "@" in img_n else movie_stem(pr.get("_rlnMicrographName", ""))
            if pst:
                exported_count_by_stem[pst] = exported_count_by_stem.get(pst, 0) + 1

        # Verify every .mrcs stack is completely flushed and move cleanly into Extract/jobXXX/Particles/
        src_parts_dir = active_proc_dir / "particles"
        mrcs_prog = ProgressReporter("extract/verify-mrcs", len(batch_stems))
        for idx_r, (st, rows) in enumerate(batch_stems.items(), start=1):
            mrcs_prog.update(idx_r, st)
            if not rows:
                continue
            exp_n = exported_count_by_stem.get(st, 0)
            if exp_n <= 0:
                print(
                    f"[relion_warp extract] WARNING: WarpTools exported 0/{len(rows)} particles for '{st}' "
                    "(all particles dropped, e.g. near micrograph edge).",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            src_mrcs = src_parts_dir / f"{st}.mrcs"
            ok, reason = wait_for_mrcs_ready(src_mrcs, expected_particles=exp_n, expected_box=box_out, timeout_s=30.0)
            if not ok:
                raise RuntimeError(f"Particle stack integrity check failed for {st}: {reason}")
            dst_mrcs = particles_out_dir / f"{st}.mrcs"
            if src_mrcs.resolve() != dst_mrcs.resolve():
                atomic_copy_file(src_mrcs, dst_mrcs)
                try:
                    src_mrcs.unlink()
                except OSError:
                    pass

        return ptbl

    merged_w_cols: list[str] = []
    merged_w_rows: list[dict[str, str]] = []

    with TelemetryTracker("extract_movie", task_dir_local=caps.has_task_dir) as tel:
        with local_task_dir(args.scratch_dir, prefix="warp_ext_q_") as qdir:
            if not active_rows_by_stem:
                print("[relion_warp extract] --only_do_unfinished: all particle stacks already complete; skipping WarpTools.", flush=True)
            elif not need_gain_stage:
                w_ptbl = _run_fs_export_once(
                    active_settings=settings_path,
                    active_proc_dir=warp_meta,
                    coord_dir=coord_stage,
                    star_out=raw_warp_star,
                    batch_stems=active_rows_by_stem,
                    queue_dir=qdir / "queue",
                )
                merged_w_cols = list(w_ptbl.columns)
                merged_w_rows = list(w_ptbl.rows)
            else:
                # Bounded NVMe rolling-batch gain pre-application so <= dev41 never extracts raw un-gained frames
                # and never fills local NVMe on multi-TB datasets!
                _, max_stage_gb, min_free_gb, _ = parse_stage_movie_limits(args)
                gain_p = Path(manifest["gain_path"]).resolve()
                gain_rot = int(manifest.get("gain_rot", 0))
                gain_flip = int(manifest.get("gain_flip", 0))
                dose_pf = float(manifest.get("dose_per_frame", 1.0))
                bin_f = float(manifest.get("bin_factor", 1.0))

                stem_list = list(active_rows_by_stem.keys())
                raw_links_dir = warp_meta / "raw_links"
                raw_index: dict[str, Path] = {}
                if raw_links_dir.is_dir():
                    for entry in raw_links_dir.iterdir():
                        if entry.is_file() or entry.is_symlink():
                            raw_index.setdefault(entry.stem, entry)

                raw_src_by_stem: dict[str, Path] = {}
                est_bytes_by_stem: dict[str, int] = {}
                for st in stem_list:
                    rlink = raw_index.get(st)
                    if rlink is not None:
                        rsrc = rlink.resolve()
                        raw_src_by_stem[st] = rsrc
                        try:
                            nx, ny, nf = _probe_movie_dims(rsrc)
                            est_bytes_by_stem[st] = 1024 + 2 * nx * ny * nf
                        except Exception:
                            est_bytes_by_stem[st] = max(1, rsrc.stat().st_size) * 4
                    else:
                        est_bytes_by_stem[st] = 0

                print(
                    "[relion_warp extract] WarpTools <= dev41 detected with gain reference; "
                    f"staging gain-corrected movies in NVMe-bounded rolling batches (cap={max_stage_gb:.1f} GiB, "
                    f"min_free={min_free_gb:.1f} GiB).",
                    flush=True,
                )
                offset = 0
                b_idx = 0
                while offset < len(stem_list):
                    check_job_aborted()
                    b_stems, b_bytes, budget_bytes, free_bytes = select_next_staging_batch(
                        stem_list[offset:],
                        lambda s: est_bytes_by_stem.get(s, 0),
                        qdir,
                        max_count=0,
                        max_stage_gb=max_stage_gb,
                        min_free_gb=min_free_gb,
                    )
                    if not b_stems:
                        need_gib = est_bytes_by_stem.get(stem_list[offset], 0) / (1024**3)
                        free_gib = free_bytes / (1024**3)
                        raise RuntimeError(
                            f"Insufficient local NVMe scratch space for WarpTools <= dev41 gain-safe staging "
                            f"(need ~{need_gib:.2f} GiB for '{stem_list[offset]}', free={free_gib:.2f} GiB, "
                            f"reserve={min_free_gb:.1f} GiB). Upgrade to WarpTools >= main@8fb08e9b (native gain fix, "
                            "zero movie staging), pass a larger --scratch_dir, or lower --scratch-min-free-gb."
                        )
                    b_idx += 1
                    gain_stage_dir = qdir / f"gain_staged_b{b_idx:04d}"
                    raw_gdir = gain_stage_dir / "movies"
                    proc_gdir = gain_stage_dir / "proc"
                    b_coord_dir = gain_stage_dir / "coords"
                    raw_gdir.mkdir(parents=True, exist_ok=True)
                    proc_gdir.mkdir(parents=True, exist_ok=True)
                    b_coord_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        gain_prog = ProgressReporter(f"extract/gain-stage-b{b_idx}", len(b_stems))
                        staged_stems: list[str] = []
                        for idx_g, st in enumerate(b_stems, start=1):
                            gain_prog.update(idx_g, st)
                            xml_src = warp_meta / f"{st}.xml"
                            raw_src = raw_src_by_stem.get(st)
                            if not xml_src.is_file() or raw_src is None or not raw_src.is_file():
                                raise FileNotFoundError(
                                    f"Missing Warp XML or raw movie for gain-safe staging of '{st}' "
                                    f"(xml={xml_src.is_file()}, raw={raw_src})."
                                )
                            dst_m = raw_gdir / f"{st}.mrc"
                            try:
                                stage_gain_corrected_movie_streaming(
                                    raw_src,
                                    gain_p,
                                    dst_m,
                                    gain_flip_x=(gain_flip == 2),
                                    gain_flip_y=(gain_flip == 1),
                                    gain_rot_90=gain_rot,
                                    pixel_size=orig_px,
                                )
                            except OSError as exc:
                                if is_enospc_error(exc):
                                    raise RuntimeError(
                                        f"Local NVMe ran out of space (ENOSPC) during WarpTools <= dev41 gain-safe "
                                        f"staging of '{st}'. Upgrade to WarpTools >= main@8fb08e9b (native gain fix, "
                                        "zero movie staging) or provide a larger --scratch_dir."
                                    ) from exc
                                raise
                            shutil.copy2(xml_src, proc_gdir / f"{st}.xml")
                            cfile = coord_stage / f"{st}_coords.star"
                            if cfile.is_file():
                                shutil.copy2(cfile, b_coord_dir / cfile.name)
                            staged_stems.append(st)

                        b_settings = proc_gdir / "gain_safe.settings"
                        write_warp_settings_xml(
                            b_settings,
                            data_folder=str(raw_gdir.resolve()),
                            processing_folder=str(proc_gdir.resolve()),
                            extension="*.mrc",
                            pixel_size=orig_px,
                            bin_times=math.log2(max(1.0, bin_f)),
                            exposure_per_frame=dose_pf,
                            gain_path="",
                        )
                        b_star = gain_stage_dir / "batch_raw_particles.star"
                        b_ptbl = _run_fs_export_once(
                            active_settings=b_settings,
                            active_proc_dir=proc_gdir,
                            coord_dir=b_coord_dir,
                            star_out=b_star,
                            batch_stems={s: rows_by_stem[s] for s in staged_stems},
                            queue_dir=gain_stage_dir / "queue",
                        )
                        for col in b_ptbl.columns:
                            if col not in merged_w_cols:
                                merged_w_cols.append(col)
                        merged_w_rows.extend(b_ptbl.rows)
                    finally:
                        shutil.rmtree(gain_stage_dir, ignore_errors=True)
                    offset += len(b_stems)

    # Post-process Warp output STAR into strict RELION-5 (# version 50001) particles.star
    # Preserving multi-optics, exact micrograph names (for direct Polishing!), subset & pose columns,
    # residual/preserved particle translations, and setting rlnCtfDataAreCtfPremultiplied = 0.
    w_ptbl = StarBlock(name="particles", columns=merged_w_cols, rows=merged_w_rows)
    if not w_ptbl.rows and not reused_rows_by_stem:
        raise RuntimeError("Warp fs_export_particles produced an empty particle table.")

    # Build strict RELION-5 data_optics block (preserving multi-optics from input particles or micrographs)
    src_opt = in_part_optics if (in_part_optics and in_part_optics.rows) else mic_opt
    if src_opt and src_opt.rows:
        opt_cols = list(src_opt.columns)
        for req in (
            "_rlnOpticsGroupName",
            "_rlnOpticsGroup",
            "_rlnMicrographOriginalPixelSize",
            "_rlnMicrographPixelSize",
            "_rlnVoltage",
            "_rlnSphericalAberration",
            "_rlnAmplitudeContrast",
            "_rlnImagePixelSize",
            "_rlnImageSize",
            "_rlnImageDimensionality",
            "_rlnCtfDataAreCtfPremultiplied",
        ):
            if req not in opt_cols:
                opt_cols.append(req)
        out_opt_rows = []
        for idx_o, r in enumerate(src_opt.rows, start=1):
            nr = dict(r)
            og_id = nr.get("_rlnOpticsGroup", str(idx_o))
            nr["_rlnOpticsGroup"] = og_id
            nr.setdefault("_rlnOpticsGroupName", f"opticsGroup{og_id}")
            nr["_rlnMicrographOriginalPixelSize"] = f"{float(nr.get('_rlnMicrographOriginalPixelSize', orig_px)):.6f}"
            nr["_rlnMicrographPixelSize"] = f"{float(nr.get('_rlnMicrographPixelSize', mic_px)):.6f}"
            nr["_rlnImagePixelSize"] = f"{angpix_out:.6f}"
            nr["_rlnImageSize"] = str(box_out)
            nr["_rlnImageDimensionality"] = "2"
            nr["_rlnCtfDataAreCtfPremultiplied"] = "0"
            out_opt_rows.append(nr)
        out_opt_blk = StarBlock(name="optics", columns=opt_cols, rows=out_opt_rows)
    else:
        out_opt_blk = make_default_optics_block(
            pixel_size=angpix_out,
            original_pixel_size=orig_px,
            micrograph_pixel_size=mic_px,
            image_size=box_out,
            is_particles=True,
        )

    # Rewrite particle paths -> Extract/jobXXX/Particles/<stem>.mrcs and exact _rlnMicrographName for direct Polishing.
    # Strip legacy RELION-2/3 optics columns that belong exclusively in data_optics.
    legacy_drop = {"_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast", "_rlnDetectorPixelSize", "_rlnMagnification"}
    p_cols = [c for c in (w_ptbl.columns or existing_cols) if c not in legacy_drop]
    for col_e in existing_cols:
        if col_e not in legacy_drop and col_e not in p_cols:
            p_cols.append(col_e)
    for req_col in ("_rlnCoordinateX", "_rlnCoordinateY", "_rlnImageName", "_rlnMicrographName", "_rlnOpticsGroup", "_rlnDefocusU", "_rlnDefocusV", "_rlnDefocusAngle", "_rlnCtfMaxResolution", "_rlnCtfFigureOfMerit"):
        if req_col not in p_cols:
            p_cols.append(req_col)

    has_reextract_origins = bool(
        args.in_particles
        and any(
            ("_rlnOriginXAngst" in r or "_rlnOriginYAngst" in r)
            for srows in rows_by_stem.values()
            for r in srows
        )
    )
    if has_reextract_origins:
        for ocol in ("_rlnOriginXAngst", "_rlnOriginYAngst"):
            if ocol not in p_cols:
                p_cols.append(ocol)

    # Load FOM & optics group per micrograph
    fom_by_stem: dict[str, str] = {}
    og_by_stem: dict[str, str] = {}
    for st, mrow in mic_by_stem.items():
        og_by_stem[st] = mrow.get("_rlnOpticsGroup", "1")
        if mrow.get("_rlnCtfFigureOfMerit"):
            fom_by_stem[st] = mrow["_rlnCtfFigureOfMerit"]
        else:
            xml_p = warp_meta / f"{st}.xml"
            if xml_p.is_file():
                fom_by_stem[st] = f"{read_warp_movie_xml(xml_p).ctf_fom:.4f}"

    final_rows: list[dict[str, str]] = []
    for st in rows_by_stem.keys():
        if st in reused_rows_by_stem:
            final_rows.extend(reused_rows_by_stem[st])

    def _parse_xy(rec: dict[str, str]) -> tuple[float | None, float | None]:
        try:
            xs = rec.get("_rlnCoordinateX")
            ys = rec.get("_rlnCoordinateY")
            if xs is None or ys is None or xs == "" or ys == "":
                return None, None
            return float(xs), float(ys)
        except (TypeError, ValueError):
            return None, None

    staged_coords_by_stem: dict[str, list[tuple[float | None, float | None]]] = {
        st: [_parse_xy(sr) for sr in srows] for st, srows in rows_by_stem.items()
    }
    used_staged_by_stem: dict[str, set[int]] = {}
    for row in w_ptbl.rows:
        nr = {k: v for k, v in row.items() if k not in legacy_drop}
        img_name = nr.get("_rlnImageName", "")
        idx_0: int | None = None
        if "@" in img_name:
            idx_str, stack_str = img_name.split("@", 1)
            st = movie_stem(stack_str)
            dst_mrcs = particles_out_dir / f"{st}.mrcs"
            nr["_rlnImageName"] = f"{idx_str}@{relion_project_relpath(dst_mrcs)}"
            if idx_str.strip().isdigit():
                idx_0 = int(idx_str.strip()) - 1
        else:
            st = movie_stem(nr.get("_rlnMicrographName", ""))

        staged_list = rows_by_stem.get(st, [])
        staged_xy = staged_coords_by_stem.get(st, [])
        used_staged = used_staged_by_stem.setdefault(st, set())
        matched_src: dict[str, str] | None = None
        if staged_list:
            cx, cy = _parse_xy(nr)
            matched_idx: int | None = None
            if cx is not None and cy is not None:
                if idx_0 is not None and 0 <= idx_0 < len(staged_list) and idx_0 not in used_staged:
                    sx, sy = staged_xy[idx_0]
                    if sx is not None and sy is not None and math.hypot(cx - sx, cy - sy) <= 0.5:
                        matched_idx = idx_0
                if matched_idx is None:
                    best_idx: int | None = None
                    best_dist = math.inf
                    for j, (sx, sy) in enumerate(staged_xy):
                        if j in used_staged or sx is None or sy is None:
                            continue
                        d = math.hypot(cx - sx, cy - sy)
                        if d < best_dist:
                            best_dist = d
                            best_idx = j
                    if best_idx is not None and best_dist <= 0.5:
                        matched_idx = best_idx
                    elif best_idx is not None and best_dist <= 1.0:
                        matched_idx = best_idx
            if matched_idx is not None:
                used_staged.add(matched_idx)
                matched_src = staged_list[matched_idx]
            else:
                print(
                    f"[relion_warp extract] WARNING: Could not coordinate-match exported particle "
                    f"({nr.get('_rlnCoordinateX', '?')}, {nr.get('_rlnCoordinateY', '?')}) in '{st}' "
                    "to any unused staged particle within 1.0 px; skipping staged metadata restoration.",
                    file=sys.stderr,
                    flush=True,
                )

        if st in orig_mic_by_stem:
            nr["_rlnMicrographName"] = orig_mic_by_stem[st]

        # Restore exact staged coordinates (avoiding WarpTools F3 rounding loss)
        if matched_src is not None:
            if "_rlnCoordinateX" in matched_src:
                nr["_rlnCoordinateX"] = matched_src["_rlnCoordinateX"]
            if "_rlnCoordinateY" in matched_src:
                nr["_rlnCoordinateY"] = matched_src["_rlnCoordinateY"]

        # NEON-S1-07: Never let WarpTools' hardcoded "1" shadow multi-optics AFIS groups 2..N.
        matched_og = matched_src.get("_rlnOpticsGroup") if matched_src else None
        if args.in_particles and matched_og:
            nr["_rlnOpticsGroup"] = matched_og
        elif st in og_by_stem:
            nr["_rlnOpticsGroup"] = og_by_stem[st]
        else:
            nr["_rlnOpticsGroup"] = nr.get("_rlnOpticsGroup") or "1"

        # NEON-S1-08: Carry residual (when recentered) or preserved (when --dont_center) origins.
        if args.in_particles and matched_src is not None:
            if "_rlnOriginXAngst" in matched_src:
                nr["_rlnOriginXAngst"] = matched_src["_rlnOriginXAngst"]
            if "_rlnOriginYAngst" in matched_src:
                nr["_rlnOriginYAngst"] = matched_src["_rlnOriginYAngst"]

        if not nr.get("_rlnCtfFigureOfMerit"):
            nr["_rlnCtfFigureOfMerit"] = fom_by_stem.get(st, "0.0")
        final_rows.append(nr)

    out_star = out_dir / "particles.star"
    write_star_blocks(out_star, [out_opt_blk, StarBlock(name="particles", columns=p_cols, rows=final_rows)])
    # Clean staging files
    shutil.rmtree(coord_stage, ignore_errors=True)
    try:
        raw_warp_star.unlink()
    except OSError:
        pass

    write_output_nodes_star(out_dir, [(relion_project_relpath(out_star), "ParticleGroupMetadata.star.relion")])
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel.to_dict(), indent=2), encoding="utf-8")
    print(f"[relion_warp extract] Movie-level extraction complete: {len(final_rows)} particles ({tel.wall_seconds:.1f}s) -> {out_star}")
    return 0
