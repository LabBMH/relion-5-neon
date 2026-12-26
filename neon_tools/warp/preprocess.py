# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Single-round all-in-one Warp preprocessing (Motion + CTF + Dose-Weighting + Dual BoxNet2/3
Multi-Setting Sweeps + Optional Masked CTF + Optional Extraction) with NVMe-bounded rolling batches."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from .boxnet_mask import (
    _resolve_micrographs_from_star,
    _run_boxnet2_on_micrographs,
    _run_boxnet3_on_micrographs,
    _write_autopick_outputs,
    _write_warp_masks_star,
    finalize_boxnet_outputs,
    parse_pick_presets,
    run_boxnet,
)
from .env_probe import _sanitized_env, choose_safe_perdevice, ensure_warp_runtime_ready, probe_warp_environment
from .extract import run_extract
from .motion_ctf import (
    _prepare_warp_movie_links,
    _relion_gain_flags_to_warp,
    emit_relion_motion_and_ctf_stars,
    run_ctf,
)
from .perf_io import (
    ProgressReporter,
    TelemetryTracker,
    atomic_copy_file,
    check_job_aborted,
    has_explicit_local_scratch,
    is_enospc_error,
    local_task_dir,
    parse_stage_movie_limits,
    run_subprocess_checked,
    select_next_staging_batch,
)
from .star_io import (
    StarBlock,
    get_primary_table,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    resolve_uniform_warp_optics,
    write_output_nodes_star,
    write_star_blocks,
)


def _create_warp_settings(
    *,
    warp_tools: str,
    settings_path: Path,
    folder_data: Path,
    folder_processing: Path,
    ext_pat: str,
    orig_px: float,
    dose_per_frame: float,
    bin_times: float,
    gain_rel: str,
    flip_x: bool,
    flip_y: bool,
    transpose: bool,
    defect_rel: str,
    eer_grouping: int,
) -> None:
    cs_cmd = [
        warp_tools,
        "create_settings",
        "--output",
        str(settings_path),
        "--folder_data",
        str(folder_data.resolve()),
        "--folder_processing",
        str(folder_processing.resolve()),
        "--extension",
        ext_pat,
        "--angpix",
        f"{orig_px:.6f}",
        "--exposure",
        f"{-abs(float(dose_per_frame)):.6f}",
    ]
    if bin_times > 1e-6:
        cs_cmd.extend(["--bin", f"{bin_times:.6f}"])
    if gain_rel:
        cs_cmd.extend(["--gain_path", gain_rel])
        if flip_x:
            cs_cmd.append("--gain_flip_x")
        if flip_y:
            cs_cmd.append("--gain_flip_y")
        if transpose:
            cs_cmd.append("--gain_transpose")
    if defect_rel:
        cs_cmd.extend(["--defects_path", defect_rel])
    if ext_pat.lower().endswith(".eer"):
        cs_cmd.extend(["--eer_ngroups", str(-abs(int(eer_grouping)))])

    p_cs = run_subprocess_checked(cs_cmd, env=_sanitized_env())
    if p_cs.returncode != 0:
        raise RuntimeError(f"WarpTools create_settings failed (rc={p_cs.returncode})")


def _run_fs_motion_and_ctf(
    *,
    warp_tools: str,
    settings_path: Path,
    args: argparse.Namespace,
    voltage: float,
    cs: float,
    amp: float,
    perdevice: int,
    gpu_ids: Sequence[int],
    has_stack_resident: bool,
    has_task_dir: bool,
    queue_dir: Path,
    n_movies: int,
    label: str = "Stage 2",
) -> None:
    queue_dir.mkdir(parents=True, exist_ok=True)
    mc_cmd = [
        warp_tools,
        "fs_motion_and_ctf",
        "--settings",
        str(settings_path),
        "--m_grid",
        args.m_grid,
        "--c_window",
        str(int(args.c_window)),
        "--c_range_min",
        f"{args.c_range_min:.3f}",
        "--c_range_max",
        f"{args.c_range_max:.3f}",
        "--c_defocus_min",
        f"{args.c_defocus_min:.3f}",
        "--c_defocus_max",
        f"{args.c_defocus_max:.3f}",
        "--c_voltage",
        f"{int(round(voltage))}",
        "--c_cs",
        f"{cs:.4f}",
        "--c_amplitude",
        f"{amp:.4f}",
        "--out_averages",
        "--out_skip_first",
        str(int(args.skip_first)),
        "--out_skip_last",
        str(int(args.skip_last)),
        "--perdevice",
        str(int(perdevice)),
    ]
    if args.c_grid:
        cg = args.c_grid.strip()
        if not has_stack_resident and cg.count("x") == 1:
            cg = f"{cg}x1"
        mc_cmd.extend(["--c_grid", cg])
    if args.out_halves:
        mc_cmd.append("--out_average_halves")
    if gpu_ids:
        mc_cmd.append("--device_list")
        mc_cmd.extend(str(g) for g in gpu_ids)
    if has_task_dir:
        mc_cmd.extend(["--task_dir", str(queue_dir)])

    print(
        f"[relion_warp preprocess] [{label}] Running WarpTools fs_motion_and_ctf "
        f"({n_movies} movie(s), perdevice={perdevice})...",
        flush=True,
    )
    p_mc = run_subprocess_checked(mc_cmd, env=_sanitized_env())
    if p_mc.returncode != 0 and perdevice > 1:
        print("[relion_warp preprocess] Retrying fs_motion_and_ctf with --perdevice 1...", flush=True)
        idx_pd = mc_cmd.index("--perdevice") + 1
        mc_cmd[idx_pd] = "1"
        p_mc = run_subprocess_checked(mc_cmd, env=_sanitized_env())
    if p_mc.returncode != 0:
        raise RuntimeError(f"WarpTools fs_motion_and_ctf failed (rc={p_mc.returncode})")


def _copy_batch_masks_permanent(
    src_masks: dict[str, Path],
    dst_pick_mask_dir: Path,
    dst_warp_mask_dir: Path | None = None,
) -> dict[str, Path]:
    """Copy batch mask TIFFs out of ephemeral NVMe batch dir into permanent job directories."""
    dst_pick_mask_dir.mkdir(parents=True, exist_ok=True)
    if dst_warp_mask_dir is not None:
        dst_warp_mask_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for stem, src in src_masks.items():
        if not src.is_file():
            continue
        dst = dst_pick_mask_dir / src.name
        if src.resolve() != dst.resolve():
            atomic_copy_file(src, dst)
        if dst_warp_mask_dir is not None:
            wdst = dst_warp_mask_dir / src.name
            if dst.resolve() != wdst.resolve():
                atomic_copy_file(dst, wdst)
        out[stem] = dst
    return out


def _stage_or_link_batch(
    batch_rows: Sequence[dict[str, str]],
    b_raw_links: Path,
    b_cache: Path,
    *,
    stage_to_nvme: bool,
    batch_label: str,
) -> tuple[bool, int]:
    """Stage batch_rows into b_cache and symlink from b_raw_links, falling back to NAS on ENOSPC.

    Returns (staged_on_nvme, bytes_staged).
    """
    b_raw_links.mkdir(parents=True, exist_ok=True)
    if not stage_to_nvme:
        for r in batch_rows:
            src = Path(r["_rlnMicrographMovieName"]).resolve()
            link = b_raw_links / src.name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(src, link)
        return False, 0

    b_cache.mkdir(parents=True, exist_ok=True)
    stg_prog = ProgressReporter(f"preprocess/{batch_label}-stage", len(batch_rows))
    staged_bytes = 0
    try:
        for idx_s, r in enumerate(batch_rows, start=1):
            stg_prog.update(idx_s)
            src = Path(r["_rlnMicrographMovieName"]).resolve()
            dst = b_cache / src.name
            atomic_copy_file(src, dst)
            staged_bytes += dst.stat().st_size
            link = b_raw_links / src.name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(dst, link)
        return True, staged_bytes
    except OSError as exc:
        if not is_enospc_error(exc):
            raise
        print(
            f"[relion_warp preprocess] WARNING: Local NVMe hit out-of-space (ENOSPC) while staging {batch_label}; "
            "releasing partial cache and falling back to zero-copy NAS streaming for this batch.",
            flush=True,
        )
        shutil.rmtree(b_cache, ignore_errors=True)
        for r in batch_rows:
            src = Path(r["_rlnMicrographMovieName"]).resolve()
            link = b_raw_links / src.name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(src, link)
        return False, 0


def run_preprocess(args: argparse.Namespace) -> int:
    """Execute single-round Warp Motion + CTF + Picking (multi-setting) + Extraction in NVMe-bounded batches.

    Key NAS/IO & NVMe-safety design (100% result-identical):
    - When explicit NVMe scratch is configured (--scratch_dir or RELION_WARP_SCRATCH_DIR) AND movie-level
      extraction is enabled, processes movies in rolling micro-batches dynamically bounded by BOTH
      live shutil.disk_usage() free space (keeping >= --scratch-min-free-gb free, default 50 GiB) AND
      --scratch-max-gb (default 64 GiB) AND optional --batch-size (0 = auto byte budget).
    - Each rolling batch stages only its window, runs Motion+CTF -> BoxNet -> optional Masked CTF ->
      Movie-Level Extraction, then IMMEDIATELY deletes its NVMe raw_cache/ before the next batch begins —
      so even multi-TB movie datasets read each movie from NAS ONCE without ever filling local NVMe!
    - If local NVMe headroom is below the reserve (or hits ENOSPC mid-staging due to a concurrent job),
      automatically falls back to zero-copy NAS streaming (using --scratch_dir only for tiny --task_dir queues).
    """
    in_movies = Path(args.in_movies)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warp_meta = out_dir / "warp_meta"
    warp_meta.mkdir(parents=True, exist_ok=True)

    caps = probe_warp_environment(
        explicit_bin=args.warp_bin,
        boxnet3_model=args.boxnet3_model,
        boxnet2_model=args.boxnet2_model,
        gpu_ids=args.gpu,
    )
    presets = (
        parse_pick_presets(
            engine=args.picker,
            threshold=args.threshold,
            diameter=args.diameter,
            mask_distance=args.mask_distance,
            presets_spec=args.presets,
        )
        if args.picker != "none"
        else []
    )
    stage_enabled, max_stage_gb, min_free_gb, max_batch_count = parse_stage_movie_limits(args)
    want_local_stage = bool(
        stage_enabled
        and max_stage_gb > 0.0
        and has_explicit_local_scratch(args.scratch_dir)
        and args.do_extract
        and args.extract_source == "movie"
        and args.picker != "none"
        and (not args.gainref or caps.has_gain_fix)
    )

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "preprocess",
                    "in_movies": str(in_movies),
                    "out_dir": str(out_dir),
                    "picker": args.picker,
                    "presets": [p.__dict__ for p in presets],
                    "do_extract": args.do_extract,
                    "extract_source": args.extract_source,
                    "mask_ctf": args.mask_ctf,
                    "batch_size": max_batch_count,
                    "want_local_stage": want_local_stage,
                    "scratch_max_gb": max_stage_gb,
                    "scratch_min_free_gb": min_free_gb,
                    "has_stack_resident": caps.has_stack_resident,
                    "has_gain_fix": caps.has_gain_fix,
                },
                indent=2,
            )
        )
        return 0

    ensure_warp_runtime_ready(caps)

    blocks = read_star_blocks(in_movies)
    opt_blk = blocks.get("optics")
    mov_blk = get_primary_table(blocks, ("movies", "micrographs", ""))
    if mov_blk is None or not mov_blk.rows:
        raise ValueError(f"No movies found in {in_movies}")

    o0 = resolve_uniform_warp_optics(
        opt_blk,
        mov_blk.rows,
        pixel_keys=("_rlnMicrographOriginalPixelSize",),
        check_ctf_params=True,
        context="relion_warp preprocess",
    )
    orig_px = float(o0.get("_rlnMicrographOriginalPixelSize", "1.0") or 1.0)
    voltage = float(o0.get("_rlnVoltage", "300.0") or 300.0)
    cs = float(o0.get("_rlnSphericalAberration", "2.7") or 2.7)
    amp = float(o0.get("_rlnAmplitudeContrast", "0.07") or 0.07)

    raw_links = warp_meta / "raw_links"
    ext_pat, gain_rel, defect_rel, _ = _prepare_warp_movie_links(mov_blk.rows, raw_links, args.gainref, args.defect_file)
    flip_x, flip_y, transpose = _relion_gain_flags_to_warp(args.gain_rot, args.gain_flip)
    bin_times = math.log2(max(1.0, float(args.bin_factor)))

    settings_path = warp_meta / "warp_frameseries.settings"
    gpu_ids = [g.logical_index for g in caps.gpus]
    all_rows = list(mov_blk.rows)
    only_unfinished = bool(getattr(args, "only_do_unfinished", False))
    mc_pending_rows = (
        [
            r
            for r in all_rows
            if not (
                (warp_meta / f"{movie_stem(r.get('_rlnMicrographMovieName', ''))}.xml").is_file()
                and (warp_meta / "average" / f"{movie_stem(r.get('_rlnMicrographMovieName', ''))}.mrc").is_file()
            )
        ]
        if only_unfinished
        else list(all_rows)
    )
    if only_unfinished and len(mc_pending_rows) < len(all_rows):
        print(
            f"[relion_warp preprocess] --only_do_unfinished: skipping {len(all_rows) - len(mc_pending_rows)} "
            f"already motion-corrected movie(s), {len(mc_pending_rows)} remaining.",
            flush=True,
        )
    perdevice = choose_safe_perdevice(caps.gpus, max(1, len(mc_pending_rows)), "preprocess", args.perdevice)

    staging_batches = 0
    staging_fallback_nas = False
    peak_staged_bytes = 0
    output_nodes: list[tuple[str, str]] = []

    with TelemetryTracker("preprocess_single_round", task_dir_local=caps.has_task_dir) as tel:
        # Write permanent Warp settings pointing at NAS raw_links (always clean even if interrupted mid-run)
        print(f"[relion_warp preprocess] [Stage 1] Writing Warp settings for {len(all_rows)} movie(s)...", flush=True)
        _create_warp_settings(
            warp_tools=caps.warp_tools,
            settings_path=settings_path,
            folder_data=raw_links,
            folder_processing=warp_meta,
            ext_pat=ext_pat,
            orig_px=orig_px,
            dose_per_frame=args.dose_per_frame,
            bin_times=bin_times,
            gain_rel=gain_rel,
            flip_x=flip_x,
            flip_y=flip_y,
            transpose=transpose,
            defect_rel=defect_rel,
            eer_grouping=args.eer_grouping,
        )

        with local_task_dir(args.scratch_dir, prefix="warp_pp_q_") as qdir:
            if not want_local_stage:
                # =====================================================================
                # Path A: Zero-Copy NAS Streaming (0 movies copied to NVMe!)
                # =====================================================================
                if mc_pending_rows:
                    active_mc_settings = settings_path
                    unfin_links_dir = warp_meta / "raw_links_unfinished"
                    if len(mc_pending_rows) < len(all_rows):
                        if unfin_links_dir.exists():
                            shutil.rmtree(unfin_links_dir, ignore_errors=True)
                        _prepare_warp_movie_links(mc_pending_rows, unfin_links_dir, args.gainref, args.defect_file)
                        active_mc_settings = qdir / "warp_unfinished.settings"
                        _create_warp_settings(
                            warp_tools=caps.warp_tools,
                            settings_path=active_mc_settings,
                            folder_data=unfin_links_dir,
                            folder_processing=warp_meta,
                            ext_pat=ext_pat,
                            orig_px=orig_px,
                            dose_per_frame=args.dose_per_frame,
                            bin_times=bin_times,
                            gain_rel=gain_rel,
                            flip_x=flip_x,
                            flip_y=flip_y,
                            transpose=transpose,
                            defect_rel=defect_rel,
                            eer_grouping=args.eer_grouping,
                        )
                    try:
                        _run_fs_motion_and_ctf(
                            warp_tools=caps.warp_tools,
                            settings_path=active_mc_settings,
                            args=args,
                            voltage=voltage,
                            cs=cs,
                            amp=amp,
                            perdevice=perdevice,
                            gpu_ids=gpu_ids,
                            has_stack_resident=caps.has_stack_resident,
                            has_task_dir=caps.has_task_dir,
                            queue_dir=qdir / "mc",
                            n_movies=len(mc_pending_rows),
                            label="Stage 2",
                        )
                    finally:
                        if unfin_links_dir.exists():
                            shutil.rmtree(unfin_links_dir, ignore_errors=True)
                else:
                    print("[relion_warp preprocess] --only_do_unfinished: all movies already motion-corrected; skipping Stage 2.", flush=True)

                print("[relion_warp preprocess] [Stage 3] Emitting RELION-5 MotionCorr, CTF & Polishing STARs...", flush=True)
                corr_star, ctf_star, mc_pdf, _ = emit_relion_motion_and_ctf_stars(
                    movie_rows=all_rows,
                    in_optics=opt_blk,
                    warp_meta_dir=warp_meta,
                    out_dir=out_dir,
                    bin_factor=float(args.bin_factor),
                    dose_per_frame=float(args.dose_per_frame),
                    pre_exposure=float(args.pre_exposure),
                    gain_path=args.gainref,
                    gain_rot=int(args.gain_rot),
                    gain_flip=int(args.gain_flip),
                    defect_path=args.defect_file,
                    eer_grouping=int(args.eer_grouping),
                    start_frame=int(args.skip_first) + 1,
                    write_ctf_star=True,
                )

                output_nodes = [
                    (relion_project_relpath(corr_star), "MicrographGroupMetadata.star.relion.motioncorr"),
                    (relion_project_relpath(mc_pdf), "LogFile.pdf.relion.motioncorr"),
                ]
                if ctf_star and ctf_star.is_file():
                    output_nodes.append((relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"))

                ap_star: Path | None = None
                if args.picker != "none":
                    pick_dir = out_dir / "picking"
                    bn_args = argparse.Namespace(
                        in_mics=str(ctf_star or corr_star),
                        out_dir=str(pick_dir),
                        engine=args.picker,
                        boxnet3_model=args.boxnet3_model,
                        boxnet2_model=args.boxnet2_model,
                        diameter=args.diameter,
                        threshold=args.threshold,
                        mask_distance=args.mask_distance,
                        presets=args.presets,
                        negative=args.negative,
                        patchsize=512,
                        warp_bin=args.warp_bin,
                        gpu=args.gpu,
                        perdevice=args.perdevice,
                        scratch_dir=args.scratch_dir,
                        pipeline_control=None,
                        only_do_unfinished=only_unfinished,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                    rc_bn = run_boxnet(bn_args)
                    if rc_bn != 0:
                        return rc_bn
                    shutil.copy2(pick_dir / "autopick.star", out_dir / "autopick.star")
                    if (pick_dir / "warp_masks.star").is_file():
                        shutil.copy2(pick_dir / "warp_masks.star", out_dir / "warp_masks.star")
                    if (pick_dir / "pick_sweep_summary.tsv").is_file():
                        shutil.copy2(pick_dir / "pick_sweep_summary.tsv", out_dir / "pick_sweep_summary.tsv")
                    if (pick_dir / "pick_sweep_summary.json").is_file():
                        shutil.copy2(pick_dir / "pick_sweep_summary.json", out_dir / "pick_sweep_summary.json")
                    ap_star = out_dir / "autopick.star"
                    output_nodes.append((relion_project_relpath(ap_star), "MicrographCoordsGroup.star.relion.autopick"))
                    pick_pdf = pick_dir / "logfile.pdf"
                    if pick_pdf.is_file():
                        root_pick_pdf = out_dir / "picking_logfile.pdf"
                        shutil.copy2(pick_pdf, root_pick_pdf)
                        output_nodes.append((relion_project_relpath(root_pick_pdf), "LogFile.pdf.relion.autopick"))

                if args.mask_ctf:
                    mctf_args = argparse.Namespace(
                        in_mics=str(corr_star),
                        out_dir=str(out_dir / "masked_ctf"),
                        reuse_from_warp=False,
                        warp_meta_dir=str(warp_meta),
                        mask_ctf=True,
                        masks_star=str(out_dir / "warp_masks.star") if (out_dir / "warp_masks.star").is_file() else None,
                        mask_dir=str(warp_meta / "mask") if (warp_meta / "mask").is_dir() else None,
                        mask_engine="boxnet3" if args.picker in ("boxnet3", "both", "none") else "boxnet2",
                        boxnet3_model=args.boxnet3_model,
                        boxnet2_model=args.boxnet2_model,
                        feather_angst=40.0,
                        fill_mode="mean",
                        c_grid=args.c_grid,
                        c_range_min=args.c_range_min,
                        c_range_max=args.c_range_max,
                        c_defocus_min=args.c_defocus_min,
                        c_defocus_max=args.c_defocus_max,
                        c_window=args.c_window,
                        c_fit_phase=False,
                        ctffind_exe=None,
                        nr_threads=4,
                        warp_bin=args.warp_bin,
                        gpu=args.gpu,
                        perdevice=args.perdevice,
                        scratch_dir=args.scratch_dir,
                        pipeline_control=None,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                    rc_m = run_ctf(mctf_args)
                    if rc_m == 0:
                        corr_star, ctf_star, mc_pdf, _ = emit_relion_motion_and_ctf_stars(
                            movie_rows=all_rows,
                            in_optics=opt_blk,
                            warp_meta_dir=warp_meta,
                            out_dir=out_dir,
                            bin_factor=float(args.bin_factor),
                            dose_per_frame=float(args.dose_per_frame),
                            pre_exposure=float(args.pre_exposure),
                            gain_path=args.gainref,
                            gain_rot=int(args.gain_rot),
                            gain_flip=int(args.gain_flip),
                            defect_path=args.defect_file,
                            eer_grouping=int(args.eer_grouping),
                            start_frame=int(args.skip_first) + 1,
                            write_ctf_star=True,
                        )

                if args.do_extract and ap_star and ap_star.is_file():
                    ex_args = argparse.Namespace(
                        in_mics=str(ctf_star or corr_star),
                        in_coords=str(ap_star),
                        in_particles=None,
                        out_dir=str(out_dir),
                        source=args.extract_source,
                        warp_meta_dir=str(warp_meta),
                        box_size=args.box_size,
                        diameter=args.diameter,
                        angpix_out=args.angpix_out,
                        rescale=-1,
                        flip_phases=args.flip_phases,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=False,
                        keep_ctf=False,
                        skip_first=args.skip_first,
                        skip_last=args.skip_last,
                        gain_safe_stage="auto",
                        scratch_max_gb=max_stage_gb,
                        scratch_min_free_gb=min_free_gb,
                        nr_threads=4,
                        warp_bin=args.warp_bin,
                        gpu=args.gpu,
                        perdevice=args.perdevice,
                        scratch_dir=args.scratch_dir,
                        pipeline_control=None,
                        only_do_unfinished=only_unfinished,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                    rc_ex = run_extract(ex_args)
                    if rc_ex != 0:
                        return rc_ex
                    pstar = out_dir / "particles.star"
                    if pstar.is_file():
                        output_nodes.append((relion_project_relpath(pstar), "ParticleGroupMetadata.star.relion"))
            else:
                # =====================================================================
                # Path B: Bounded Rolling-Batch NVMe Staging (Multi-TB Safe!)
                # Each movie is read from NAS ONCE, processed end-to-end (Motion+CTF ->
                # BoxNet -> optional Masked CTF -> Movie Extract), and immediately evicted
                # from local NVMe before the next rolling window is staged.
                # =====================================================================
                bn3_presets = [p for p in presets if p.engine == "boxnet3"]
                bn2_presets = [p for p in presets if p.engine == "boxnet2"]
                if bn3_presets and not caps.boxnet3_model:
                    raise RuntimeError("BoxNet3 model (.pt) not found. Set RELION_WARP_MODEL_DIR or pass --boxnet3-model.")
                if bn2_presets and not caps.boxnet2_model:
                    raise RuntimeError("BoxNet2 model (.onnx/.pt) not found. Run `relion_warp boxnet2-import` or set --boxnet2-model.")

                # Write initial manifest so run_extract discovers gain_path / bin_factor / dose_per_frame in batch 1
                init_manifest = {
                    "warp_meta_dir": relion_project_relpath(warp_meta),
                    "n_micrographs": len(all_rows),
                    "bin_factor": float(args.bin_factor),
                    "dose_per_frame": float(args.dose_per_frame),
                    "gain_path": args.gainref,
                    "gain_rot": int(args.gain_rot),
                    "gain_flip": int(args.gain_flip),
                    "defect_path": args.defect_file,
                }
                (warp_meta / "manifest.json").write_text(json.dumps(init_manifest, indent=2), encoding="utf-8")

                pick_dir = out_dir / "picking"
                pick_mask_dir = pick_dir / "warp_meta" / "mask"
                pick_mask2_dir = pick_dir / "warp_meta" / "mask_boxnet2"
                warp_mask_dir = warp_meta / "mask"
                particles_out_dir = out_dir / "Particles"
                particles_out_dir.mkdir(parents=True, exist_ok=True)

                all_coords: dict[str, dict[str, list[tuple[float, float, float]]]] = {p.preset_id: {} for p in presets}
                bn3_masks: dict[str, Path] = {}
                bn3_pcts: dict[str, float] = {}
                bn2_masks: dict[str, Path] = {}
                bn2_pcts: dict[str, float] = {}

                merged_part_opt: StarBlock | None = None
                merged_part_cols: list[str] = []
                merged_part_rows: list[dict[str, str]] = []

                size_cache = {
                    r["_rlnMicrographMovieName"]: Path(r["_rlnMicrographMovieName"]).resolve().stat().st_size
                    for r in all_rows
                }

                offset = 0
                while offset < len(all_rows):
                    check_job_aborted()
                    batch_rows, batch_raw_bytes, budget_bytes, free_bytes = select_next_staging_batch(
                        all_rows[offset:],
                        lambda r: size_cache.get(r["_rlnMicrographMovieName"], 0),
                        qdir,
                        max_count=max_batch_count,
                        max_stage_gb=max_stage_gb,
                        min_free_gb=min_free_gb,
                    )
                    staging_batches += 1
                    b_label = f"batch-{staging_batches:03d}"

                    if not batch_rows:
                        # Local NVMe has insufficient headroom or cap < next movie -> zero-copy NAS fallback!
                        staging_fallback_nas = True
                        batch_rows = all_rows[offset:]
                        stage_this_batch = False
                        next_gib = size_cache.get(all_rows[offset]["_rlnMicrographMovieName"], 0) / (1024**3)
                        print(
                            f"[relion_warp preprocess] Local NVMe staging budget insufficient "
                            f"(free={free_bytes / (1024**3):.1f} GiB, reserve={min_free_gb:.1f} GiB, "
                            f"cap={max_stage_gb:.1f} GiB, budget={budget_bytes / (1024**3):.2f} GiB, "
                            f"next_movie={next_gib:.2f} GiB) — streaming remaining {len(batch_rows)} movie(s) "
                            "directly from NAS.",
                            flush=True,
                        )
                    else:
                        stage_this_batch = True
                        print(
                            f"[relion_warp preprocess] Rolling {b_label}: staging {len(batch_rows)} movie(s) "
                            f"({batch_raw_bytes / (1024**3):.2f} GiB <= budget {budget_bytes / (1024**3):.2f} GiB, "
                            f"free={free_bytes / (1024**3):.1f} GiB) [{offset + 1}..{offset + len(batch_rows)}/{len(all_rows)}]...",
                            flush=True,
                        )

                    b_dir = qdir / f"batch_{staging_batches:04d}"
                    b_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        b_raw_links = b_dir / "raw_links"
                        b_cache = b_dir / "raw_cache"
                        staged_ok, staged_bytes = _stage_or_link_batch(
                            batch_rows,
                            b_raw_links,
                            b_cache,
                            stage_to_nvme=stage_this_batch,
                            batch_label=b_label,
                        )
                        if stage_this_batch and not staged_ok:
                            staging_fallback_nas = True
                        peak_staged_bytes = max(peak_staged_bytes, staged_bytes)

                        b_settings = b_dir / "warp_frameseries.settings"
                        _create_warp_settings(
                            warp_tools=caps.warp_tools,
                            settings_path=b_settings,
                            folder_data=b_raw_links,
                            folder_processing=warp_meta,
                            ext_pat=ext_pat,
                            orig_px=orig_px,
                            dose_per_frame=args.dose_per_frame,
                            bin_times=bin_times,
                            gain_rel=gain_rel,
                            flip_x=flip_x,
                            flip_y=flip_y,
                            transpose=transpose,
                            defect_rel=defect_rel,
                            eer_grouping=args.eer_grouping,
                        )

                        b_perdevice = choose_safe_perdevice(caps.gpus, len(batch_rows), "preprocess", args.perdevice)
                        _run_fs_motion_and_ctf(
                            warp_tools=caps.warp_tools,
                            settings_path=b_settings,
                            args=args,
                            voltage=voltage,
                            cs=cs,
                            amp=amp,
                            perdevice=b_perdevice,
                            gpu_ids=gpu_ids,
                            has_stack_resident=caps.has_stack_resident,
                            has_task_dir=caps.has_task_dir,
                            queue_dir=b_dir / "mc_q",
                            n_movies=len(batch_rows),
                            label=f"{b_label}/motion-ctf",
                        )

                        # Emit per-batch STARs pointing to permanent out_dir/Movies/<stem>.mrc
                        b_meta_dir = b_dir / "meta"
                        b_corr_star, b_ctf_star, _, _ = emit_relion_motion_and_ctf_stars(
                            movie_rows=batch_rows,
                            in_optics=opt_blk,
                            warp_meta_dir=warp_meta,
                            out_dir=out_dir,
                            bin_factor=float(args.bin_factor),
                            dose_per_frame=float(args.dose_per_frame),
                            pre_exposure=float(args.pre_exposure),
                            gain_path=args.gainref,
                            gain_rot=int(args.gain_rot),
                            gain_flip=int(args.gain_flip),
                            defect_path=args.defect_file,
                            eer_grouping=int(args.eer_grouping),
                            start_frame=int(args.skip_first) + 1,
                            write_ctf_star=True,
                            write_pdf=False,
                            movies_dir_override=out_dir / "Movies",
                            star_out_dir=b_meta_dir,
                        )

                        b_mic_rows, b_opt_by_id, _ = _resolve_micrographs_from_star(b_ctf_star or b_corr_star)
                        b_bn_perdevice = choose_safe_perdevice(caps.gpus, len(b_mic_rows), "boxnet", args.perdevice)

                        b_bn3_masks: dict[str, Path] = {}
                        b_bn3_pcts: dict[str, float] = {}
                        b_bn2_masks: dict[str, Path] = {}
                        b_bn2_pcts: dict[str, float] = {}

                        if bn3_presets:
                            c3, m3_tmp, p3 = _run_boxnet3_on_micrographs(
                                mic_rows=b_mic_rows,
                                opt_by_id=b_opt_by_id,
                                warp_meta_dir=b_dir / "bn3_meta",
                                warp_tools=Path(caps.warp_tools),
                                model_path=Path(caps.boxnet3_model or ""),
                                presets=bn3_presets,
                                gpu_ids=gpu_ids,
                                perdevice=b_bn_perdevice,
                                negative=args.negative,
                                patchsize=512,
                                scratch_dir=str(b_dir / "bn3_q"),
                                has_task_dir=caps.has_task_dir,
                            )
                            for pid, stem_map in c3.items():
                                all_coords.setdefault(pid, {}).update(stem_map)
                            b_bn3_masks = _copy_batch_masks_permanent(m3_tmp, pick_mask_dir, warp_mask_dir)
                            b_bn3_pcts = p3
                            bn3_masks.update(b_bn3_masks)
                            bn3_pcts.update(p3)

                        if bn2_presets:
                            c2, m2_tmp, p2 = _run_boxnet2_on_micrographs(
                                mic_rows=b_mic_rows,
                                opt_by_id=b_opt_by_id,
                                warp_meta_dir=b_dir / "bn2_meta",
                                model_path=Path(caps.boxnet2_model or ""),
                                presets=bn2_presets,
                                gpu_id=(gpu_ids[0] if gpu_ids else None),
                                negative=args.negative,
                            )
                            for pid, stem_map in c2.items():
                                all_coords.setdefault(pid, {}).update(stem_map)
                            b_bn2_masks = _copy_batch_masks_permanent(
                                m2_tmp, pick_mask2_dir, (None if bn3_presets else warp_mask_dir)
                            )
                            b_bn2_pcts = p2
                            bn2_masks.update(b_bn2_masks)
                            bn2_pcts.update(p2)

                        # Optional contaminant-masked CTF on batch (updates warp_meta/<stem>.xml in-place!)
                        if args.mask_ctf:
                            b_primary_masks = b_bn3_masks if b_bn3_masks else b_bn2_masks
                            b_primary_pcts = b_bn3_pcts if b_bn3_pcts else b_bn2_pcts
                            b_masks_star = _write_warp_masks_star(
                                b_dir / "warp_masks.star", b_mic_rows, b_primary_masks, b_primary_pcts
                            )
                            mctf_out = out_dir / "masked_ctf"
                            shutil.rmtree(mctf_out / "warp_masked_ctf_meta", ignore_errors=True)
                            mctf_args = argparse.Namespace(
                                in_mics=str(b_corr_star),
                                out_dir=str(mctf_out),
                                reuse_from_warp=False,
                                warp_meta_dir=str(warp_meta),
                                mask_ctf=True,
                                masks_star=str(b_masks_star),
                                mask_dir=str(warp_mask_dir) if warp_mask_dir.is_dir() else None,
                                mask_engine="boxnet3" if args.picker in ("boxnet3", "both", "none") else "boxnet2",
                                boxnet3_model=args.boxnet3_model,
                                boxnet2_model=args.boxnet2_model,
                                feather_angst=40.0,
                                fill_mode="mean",
                                c_grid=args.c_grid,
                                c_range_min=args.c_range_min,
                                c_range_max=args.c_range_max,
                                c_defocus_min=args.c_defocus_min,
                                c_defocus_max=args.c_defocus_max,
                                c_window=args.c_window,
                                c_fit_phase=False,
                                ctffind_exe=None,
                                nr_threads=4,
                                warp_bin=args.warp_bin,
                                gpu=args.gpu,
                                perdevice=args.perdevice,
                                scratch_dir=str(b_dir / "mctf_q"),
                                pipeline_control=None,
                                neon_dry_run=False,
                                telemetry_json=None,
                            )
                            rc_m = run_ctf(mctf_args)
                            if rc_m == 0:
                                b_corr_star, b_ctf_star, _, _ = emit_relion_motion_and_ctf_stars(
                                    movie_rows=batch_rows,
                                    in_optics=opt_blk,
                                    warp_meta_dir=warp_meta,
                                    out_dir=out_dir,
                                    bin_factor=float(args.bin_factor),
                                    dose_per_frame=float(args.dose_per_frame),
                                    pre_exposure=float(args.pre_exposure),
                                    gain_path=args.gainref,
                                    gain_rot=int(args.gain_rot),
                                    gain_flip=int(args.gain_flip),
                                    defect_path=args.defect_file,
                                    eer_grouping=int(args.eer_grouping),
                                    start_frame=int(args.skip_first) + 1,
                                    write_ctf_star=True,
                                    write_pdf=False,
                                    movies_dir_override=out_dir / "Movies",
                                    star_out_dir=b_meta_dir,
                                )

                        # Extract particles for batch directly from hot NVMe b_cache (ZERO second NAS read!)
                        primary_id = presets[0].preset_id
                        b_pick_coords = {
                            movie_stem(r["_rlnMicrographName"]): all_coords[primary_id].get(
                                movie_stem(r["_rlnMicrographName"]), []
                            )
                            for r in b_mic_rows
                        }
                        b_ap_star, _ = _write_autopick_outputs(
                            b_dir / "pick",
                            b_mic_rows,
                            b_pick_coords,
                            coords_subdir="coords",
                            autopick_star_name="autopick.star",
                            create_manual_links=False,
                        )
                        b_ext_dir = b_dir / "extract"
                        ex_args = argparse.Namespace(
                            in_mics=str(b_ctf_star or b_corr_star),
                            in_coords=str(b_ap_star),
                            in_particles=None,
                            out_dir=str(b_ext_dir),
                            out_particles_dir=str(particles_out_dir),
                            settings_override=str(b_settings),
                            allow_empty=True,
                            source="movie",
                            warp_meta_dir=str(warp_meta),
                            box_size=args.box_size,
                            diameter=args.diameter,
                            angpix_out=args.angpix_out,
                            rescale=-1,
                            flip_phases=args.flip_phases,
                            dont_invert=False,
                            dont_normalize=False,
                            dont_center=False,
                            keep_ctf=False,
                            skip_first=args.skip_first,
                            skip_last=args.skip_last,
                            gain_safe_stage="auto",
                            scratch_max_gb=max_stage_gb,
                            scratch_min_free_gb=min_free_gb,
                            nr_threads=4,
                            warp_bin=args.warp_bin,
                            gpu=args.gpu,
                            perdevice=args.perdevice,
                            scratch_dir=str(b_dir / "ext_q"),
                            pipeline_control=None,
                            neon_dry_run=False,
                            telemetry_json=None,
                        )
                        rc_ex = run_extract(ex_args)
                        if rc_ex != 0:
                            return rc_ex
                        b_pstar = b_ext_dir / "particles.star"
                        if b_pstar.is_file():
                            p_blks = read_star_blocks(b_pstar)
                            if merged_part_opt is None and p_blks.get("optics") is not None:
                                merged_part_opt = p_blks["optics"]
                            ptbl = get_primary_table(p_blks, ("particles", ""))
                            if ptbl and ptbl.rows:
                                for col in ptbl.columns:
                                    if col not in merged_part_cols:
                                        merged_part_cols.append(col)
                                merged_part_rows.extend(ptbl.rows)
                    finally:
                        # Immediately evict batch raw_cache from NVMe before the next batch starts!
                        shutil.rmtree(b_dir, ignore_errors=True)

                    offset += len(batch_rows)

                # Final consolidation ONCE across ALL movies (identical outputs to non-batched execution!)
                print(
                    f"[relion_warp preprocess] [Consolidate] Finalizing STARs & reports across {len(all_rows)} movie(s) "
                    f"({staging_batches} rolling batch(es), peak_staged={peak_staged_bytes / (1024**3):.2f} GiB)...",
                    flush=True,
                )
                corr_star, ctf_star, mc_pdf, _ = emit_relion_motion_and_ctf_stars(
                    movie_rows=all_rows,
                    in_optics=opt_blk,
                    warp_meta_dir=warp_meta,
                    out_dir=out_dir,
                    bin_factor=float(args.bin_factor),
                    dose_per_frame=float(args.dose_per_frame),
                    pre_exposure=float(args.pre_exposure),
                    gain_path=args.gainref,
                    gain_rot=int(args.gain_rot),
                    gain_flip=int(args.gain_flip),
                    defect_path=args.defect_file,
                    eer_grouping=int(args.eer_grouping),
                    start_frame=int(args.skip_first) + 1,
                    write_ctf_star=True,
                    write_pdf=True,
                )
                output_nodes = [
                    (relion_project_relpath(corr_star), "MicrographGroupMetadata.star.relion.motioncorr"),
                    (relion_project_relpath(mc_pdf), "LogFile.pdf.relion.motioncorr"),
                ]
                if ctf_star and ctf_star.is_file():
                    output_nodes.append((relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"))

                all_mic_rows, all_opt_by_id, _ = _resolve_micrographs_from_star(ctf_star or corr_star)
                if args.mask_ctf:
                    shutil.rmtree(out_dir / "masked_ctf" / "warp_masked_ctf_meta", ignore_errors=True)
                ap_pick_path, masks_star_pick, pick_pdf, _ = finalize_boxnet_outputs(
                    out_dir=pick_dir,
                    mic_rows=all_mic_rows,
                    opt_by_id=all_opt_by_id,
                    presets=presets,
                    all_coords=all_coords,
                    bn3_masks=bn3_masks,
                    bn3_pcts=bn3_pcts,
                    bn2_masks=bn2_masks,
                    bn2_pcts=bn2_pcts,
                    engine=args.picker,
                    threshold=args.threshold,
                    diameter=args.diameter,
                    mask_distance=args.mask_distance,
                    telemetry_dict=tel.to_dict(),
                )
                shutil.copy2(ap_pick_path, out_dir / "autopick.star")
                if masks_star_pick.is_file():
                    shutil.copy2(masks_star_pick, out_dir / "warp_masks.star")
                if (pick_dir / "pick_sweep_summary.tsv").is_file():
                    shutil.copy2(pick_dir / "pick_sweep_summary.tsv", out_dir / "pick_sweep_summary.tsv")
                if (pick_dir / "pick_sweep_summary.json").is_file():
                    shutil.copy2(pick_dir / "pick_sweep_summary.json", out_dir / "pick_sweep_summary.json")
                output_nodes.append((relion_project_relpath(out_dir / "autopick.star"), "MicrographCoordsGroup.star.relion.autopick"))
                if pick_pdf.is_file():
                    root_pick_pdf = out_dir / "picking_logfile.pdf"
                    shutil.copy2(pick_pdf, root_pick_pdf)
                    output_nodes.append((relion_project_relpath(root_pick_pdf), "LogFile.pdf.relion.autopick"))

                if not merged_part_rows or merged_part_opt is None:
                    raise RuntimeError("Zero matching particle coordinates found across all rolling batches.")
                pstar = out_dir / "particles.star"
                write_star_blocks(
                    pstar,
                    [merged_part_opt, StarBlock(name="particles", columns=merged_part_cols, rows=merged_part_rows)],
                )
                output_nodes.append((relion_project_relpath(pstar), "ParticleGroupMetadata.star.relion"))

    write_output_nodes_star(out_dir, output_nodes)
    tel_payload = tel.to_dict()
    tel_payload.update(
        {
            "staging_batches": staging_batches,
            "staging_fallback_nas": staging_fallback_nas,
            "peak_staged_gib": round(peak_staged_bytes / (1024**3), 4),
        }
    )
    if args.telemetry_json:
        Path(args.telemetry_json).write_text(json.dumps(tel_payload, indent=2), encoding="utf-8")
    print(f"[relion_warp preprocess] Single-round pipeline complete in {tel.wall_seconds:.1f}s -> {out_dir}")
    return 0
