# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Direct import of external Windows Warp 1.0.9 or standalone Linux WarpTools folders into RELION-5
for immediate Refine3D, CtfRefine, and Bayesian Polishing with zero forced re-extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from .motion_ctf import _probe_movie_dims
from .perf_io import ProgressReporter
from .reporting import write_motion_ctf_pdf
from .star_io import (
    StarBlock,
    get_primary_table,
    make_default_optics_block,
    movie_stem,
    read_star_blocks,
    relion_project_relpath,
    resolve_uniform_warp_optics,
    write_output_nodes_star,
    write_polishing_micrograph_star,
    write_star_blocks,
)
from .xml_bridge import read_warp_movie_xml


def run_import_polish(args: argparse.Namespace) -> int:
    """Import an external Warp folder (*.xml + average/*.mrc) + raw movies directly into RELION-5 Polishing."""
    warp_dir = Path(args.warp_dir).resolve()
    movies_dir = Path(args.movies_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    movies_out = out_dir / "Movies"
    movies_out.mkdir(parents=True, exist_ok=True)

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "subcommand": "import-polish",
                    "warp_dir": str(warp_dir),
                    "movies_dir": str(movies_dir),
                    "out_dir": str(out_dir),
                    "in_particles": args.in_particles,
                },
                indent=2,
            )
        )
        return 0

    xml_files = sorted(warp_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No Warp per-movie .xml files found in {warp_dir}")

    # Index raw movies by stem
    movie_by_stem: dict[str, Path] = {}
    for ext in ("*.tif", "*.tiff", "*.mrc", "*.mrcs", "*.eer"):
        for mf in movies_dir.glob(ext):
            movie_by_stem.setdefault(mf.stem, mf)

    orig_px = float(args.angpix)
    bin_f = float(args.bin_factor)
    mic_px = orig_px * bin_f

    # Pre-read input movies STAR (if provided) and input particles STAR (if provided) to recover
    # multi-optics groups, per-micrograph optics assignments, and recorded microscope optics.
    in_movies_arg = getattr(args, "in_movies", None)
    m_in: Path | None = Path(in_movies_arg) if in_movies_arg else None
    m_opt: StarBlock | None = None
    og_by_stem: dict[str, str] = {}
    star_voltage: float | None = None
    star_cs: float | None = None
    star_amp: float | None = None
    star_premul: str | None = None

    if m_in is not None:
        m_blks = read_star_blocks(m_in)
        m_opt = m_blks.get("optics")
        m_tbl = get_primary_table(m_blks, ("movies", "micrographs", ""))
        if m_tbl and m_tbl.rows:
            for mr in m_tbl.rows:
                mname = mr.get("_rlnMicrographMovieName") or mr.get("_rlnMicrographName", "")
                if mname and mr.get("_rlnOpticsGroup"):
                    og_by_stem[movie_stem(mname)] = str(mr["_rlnOpticsGroup"]).strip()
            if m_opt and m_opt.rows:
                m_o0 = resolve_uniform_warp_optics(
                    m_opt,
                    m_tbl.rows,
                    pixel_keys=("_rlnMicrographOriginalPixelSize", "_rlnMicrographPixelSize"),
                    check_ctf_params=False,
                    context="relion_warp import-polish",
                )
                if m_o0.get("_rlnVoltage"):
                    star_voltage = float(m_o0["_rlnVoltage"])
                if m_o0.get("_rlnSphericalAberration"):
                    star_cs = float(m_o0["_rlnSphericalAberration"])
                if m_o0.get("_rlnAmplitudeContrast"):
                    star_amp = float(m_o0["_rlnAmplitudeContrast"])

    p_in: Path | None = Path(args.in_particles) if args.in_particles else None
    p_opt: StarBlock | None = None
    p_tbl: StarBlock | None = None
    if p_in is not None:
        p_blks = read_star_blocks(p_in)
        p_opt = p_blks.get("optics")
        p_tbl = get_primary_table(p_blks, ("particles", ""))
        if p_tbl is None or not p_tbl.rows:
            raise ValueError(f"No particles found in {p_in}")
        for pr in p_tbl.rows:
            mname = pr.get("_rlnMicrographName", "")
            if mname and pr.get("_rlnOpticsGroup"):
                og_by_stem.setdefault(movie_stem(mname), str(pr["_rlnOpticsGroup"]).strip())
        if p_opt and p_opt.rows:
            p_o0_pre = resolve_uniform_warp_optics(
                p_opt,
                p_tbl.rows,
                pixel_keys=("_rlnImagePixelSize", "_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize"),
                check_ctf_params=False,
                context="relion_warp import-polish",
            )
            if star_voltage is None and p_o0_pre.get("_rlnVoltage"):
                star_voltage = float(p_o0_pre["_rlnVoltage"])
            if star_cs is None and p_o0_pre.get("_rlnSphericalAberration"):
                star_cs = float(p_o0_pre["_rlnSphericalAberration"])
            if star_amp is None and p_o0_pre.get("_rlnAmplitudeContrast"):
                star_amp = float(p_o0_pre["_rlnAmplitudeContrast"])
            if p_o0_pre.get("_rlnCtfDataAreCtfPremultiplied") is not None:
                star_premul = str(p_o0_pre["_rlnCtfDataAreCtfPremultiplied"])
        else:
            r0 = p_tbl.rows[0]
            if star_voltage is None and r0.get("_rlnVoltage"):
                star_voltage = float(r0["_rlnVoltage"])
            if star_cs is None and r0.get("_rlnSphericalAberration"):
                star_cs = float(r0["_rlnSphericalAberration"])
            if star_amp is None and r0.get("_rlnAmplitudeContrast"):
                star_amp = float(r0["_rlnAmplitudeContrast"])
            if r0.get("_rlnCtfDataAreCtfPremultiplied") is not None:
                star_premul = str(r0["_rlnCtfDataAreCtfPremultiplied"])

    xml_voltage: float | None = None
    xml_cs: float | None = None
    xml_amp: float | None = None
    for xml_p in xml_files:
        if xml_p.stem in movie_by_stem and (warp_dir / "average" / f"{xml_p.stem}.mrc").is_file():
            m0 = read_warp_movie_xml(xml_p)
            xml_voltage = float(m0.voltage_kv)
            xml_cs = float(m0.cs_mm)
            xml_amp = float(m0.amplitude_contrast)
            break

    def _resolve_optic(cli_val: float | None, star_val: float | None, xml_val: float | None, fallback: float, name: str) -> float:
        if star_val is not None and xml_val is not None and abs(star_val - xml_val) > 1e-4 * max(1.0, abs(xml_val)):
            print(
                f"WARNING [relion_warp import-polish]: Particle STAR {name}={star_val:g} differs from "
                f"Warp XML {name}={xml_val:g}; preferring STAR value unless --{name} is passed.",
                file=sys.stderr,
                flush=True,
            )
        recorded = star_val if star_val is not None else xml_val
        if cli_val is not None:
            if recorded is not None and abs(float(cli_val) - recorded) > 1e-4 * max(1.0, abs(recorded)):
                print(
                    f"WARNING [relion_warp import-polish]: CLI --{name}={cli_val:g} overrides recorded value ({recorded:g}).",
                    file=sys.stderr,
                    flush=True,
                )
            return float(cli_val)
        return recorded if recorded is not None else fallback

    eff_voltage = _resolve_optic(args.voltage, star_voltage, xml_voltage, 300.0, "voltage")
    eff_cs = _resolve_optic(args.cs, star_cs, xml_cs, 2.7, "cs")
    eff_amp = _resolve_optic(args.amplitude_contrast, star_amp, xml_amp, 0.07, "amplitude-contrast")

    # Propagate multi-optics data_optics from --in-movies or --in-particles when provided
    src_mic_opt = m_opt if (m_opt and m_opt.rows) else (p_opt if (p_opt and p_opt.rows) else None)
    if src_mic_opt is not None:
        particle_only_cols = {
            "_rlnImagePixelSize",
            "_rlnImageSize",
            "_rlnImageDimensionality",
            "_rlnCtfDataAreCtfPremultiplied",
        }
        mic_opt_cols = [c for c in src_mic_opt.columns if c not in particle_only_cols]
        for req in (
            "_rlnOpticsGroupName",
            "_rlnOpticsGroup",
            "_rlnMicrographOriginalPixelSize",
            "_rlnMicrographPixelSize",
            "_rlnVoltage",
            "_rlnSphericalAberration",
            "_rlnAmplitudeContrast",
        ):
            if req not in mic_opt_cols:
                mic_opt_cols.append(req)
        mic_opt_rows: list[dict[str, str]] = []
        for idx_o, orow in enumerate(src_mic_opt.rows, start=1):
            nr = {k: v for k, v in orow.items() if k not in particle_only_cols}
            og_id = str(nr.get("_rlnOpticsGroup", str(idx_o))).strip() or str(idx_o)
            nr["_rlnOpticsGroup"] = og_id
            nr.setdefault("_rlnOpticsGroupName", f"opticsGroup{og_id}")
            nr["_rlnMicrographOriginalPixelSize"] = f"{float(nr.get('_rlnMicrographOriginalPixelSize', orig_px)):.6f}"
            nr["_rlnMicrographPixelSize"] = f"{mic_px:.6f}"
            if args.voltage is not None:
                nr["_rlnVoltage"] = f"{eff_voltage:.6f}"
            else:
                nr.setdefault("_rlnVoltage", f"{eff_voltage:.6f}")
            if args.cs is not None:
                nr["_rlnSphericalAberration"] = f"{eff_cs:.6f}"
            else:
                nr.setdefault("_rlnSphericalAberration", f"{eff_cs:.6f}")
            if args.amplitude_contrast is not None:
                nr["_rlnAmplitudeContrast"] = f"{eff_amp:.6f}"
            else:
                nr.setdefault("_rlnAmplitudeContrast", f"{eff_amp:.6f}")
            mic_opt_rows.append(nr)
        opt_blk = StarBlock(name="optics", columns=mic_opt_cols, rows=mic_opt_rows)
        default_og_id = mic_opt_rows[0]["_rlnOpticsGroup"]
    else:
        opt_blk = make_default_optics_block(
            pixel_size=mic_px,
            original_pixel_size=orig_px,
            voltage=eff_voltage,
            cs=eff_cs,
            amplitude_contrast=eff_amp,
            micrograph_pixel_size=mic_px,
            is_particles=False,
        )
        default_og_id = "1"

    cli_eer_grouping = int(getattr(args, "eer_grouping", 0) or 0)
    cli_eer_upsampling = int(getattr(args, "eer_upsampling", 0) or 0)

    corr_rows = []
    ctf_rows = []
    mic_rel_by_stem: dict[str, str] = {}
    tot_motions, early_motions, defocus_ums, astigs, ctf_res, mask_pcts = [], [], [], [], [], []

    prog_ip = ProgressReporter("import-polish", len(xml_files))
    for idx_x, xml_p in enumerate(xml_files, start=1):
        prog_ip.update(idx_x, xml_p.stem)
        stem = xml_p.stem
        raw_movie = movie_by_stem.get(stem)
        if raw_movie is None:
            continue
        avg_src = warp_dir / "average" / f"{stem}.mrc"
        if not avg_src.is_file():
            continue

        is_eer = raw_movie.suffix.lower() == ".eer"
        eff_eer_grp = (cli_eer_grouping if cli_eer_grouping > 0 else 40) if is_eer else 0
        eff_eer_up = (cli_eer_upsampling if cli_eer_upsampling > 0 else 1) if is_eer else 0

        meta = read_warp_movie_xml(xml_p)
        nx, ny, n_frames = _probe_movie_dims(raw_movie, eer_grouping=(eff_eer_grp or 40))
        if is_eer and eff_eer_up > 1:
            nx <<= (eff_eer_up - 1)
            ny <<= (eff_eer_up - 1)
        if args.n_frames and args.n_frames > 0:
            n_frames = int(args.n_frames)
        if n_frames < 3:
            print(
                f"WARNING [relion_warp import-polish]: Skipping truncated movie '{raw_movie}' "
                f"(only {n_frames} frame(s), < 3 required).",
                file=sys.stderr,
                flush=True,
            )
            continue

        mic_link = movies_out / f"{stem}.mrc"
        if mic_link.is_symlink() and not mic_link.exists():
            mic_link.unlink()
        if not mic_link.exists():
            os.symlink(avg_src, mic_link)
        mic_rel = relion_project_relpath(mic_link)
        mic_rel_by_stem[stem] = mic_rel
        mic_og = og_by_stem.get(stem, default_og_id)

        shifts_px = meta.global_shifts_unbinned_px(n_frames=n_frames, original_pixel_size=orig_px, start_frame=1)
        tot_m, early_m, late_m = meta.motion_summary_angst(n_frames=n_frames)

        pol_star = movies_out / f"{stem}.star"
        write_polishing_micrograph_star(
            pol_star,
            width=nx,
            height=ny,
            n_frames=n_frames,
            movie_name=relion_project_relpath(raw_movie),
            gain_name=relion_project_relpath(args.gainref) if args.gainref else "",
            defect_name=relion_project_relpath(args.defect_file) if args.defect_file else "",
            binning=bin_f,
            original_pixel_size=orig_px,
            dose_rate=float(args.dose_per_frame),
            pre_exposure=float(args.pre_exposure),
            voltage=eff_voltage,
            start_frame=1,
            global_shifts_px=shifts_px,
            eer_upsampling=eff_eer_up,
            eer_grouping=eff_eer_grp,
        )
        corr_rows.append(
            {
                "_rlnMicrographName": mic_rel,
                "_rlnMicrographMetadata": relion_project_relpath(pol_star),
                "_rlnOpticsGroup": mic_og,
                "_rlnAccumMotionTotal": f"{tot_m:.4f}",
                "_rlnAccumMotionEarly": f"{early_m:.4f}",
                "_rlnAccumMotionLate": f"{late_m:.4f}",
            }
        )
        du, dv = meta.defocus_u_angst, meta.defocus_v_angst
        ctf_rows.append(
            {
                "_rlnMicrographName": mic_rel,
                "_rlnOpticsGroup": mic_og,
                "_rlnDefocusU": f"{du:.2f}",
                "_rlnDefocusV": f"{dv:.2f}",
                "_rlnDefocusAngle": f"{meta.defocus_angle_deg:.2f}",
                "_rlnPhaseShift": f"{meta.phase_shift_pi * 180.0:.2f}",
                "_rlnCtfFigureOfMerit": f"{meta.ctf_fom:.4f}",
                "_rlnCtfMaxResolution": f"{meta.ctf_resolution_angst:.2f}",
            }
        )
        tot_motions.append(tot_m)
        early_motions.append(early_m)
        defocus_ums.append(meta.defocus_um)
        astigs.append(abs(du - dv))
        ctf_res.append(meta.ctf_resolution_angst)
        mask_pcts.append(meta.mask_percentage)

    if not corr_rows:
        raise RuntimeError(f"No matching XML + average/*.mrc + raw movies found between {warp_dir} and {movies_dir}")

    corr_star = out_dir / "corrected_micrographs.star"
    write_star_blocks(
        corr_star,
        [
            opt_blk,
            StarBlock(
                name="micrographs",
                columns=[
                    "_rlnMicrographName",
                    "_rlnMicrographMetadata",
                    "_rlnOpticsGroup",
                    "_rlnAccumMotionTotal",
                    "_rlnAccumMotionEarly",
                    "_rlnAccumMotionLate",
                ],
                rows=corr_rows,
            ),
        ],
    )
    ctf_star = out_dir / "micrographs_ctf.star"
    write_star_blocks(
        ctf_star,
        [
            opt_blk,
            StarBlock(
                name="micrographs",
                columns=[
                    "_rlnMicrographName",
                    "_rlnOpticsGroup",
                    "_rlnDefocusU",
                    "_rlnDefocusV",
                    "_rlnDefocusAngle",
                    "_rlnPhaseShift",
                    "_rlnCtfFigureOfMerit",
                    "_rlnCtfMaxResolution",
                ],
                rows=ctf_rows,
            ),
        ],
    )
    pdf_path = write_motion_ctf_pdf(
        out_dir / "logfile.pdf",
        title=f"RELION-5 Neon Warp Import for Polishing ({len(corr_rows)} micrographs)",
        total_motion=tot_motions,
        early_motion=early_motions,
        defocus_um=defocus_ums,
        astig_angst=astigs,
        ctf_res_angst=ctf_res,
        mask_pct=mask_pcts,
    )

    nodes = [
        (relion_project_relpath(corr_star), "MicrographGroupMetadata.star.relion.motioncorr"),
        (relion_project_relpath(ctf_star), "MicrographGroupMetadata.star.relion.ctf"),
        (relion_project_relpath(pdf_path), "LogFile.pdf.relion.motioncorr"),
    ]

    # Optionally upgrade an external legacy or v2 Warp particles.star to full RELION-5 matched to corrected_micrographs.star
    if p_in is not None and p_tbl is not None:
        # Determine image pixel size & box size from optics or first .mrcs header
        img_px = mic_px
        img_sz = 0
        if p_opt and p_opt.rows:
            p_o0 = resolve_uniform_warp_optics(
                p_opt,
                p_tbl.rows,
                pixel_keys=("_rlnImagePixelSize", "_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize"),
                check_ctf_params=False,
                context="relion_warp import-polish",
            )
            img_px = float(p_o0.get("_rlnImagePixelSize", img_px) or img_px)
            img_sz = int(float(p_o0.get("_rlnImageSize", "0") or 0))
        elif p_tbl.rows[0].get("_rlnDetectorPixelSize") and p_tbl.rows[0].get("_rlnMagnification"):
            dp = float(p_tbl.rows[0]["_rlnDetectorPixelSize"])
            mag = float(p_tbl.rows[0]["_rlnMagnification"])
            if mag > 0:
                img_px = dp * 1e4 / mag

        if img_sz <= 0:
            first_img = p_tbl.rows[0].get("_rlnImageName", "")
            if "@" in first_img:
                mrcs_rel = first_img.split("@", 1)[1]
                for cand in (p_in.parent / mrcs_rel, Path(mrcs_rel)):
                    if cand.is_file():
                        import numpy as np

                        with open(cand, "rb") as fh:
                            hdr = np.frombuffer(fh.read(1024), dtype=np.int32)
                        img_sz = int(hdr[0])
                        break

        # Preserve multi-optics data_optics if present; when --in-movies supplies multi-optics
        # and --in-particles has 0 or 1 optics group (e.g. raw Warp export), build out_p_opt from
        # m_opt so particle and micrograph optics groups stay synchronized.
        sync_og_from_movies = bool(m_opt and len(m_opt.rows) > 1 and (not p_opt or len(p_opt.rows) <= 1))
        if sync_og_from_movies and m_opt is not None:
            p_o0_single = p_opt.rows[0] if (p_opt and p_opt.rows) else {}
            eff_img_px = float(p_o0_single.get("_rlnImagePixelSize", img_px) or img_px)
            eff_img_sz = int(float(p_o0_single.get("_rlnImageSize", img_sz) or img_sz))
            eff_img_dim = str(p_o0_single.get("_rlnImageDimensionality", "2") or "2")
            eff_premul = str(
                p_o0_single.get("_rlnCtfDataAreCtfPremultiplied")
                if p_o0_single.get("_rlnCtfDataAreCtfPremultiplied") is not None
                else (star_premul if star_premul is not None else "0")
            )
            opt_cols = list(m_opt.columns)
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
            for idx_o, orow in enumerate(m_opt.rows, start=1):
                nr = dict(orow)
                og_id = str(nr.get("_rlnOpticsGroup", str(idx_o))).strip() or str(idx_o)
                nr["_rlnOpticsGroup"] = og_id
                nr.setdefault("_rlnOpticsGroupName", f"opticsGroup{og_id}")
                nr["_rlnMicrographOriginalPixelSize"] = f"{float(nr.get('_rlnMicrographOriginalPixelSize', orig_px)):.6f}"
                nr["_rlnMicrographPixelSize"] = f"{mic_px:.6f}"
                if args.voltage is not None:
                    nr["_rlnVoltage"] = f"{eff_voltage:.6f}"
                else:
                    nr.setdefault("_rlnVoltage", f"{eff_voltage:.6f}")
                if args.cs is not None:
                    nr["_rlnSphericalAberration"] = f"{eff_cs:.6f}"
                else:
                    nr.setdefault("_rlnSphericalAberration", f"{eff_cs:.6f}")
                if args.amplitude_contrast is not None:
                    nr["_rlnAmplitudeContrast"] = f"{eff_amp:.6f}"
                else:
                    nr.setdefault("_rlnAmplitudeContrast", f"{eff_amp:.6f}")
                nr["_rlnImagePixelSize"] = f"{eff_img_px:.6f}"
                nr["_rlnImageSize"] = str(eff_img_sz)
                nr["_rlnImageDimensionality"] = eff_img_dim
                nr["_rlnCtfDataAreCtfPremultiplied"] = eff_premul
                out_opt_rows.append(nr)
            out_p_opt = StarBlock(name="optics", columns=opt_cols, rows=out_opt_rows)
        elif p_opt and p_opt.rows:
            opt_cols = list(p_opt.columns)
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
            for idx_o, orow in enumerate(p_opt.rows, start=1):
                nr = dict(orow)
                og_id = nr.get("_rlnOpticsGroup", str(idx_o))
                nr["_rlnOpticsGroup"] = og_id
                nr.setdefault("_rlnOpticsGroupName", f"opticsGroup{og_id}")
                nr["_rlnMicrographOriginalPixelSize"] = f"{float(nr.get('_rlnMicrographOriginalPixelSize', orig_px)):.6f}"
                nr["_rlnMicrographPixelSize"] = f"{float(nr.get('_rlnMicrographPixelSize', mic_px)):.6f}"
                if args.voltage is not None:
                    nr["_rlnVoltage"] = f"{eff_voltage:.6f}"
                else:
                    nr.setdefault("_rlnVoltage", f"{eff_voltage:.6f}")
                if args.cs is not None:
                    nr["_rlnSphericalAberration"] = f"{eff_cs:.6f}"
                else:
                    nr.setdefault("_rlnSphericalAberration", f"{eff_cs:.6f}")
                if args.amplitude_contrast is not None:
                    nr["_rlnAmplitudeContrast"] = f"{eff_amp:.6f}"
                else:
                    nr.setdefault("_rlnAmplitudeContrast", f"{eff_amp:.6f}")
                nr["_rlnImagePixelSize"] = f"{float(nr.get('_rlnImagePixelSize', img_px)):.6f}"
                nr["_rlnImageSize"] = str(int(float(nr.get("_rlnImageSize", img_sz) or img_sz)))
                nr["_rlnImageDimensionality"] = "2"
                nr.setdefault("_rlnCtfDataAreCtfPremultiplied", "0")
                out_opt_rows.append(nr)
            out_p_opt = StarBlock(name="optics", columns=opt_cols, rows=out_opt_rows)
        else:
            out_p_opt = make_default_optics_block(
                pixel_size=img_px,
                original_pixel_size=orig_px,
                micrograph_pixel_size=mic_px,
                voltage=eff_voltage,
                cs=eff_cs,
                amplitude_contrast=eff_amp,
                image_size=img_sz,
                is_particles=True,
            )
            if star_premul is not None and out_p_opt.rows:
                out_p_opt.rows[0]["_rlnCtfDataAreCtfPremultiplied"] = star_premul

        # Symlink external .mrcs stacks into out_dir/Particles/ so relative _rlnImageName paths always resolve!
        # Disambiguate distinct source stacks that share the same basename across different folders.
        parts_link_dir = out_dir / "Particles"
        parts_link_dir.mkdir(parents=True, exist_ok=True)
        linked_stacks: dict[str, str] = {}
        used_link_targets: dict[str, Path] = {}

        # Strip legacy optics columns from particles table, convert rlnOriginX/Y -> Angst, align _rlnMicrographName
        legacy_drop = {"_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast", "_rlnDetectorPixelSize", "_rlnMagnification"}
        new_cols = [c for c in p_tbl.columns if c not in legacy_drop]
        convert_origin = "_rlnOriginX" in new_cols and "_rlnOriginXAngst" not in new_cols
        if convert_origin:
            new_cols = [c for c in new_cols if c not in ("_rlnOriginX", "_rlnOriginY")]
            new_cols.extend(["_rlnOriginXAngst", "_rlnOriginYAngst"])
        if "_rlnOpticsGroup" not in new_cols:
            new_cols.append("_rlnOpticsGroup")

        upgraded_rows = []
        for r in p_tbl.rows:
            nr = {k: v for k, v in r.items() if k not in legacy_drop}
            st = movie_stem(nr.get("_rlnMicrographName", ""))
            if st in mic_rel_by_stem:
                nr["_rlnMicrographName"] = mic_rel_by_stem[st]
            img_val = nr.get("_rlnImageName", "")
            if "@" in img_val:
                idx_s, stack_s = img_val.split("@", 1)
                if stack_s not in linked_stacks:
                    src_stack = None
                    for cand in (p_in.parent / stack_s, warp_dir / stack_s, Path(stack_s)):
                        if cand.is_file():
                            src_stack = cand.resolve()
                            break
                    if src_stack is not None:
                        link_name = src_stack.name
                        existing_src = used_link_targets.get(link_name)
                        if existing_src is not None and existing_src != src_stack:
                            h8 = hashlib.sha1(str(src_stack).encode("utf-8", errors="replace")).hexdigest()[:8]
                            link_name = f"{src_stack.stem}_{h8}{src_stack.suffix}"
                        used_link_targets[link_name] = src_stack
                        dst_link = parts_link_dir / link_name
                        if dst_link.is_symlink() and (not dst_link.exists() or dst_link.resolve() != src_stack):
                            dst_link.unlink()
                        if not dst_link.exists():
                            os.symlink(src_stack, dst_link)
                        linked_stacks[stack_s] = relion_project_relpath(dst_link)
                    else:
                        linked_stacks[stack_s] = stack_s
                nr["_rlnImageName"] = f"{idx_s}@{linked_stacks[stack_s]}"
            if sync_og_from_movies:
                nr["_rlnOpticsGroup"] = og_by_stem.get(st, nr.get("_rlnOpticsGroup", "1"))
            else:
                nr.setdefault("_rlnOpticsGroup", "1")
            if convert_origin:
                ox = float(r.get("_rlnOriginX", "0") or 0) * img_px
                oy = float(r.get("_rlnOriginY", "0") or 0) * img_px
                nr.pop("_rlnOriginX", None)
                nr.pop("_rlnOriginY", None)
                nr["_rlnOriginXAngst"] = f"{ox:.4f}"
                nr["_rlnOriginYAngst"] = f"{oy:.4f}"
            upgraded_rows.append(nr)

        p_out = out_dir / "particles.star"
        write_star_blocks(p_out, [out_p_opt, StarBlock(name="particles", columns=new_cols, rows=upgraded_rows)])
        nodes.append((relion_project_relpath(p_out), "ParticleGroupMetadata.star.relion"))

    write_output_nodes_star(out_dir, nodes)
    print(f"[relion_warp import-polish] Imported {len(corr_rows)} micrographs ready for Bayesian Polishing -> {corr_star}")
    return 0
