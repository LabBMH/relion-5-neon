#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""Fast (<20 s) end-to-end CLI regression suite for v5.1.1 non-refine fixes:
  1. BUG-W2B-01: relion_run_motioncorr --use_own under RELION_STOCK_PARITY=1 preserves --gainref
                 (also exercises MetaDataTable::addToCPlot2D with EMDL_UNDEFINED / BUG-W2C-01)
  2. BUG-W2B-02: relion_motion_refine default Neon CPU (m11FastFit + M11FitLoader::loadFast)
                 matches RELION_M11_EXACT=1, RELION_STOCK_PARITY=1, and CPU_ENGINE=2 self-check
  3. BUG-W2B-03: relion_reconstruct[_mpi] --fsc postprocess.star (multi-table & single-table)
                 without SIGSEGV, with clean error on malformed FSC files
  4. BUG-W2B-04: relion_ctf_refine --fit_aberr bit-determinism across --j 1/2/4 and
                 --fit_defocus --fit_mode fpmff/fpmfm self-check parity
"""

import glob
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (
    has_usable_gpu,
    make_asymmetric_blob,
    parse_star_table,
    pearson_cc,
    read_mrc,
    write_mrc,
)


def run_cmd(cmd, cwd, env=None, timeout=60, expect_ok=True):
    res = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    if expect_ok and res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-3000:]}"
        )
    return res


def write_uint8_tiff_stack(path, frames_u8):
    """Write an uncompressed multi-page 8-bit stripped TIFF stack (list of 2D rows of ints 0..255)."""
    n_frames = len(frames_u8)
    height = len(frames_u8[0])
    width = len(frames_u8[0][0])
    frame_bytes = width * height

    out = bytearray()
    # Little-endian TIFF header: 'II', 42, offset to first IFD (8)
    out += struct.pack("<2sHI", b"II", 42, 8)

    # Layout: for each frame, IFD (2 + 12*10 + 4 = 126 bytes) followed by pixel data
    ifd_size = 2 + 10 * 12 + 4
    for idx, frame in enumerate(frames_u8):
        ifd_off = len(out)
        data_off = ifd_off + ifd_size
        next_ifd = (data_off + frame_bytes) if (idx + 1 < n_frames) else 0
        entries = [
            (256, 4, 1, width),        # ImageWidth
            (257, 4, 1, height),       # ImageLength
            (258, 3, 1, 8),            # BitsPerSample
            (259, 3, 1, 1),            # Compression = NONE
            (262, 3, 1, 1),            # PhotometricInterpretation = MinIsBlack
            (273, 4, 1, data_off),     # StripOffsets
            (277, 3, 1, 1),            # SamplesPerPixel
            (278, 4, 1, height),       # RowsPerStrip
            (279, 4, 1, frame_bytes),  # StripByteCounts
            (339, 3, 1, 1),            # SampleFormat = UINT
        ]
        out += struct.pack("<H", len(entries))
        for tag, typ, cnt, val in entries:
            out += struct.pack("<HHII", tag, typ, cnt, val)
        out += struct.pack("<I", next_ifd)
        buf = bytearray(frame_bytes)
        pos = 0
        for row in frame:
            buf[pos : pos + width] = bytes(row)
            pos += width
        out += buf

    with open(path, "wb") as fh:
        fh.write(out)


def _find_motioncorr_mrc(out_dir):
    files = [
        f
        for f in glob.glob(os.path.join(out_dir, "**", "*.mrc"), recursive=True)
        if not f.endswith("_PS.mrc") and not f.endswith("_noDW.mrc")
    ]
    assert files, f"No MotionCorr output MRC found in {out_dir}"
    return sorted(files)[0]


def test_w2b01_motioncorr_stock_parity_gainref(bin_dir, root):
    """BUG-W2B-01: RELION_STOCK_PARITY=1 must not drop --gainref in relion_run_motioncorr --use_own."""
    work = os.path.join(root, "w2b01")
    mov_dir = os.path.join(work, "Movies")
    os.makedirs(mov_dir, exist_ok=True)

    w, h, nf = 128, 128, 6
    # Structured 8-bit movie with non-trivial spatial features and slight drift
    frames = []
    for f in range(nf):
        sx = 0.25 * f
        sy = -0.20 * f
        frame = []
        for y in range(h):
            row = []
            for x in range(w):
                dx = (x - sx) - w * 0.5
                dy = (y - sy) - h * 0.5
                sig = (
                    20.0
                    + 12.0 * math.exp(-(dx * dx + dy * dy) / 500.0)
                    + 6.0 * math.sin(0.15 * (x - sx)) * math.cos(0.12 * (y - sy))
                    + 4.0 * math.sin(0.31 * x + 0.19 * y + 0.7 * f)
                )
                row.append(max(1, min(250, int(round(sig)))))
            frame.append(row)
        frames.append(frame)

    movie_rel = "Movies/synth_001.tiff"
    write_uint8_tiff_stack(os.path.join(work, movie_rel), frames)

    # Strong non-uniform float32 gain reference (0.4 to 2.2 across frame)
    gain = [
        [
            [0.4 + 1.4 * (x / float(w - 1)) + 0.4 * (y / float(h - 1)) for x in range(w)]
            for y in range(h)
        ]
    ]
    gain_rel = "Movies/gain.mrc"
    write_mrc(os.path.join(work, gain_rel), gain, angpix=1.0, is_stack=False)

    movies_star = os.path.join(work, "movies.star")
    with open(movies_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n")
        fh.write("_rlnMicrographOriginalPixelSize #3\n_rlnVoltage #4\n")
        fh.write("_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("opticsGroup1 1 1.0000 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_movies\n\nloop_\n")
        fh.write("_rlnMicrographMovieName #1\n_rlnOpticsGroup #2\n")
        fh.write(f"{movie_rel} 1\n")

    mc_bin = os.path.join(bin_dir, "relion_run_motioncorr")
    common = [
        mc_bin,
        "--i", movies_star,
        "--use_own",
        "--j", "2",
        "--first_frame_sum", "1",
        "--last_frame_sum", str(nf),
        "--bin_factor", "1",
        "--bfactor", "150",
        "--dose_per_frame", "1.0",
        "--preexposure", "0",
        "--patch_x", "1",
        "--patch_y", "1",
    ]

    out_neon = os.path.join(work, "out_neon") + "/"
    out_parity = os.path.join(work, "out_parity") + "/"
    out_nogain = os.path.join(work, "out_nogain") + "/"
    os.makedirs(out_neon, exist_ok=True)
    os.makedirs(out_parity, exist_ok=True)
    os.makedirs(out_nogain, exist_ok=True)

    run_cmd(common + ["--gainref", gain_rel, "--o", out_neon], cwd=work)

    env_parity = os.environ.copy()
    env_parity["RELION_STOCK_PARITY"] = "1"
    run_cmd(common + ["--gainref", gain_rel, "--o", out_parity], cwd=work, env=env_parity)

    run_cmd(common + ["--o", out_nogain], cwd=work)

    _, _, _, v_neon = read_mrc(_find_motioncorr_mrc(out_neon))
    _, _, _, v_parity = read_mrc(_find_motioncorr_mrc(out_parity))
    _, _, _, v_nogain = read_mrc(_find_motioncorr_mrc(out_nogain))

    cc_neon_parity = pearson_cc(v_neon, v_parity)
    cc_parity_nogain = pearson_cc(v_parity, v_nogain)

    assert cc_neon_parity >= 0.999999, (
        f"RELION_STOCK_PARITY=1 diverged from gain-corrected MotionCorr: CC={cc_neon_parity:.8f}"
    )
    assert cc_parity_nogain < 0.98, (
        f"RELION_STOCK_PARITY=1 appears to have dropped --gainref: CC_vs_nogain={cc_parity_nogain:.8f}"
    )
    print(
        f"[v511_nonrefine] PASS: BUG-W2B-01 (MotionCorr STOCK_PARITY gainref: "
        f"CC_vs_neon={cc_neon_parity:.8f}, CC_vs_nogain={cc_parity_nogain:.6f})"
    )


def _parse_polish_tracks(track_star):
    pts = []
    with open(track_star, "r") as fh:
        for line in fh:
            toks = line.split()
            if len(toks) == 2:
                try:
                    pts.append((float(toks[0]), float(toks[1])))
                except ValueError:
                    pass
    return pts


def test_w2b02_polish_m11_fast_fit_parity(bin_dir, root):
    """BUG-W2B-02: relion_motion_refine default Neon CPU (m11FastFit) matches exact and stock parity."""
    work = os.path.join(root, "w2b02")
    mov_dir = os.path.join(work, "Movies")
    mc_dir = os.path.join(work, "MotionCorr", "Movies")
    os.makedirs(mov_dir, exist_ok=True)
    os.makedirs(mc_dir, exist_ok=True)

    box = 64
    angpix = 2.0
    nf = 6
    mw, mh = 320, 320

    # 3D reference map and spherical mask
    vol = make_asymmetric_blob(box=box, sym="C1")
    h1_path = os.path.join(work, "half1.mrc")
    h2_path = os.path.join(work, "half2.mrc")
    mask_path = os.path.join(work, "mask.mrc")
    write_mrc(h1_path, vol, angpix=angpix, is_stack=False)
    write_mrc(h2_path, vol, angpix=angpix, is_stack=False)

    c = box * 0.5
    mask = [
        [
            [1.0 if ((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) <= (box * 0.42) ** 2 else 0.0 for x in range(box)]
            for y in range(box)
        ]
        for z in range(box)
    ]
    write_mrc(mask_path, mask, angpix=angpix, is_stack=False)

    # Projected 2D blob (z-sum of vol) placed at 6 particle centers in a 6-frame TIFF movie
    proj2d = [[sum(vol[z][y][x] for z in range(box)) for x in range(box)] for y in range(box)]
    pmax = max(max(row) for row in proj2d) or 1.0
    centers = [(80, 80), (160, 80), (240, 80), (80, 220), (160, 220), (240, 220)]

    frames = []
    for f in range(nf):
        sx = 0.25 * f
        sy = -0.15 * f
        # Build Y-flipped TIFF rows so after loader Y-flip particle centers sit at (cx, cy)
        img = [[80.0 for _ in range(mw)] for _ in range(mh)]
        for pidx, (cx, cy) in enumerate(centers):
            for dy in range(box):
                for dx in range(box):
                    val = proj2d[dy][dx] / pmax
                    if val < 1e-4:
                        continue
                    px = int(round(cx - box // 2 + dx + sx))
                    py = int(round(cy - box // 2 + dy + sy))
                    if 0 <= px < mw and 0 <= py < mh:
                        img[py][px] -= 45.0 * val
        # Add deterministic spatially varying background texture so noise spectrum is non-zero
        tiff_rows = []
        for y in range(mh):
            src_y = mh - 1 - y
            row = []
            for x in range(mw):
                tex = 8.0 * math.sin(0.73 * x + 1.13 * src_y + 2.3 * f) + 5.0 * math.cos(1.91 * x - 0.57 * src_y + 1.7 * f)
                v = int(round(img[src_y][x] + tex))
                row.append(max(1, min(254, v)))
            tiff_rows.append(row)
        frames.append(tiff_rows)

    movie_rel = "Movies/mol_001.tiff"
    write_uint8_tiff_stack(os.path.join(work, movie_rel), frames)

    # Write movie metadata STAR (MotionModelVersion 0 with global shifts)
    meta_rel = "MotionCorr/Movies/mol_001.star"
    with open(os.path.join(work, meta_rel), "w") as fh:
        fh.write("\n# version 30001\n\ndata_general\n\n")
        fh.write(f"_rlnImageSizeX {mw}\n_rlnImageSizeY {mh}\n_rlnImageSizeZ {nf}\n")
        fh.write(f"_rlnMicrographMovieName {movie_rel}\n")
        fh.write("_rlnMicrographBinning 1.000000\n")
        fh.write(f"_rlnMicrographOriginalPixelSize {angpix:.6f}\n")
        fh.write("_rlnMicrographDoseRate 1.000000\n")
        fh.write("_rlnMicrographPreExposure 0.000000\n")
        fh.write("_rlnVoltage 300.000000\n")
        fh.write("_rlnMicrographStartFrame 1\n")
        fh.write("_rlnMotionModelVersion 0\n")
        fh.write("\n# version 30001\n\ndata_global_shift\n\nloop_\n")
        fh.write("_rlnMicrographFrameNumber #1\n_rlnMicrographShiftX #2\n_rlnMicrographShiftY #3\n")
        for f in range(nf):
            fh.write(f"{f + 1} {0.25 * f:.6f} {-0.15 * f:.6f}\n")

    corr_mic = os.path.join(work, "corrected_micrographs.star")
    with open(corr_mic, "w") as fh:
        fh.write("\n# version 30001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n")
        fh.write("_rlnMicrographOriginalPixelSize #3\n_rlnVoltage #4\n")
        fh.write("_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("_rlnMicrographPixelSize #7\n")
        fh.write(f"opticsGroup1 1 {angpix:.6f} 300.0 2.7 0.1 {angpix:.6f}\n")
        fh.write("\n# version 30001\n\ndata_micrographs\n\nloop_\n")
        fh.write("_rlnMicrographName #1\n_rlnMicrographMetadata #2\n_rlnOpticsGroup #3\n")
        fh.write(f"MotionCorr/Movies/mol_001.mrc {meta_rel} 1\n")

    pp_star = os.path.join(work, "postprocess.star")
    with open(pp_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_general\n\n")
        fh.write(f"_rlnUnfilteredMapHalf1 {h1_path}\n")
        fh.write(f"_rlnUnfilteredMapHalf2 {h2_path}\n")
        fh.write(f"_rlnMaskName {mask_path}\n")
        fh.write("_rlnFinalResolution 6.0\n")
        fh.write("\ndata_fsc\n\nloop_\n")
        fh.write("_rlnSpectralIndex #1\n_rlnResolution #2\n_rlnAngstromResolution #3\n")
        fh.write("_rlnFourierShellCorrelationCorrected #4\n")
        for k in range(box // 2 + 1):
            res = k / (box * angpix) if k > 0 else 0.001
            ares = (1.0 / res) if res > 0 else 999.0
            fsc_v = max(0.0, 0.99 * math.exp(-0.003 * k * k))
            fh.write(f"{k} {res:.6f} {ares:.3f} {fsc_v:.6f}\n")

    parts_star = os.path.join(work, "particles.star")
    with open(parts_star, "w") as fh:
        fh.write("\n# version 30001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n")
        fh.write("_rlnMicrographOriginalPixelSize #3\n_rlnVoltage #4\n")
        fh.write("_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("_rlnImagePixelSize #7\n_rlnImageSize #8\n_rlnImageDimensionality #9\n")
        fh.write(f"opticsGroup1 1 {angpix:.6f} 300.0 2.7 0.1 {angpix:.6f} {box} 2\n")
        fh.write("\n# version 30001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnImageName #3\n")
        fh.write("_rlnMicrographName #4\n_rlnOpticsGroup #5\n_rlnDefocusU #6\n")
        fh.write("_rlnDefocusV #7\n_rlnDefocusAngle #8\n_rlnAngleRot #9\n")
        fh.write("_rlnAngleTilt #10\n_rlnAnglePsi #11\n_rlnOriginXAngst #12\n")
        fh.write("_rlnOriginYAngst #13\n_rlnRandomSubset #14\n")
        for idx, (cx, cy) in enumerate(centers):
            fh.write(
                f"{cx:.1f} {cy:.1f} {idx + 1:06d}@dummy.mrcs MotionCorr/Movies/mol_001.mrc "
                f"1 10000.0 10000.0 0.0 0.0 0.0 0.0 0.0 0.0 {(idx % 2) + 1}\n"
            )

    pol_bin = os.path.join(bin_dir, "relion_motion_refine")
    common = [
        pol_bin,
        "--i", parts_star,
        "--f", pp_star,
        "--corr_mic", corr_mic,
        "--s_vel", "0.5",
        "--s_div", "5000",
        "--s_acc", "2.0",
        "--first_frame", "1",
        "--last_frame", str(nf),
        "--combine_frames",
        "--bfac_minfreq", "20",
        "--bfac_maxfreq", "-1",
        "--j", "2",
    ]

    out_cpu = os.path.join(work, "pol_cpu") + "/"
    out_exact = os.path.join(work, "pol_exact") + "/"
    out_parity = os.path.join(work, "pol_parity") + "/"
    for d in (out_cpu, out_exact, out_parity):
        os.makedirs(d, exist_ok=True)

    env_cpu2 = os.environ.copy()
    env_cpu2["RELION_POLISH_CPU_ENGINE"] = "2"
    run_cmd(common + ["--o", out_cpu], cwd=work, env=env_cpu2)

    env_exact = os.environ.copy()
    env_exact["RELION_M11_EXACT"] = "1"
    run_cmd(common + ["--o", out_exact], cwd=work, env=env_exact)

    env_parity = os.environ.copy()
    env_parity["RELION_STOCK_PARITY"] = "1"
    run_cmd(common + ["--o", out_parity], cwd=work, env=env_parity)

    def _find(d, suffix):
        fs = glob.glob(os.path.join(d, "**", f"*{suffix}"), recursive=True)
        assert fs, f"Missing *{suffix} in {d}"
        return sorted(fs)[0]

    _, _, _, sh_cpu = read_mrc(_find(out_cpu, "_shiny.mrcs"))
    _, _, _, sh_exact = read_mrc(_find(out_exact, "_shiny.mrcs"))
    _, _, _, sh_parity = read_mrc(_find(out_parity, "_shiny.mrcs"))

    tr_cpu = _parse_polish_tracks(_find(out_cpu, "_tracks.star"))
    tr_exact = _parse_polish_tracks(_find(out_exact, "_tracks.star"))
    tr_parity = _parse_polish_tracks(_find(out_parity, "_tracks.star"))

    cc_exact = pearson_cc(sh_cpu, sh_exact)
    cc_parity = pearson_cc(sh_cpu, sh_parity)
    td_exact = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(tr_cpu, tr_exact))
    td_parity = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(tr_cpu, tr_parity))

    assert cc_exact >= 0.9999 and cc_parity >= 0.9999, (
        f"Polish m11FastFit shiny CC mismatch: vs_exact={cc_exact:.8f}, vs_parity={cc_parity:.8f}"
    )
    assert td_exact < 0.05 and td_parity < 0.05, (
        f"Polish m11FastFit track mismatch: vs_exact={td_exact:.6f} A, vs_parity={td_parity:.6f} A"
    )
    print(
        f"[v511_nonrefine] PASS: BUG-W2B-02 (Polish m11FastFit + CPU_ENGINE=2: "
        f"CC_exact={cc_exact:.8f}, max_track_diff={td_exact:.6f} A)"
    )


def test_w2b03_reconstruct_fsc_postprocess_star(bin_dir, root):
    """BUG-W2B-03: relion_reconstruct[_mpi] --fsc postprocess.star works cleanly on serial/MPI/CPU/GPU."""
    work = os.path.join(root, "w2b03")
    os.makedirs(work, exist_ok=True)

    box = 24
    angpix = 2.0
    stack = []
    for i in range(16):
        img = []
        for y in range(box):
            row = []
            for x in range(box):
                dx = x - box * 0.5
                dy = y - box * 0.5
                r2 = dx * dx + dy * dy
                row.append(
                    math.exp(-r2 / 18.0) + 0.3 * math.sin(0.5 * dx + 0.2 * i) * math.exp(-r2 / 36.0)
                )
            img.append(row)
        stack.append(img)
    mrcs_path = os.path.join(work, "parts.mrcs")
    write_mrc(mrcs_path, stack, angpix=angpix, is_stack=True)

    pstar = os.path.join(work, "parts.star")
    with open(pstar, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("_rlnImageSize #4\n_rlnImageDimensionality #5\n_rlnVoltage #6\n")
        fh.write("_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n")
        fh.write(f"opticsGroup1 1 {angpix:.4f} {box} 2 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnImageName #1\n_rlnOpticsGroup #2\n_rlnAngleRot #3\n")
        fh.write("_rlnAngleTilt #4\n_rlnAnglePsi #5\n_rlnOriginXAngst #6\n_rlnOriginYAngst #7\n")
        for i in range(16):
            fh.write(f"{i + 1:06d}@{mrcs_path} 1 {i * 22.5:.1f} {(i % 5) * 30.0:.1f} {(i * 17) % 360:.1f} 0.0 0.0\n")

    fsc_vals = [1.0, 0.99, 0.96, 0.90, 0.80, 0.65, 0.45, 0.30, 0.18, 0.10, 0.05, 0.02, 0.0]

    pp_star = os.path.join(work, "postprocess.star")
    with open(pp_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_general\n\n_rlnFinalResolution 5.5\n_rlnBfactorUsedForSharpening -50.0\n")
        fh.write("\n# version 50001\n\ndata_fsc\n\nloop_\n")
        fh.write("_rlnSpectralIndex #1\n_rlnResolution #2\n_rlnFourierShellCorrelationCorrected #3\n")
        for i, v in enumerate(fsc_vals):
            fh.write(f"{i} {i / (box * angpix):.6f} {v:.6f}\n")

    single_star = os.path.join(work, "fsc_single.star")
    with open(single_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_fsc\n\nloop_\n_rlnSpectralIndex #1\n_rlnGoldStandardFsc #2\n")
        for i, v in enumerate(fsc_vals):
            fh.write(f"{i} {v:.6f}\n")

    unmask_star = os.path.join(work, "postprocess_unmasked.star")
    with open(unmask_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_general\n\n_rlnFinalResolution 5.5\n")
        fh.write("\n# version 50001\n\ndata_fsc\n\nloop_\n")
        fh.write("_rlnSpectralIndex #1\n_rlnFourierShellCorrelationUnmaskedMaps #2\n")
        for i, v in enumerate(fsc_vals):
            fh.write(f"{i} {v:.6f}\n")

    bad_star = os.path.join(work, "bad_missing_fsc.star")
    with open(bad_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_general\n\n_rlnFinalResolution 5.5\n")

    neg_star = os.path.join(work, "bad_neg_idx.star")
    with open(neg_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_fsc\n\nloop_\n_rlnSpectralIndex #1\n_rlnGoldStandardFsc #2\n-3 0.5\n")

    rec_bin = os.path.join(bin_dir, "relion_reconstruct")
    rec_mpi = os.path.join(bin_dir, "relion_reconstruct_mpi")

    out_nofsc = os.path.join(work, "out_nofsc.mrc")
    out_pp = os.path.join(work, "out_pp.mrc")
    out_single = os.path.join(work, "out_single.mrc")
    out_unmask = os.path.join(work, "out_unmask.mrc")

    run_cmd([rec_bin, "--i", pstar, "--o", out_nofsc], cwd=work)
    run_cmd([rec_bin, "--i", pstar, "--o", out_pp, "--fsc", pp_star], cwd=work)
    run_cmd([rec_bin, "--i", pstar, "--o", out_single, "--fsc", single_star], cwd=work)
    run_cmd([rec_bin, "--i", pstar, "--o", out_unmask, "--fsc", unmask_star], cwd=work)

    _, _, _, v_nofsc = read_mrc(out_nofsc)
    _, _, _, v_pp = read_mrc(out_pp)
    _, _, _, v_single = read_mrc(out_single)
    _, _, _, v_unmask = read_mrc(out_unmask)

    assert pearson_cc(v_pp, v_single) >= 0.999999
    assert pearson_cc(v_pp, v_unmask) >= 0.999999
    assert pearson_cc(v_pp, v_nofsc) < 0.9999, "FSC curve had no effect on reconstruction"

    if os.path.exists(rec_mpi) and shutil.which("mpirun"):
        out_mpi = os.path.join(work, "out_mpi.mrc")
        mpi_env = os.environ.copy()
        mpi_env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
        mpi_env["PRTE_MCA_rmaps_default_mapping_policy"] = ":oversubscribe"
        run_cmd(
            ["mpirun", "-np", "2", rec_mpi, "--i", pstar, "--o", out_mpi, "--fsc", pp_star],
            cwd=work,
            env=mpi_env,
        )
        _, _, _, v_mpi = read_mrc(out_mpi)
        assert pearson_cc(v_pp, v_mpi) >= 0.999999

    if has_usable_gpu():
        out_gpu = os.path.join(work, "out_gpu.mrc")
        run_cmd([rec_bin, "--i", pstar, "--o", out_gpu, "--fsc", pp_star, "--gpu"], cwd=work)
        _, _, _, v_gpu = read_mrc(out_gpu)
        assert pearson_cc(v_pp, v_gpu) >= 0.99999

    for label, fn in (("missing_fsc", bad_star), ("neg_idx", neg_star)):
        res = run_cmd(
            [rec_bin, "--i", pstar, "--o", os.path.join(work, f"err_{label}.mrc"), "--fsc", fn],
            cwd=work,
            expect_ok=False,
        )
        assert res.returncode not in (0, 139, -11), (
            f"Malformed FSC ({label}) crashed or succeeded unexpectedly: rc={res.returncode}"
        )

    print("[v511_nonrefine] PASS: BUG-W2B-03 (reconstruct --fsc multi/single/unmasked/MPI/GPU + clean error)")


def _extract_even_zernike(star_fn):
    _, rows = parse_star_table(star_fn, "data_optics")
    assert rows and "_rlnEvenZernike" in rows[0], f"Missing _rlnEvenZernike in {star_fn}"
    return [float(x) for x in rows[0]["_rlnEvenZernike"].strip("[]").split(",")]


def test_w2b04_ctf_refine_aberr_determinism_and_defocus(bin_dir, root):
    """BUG-W2B-04: relion_ctf_refine --fit_aberr is bit-deterministic across --j 1/2/4, and fpmff/fpmfm pass self-checks."""
    work = os.path.join(root, "w2b04")
    os.makedirs(work, exist_ok=True)

    box = 32
    angpix = 2.0
    vol = make_asymmetric_blob(box=box, sym="C1")
    h1_path = os.path.join(work, "half1.mrc")
    h2_path = os.path.join(work, "half2.mrc")
    mask_path = os.path.join(work, "mask.mrc")
    write_mrc(h1_path, vol, angpix=angpix, is_stack=False)
    write_mrc(h2_path, vol, angpix=angpix, is_stack=False)

    c = box * 0.5
    mask = [
        [
            [1.0 if ((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) <= (box * 0.44) ** 2 else 0.0 for x in range(box)]
            for y in range(box)
        ]
        for z in range(box)
    ]
    write_mrc(mask_path, mask, angpix=angpix, is_stack=False)

    pp_star = os.path.join(work, "postprocess.star")
    with open(pp_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_general\n\n")
        fh.write(f"_rlnUnfilteredMapHalf1 {h1_path}\n")
        fh.write(f"_rlnUnfilteredMapHalf2 {h2_path}\n")
        fh.write(f"_rlnMaskName {mask_path}\n")
        fh.write("_rlnFinalResolution 5.0\n")
        fh.write("\ndata_fsc\n\nloop_\n")
        fh.write("_rlnSpectralIndex #1\n_rlnResolution #2\n_rlnAngstromResolution #3\n")
        fh.write("_rlnFourierShellCorrelationCorrected #4\n")
        for k in range(box // 2 + 1):
            res = k / (box * angpix) if k > 0 else 0.001
            ares = (1.0 / res) if res > 0 else 999.0
            fsc_v = max(0.0, 0.99 * math.exp(-0.008 * k * k))
            fh.write(f"{k} {res:.6f} {ares:.3f} {fsc_v:.6f}\n")

    # Project 16 CTF-modulated particles across 2 micrographs via relion_project
    ang_star = os.path.join(work, "angles.star")
    with open(ang_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnVoltage #3\n")
        fh.write("_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n")
        fh.write("_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8\n")
        fh.write(f"opticsGroup1 1 300.0 2.7 0.1 {angpix:.4f} {box} 2\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnAngleRot #1\n_rlnAngleTilt #2\n_rlnAnglePsi #3\n")
        fh.write("_rlnOriginXAngst #4\n_rlnOriginYAngst #5\n_rlnOpticsGroup #6\n")
        fh.write("_rlnDefocusU #7\n_rlnDefocusV #8\n_rlnDefocusAngle #9\n")
        fh.write("_rlnMicrographName #10\n_rlnRandomSubset #11\n")
        for idx in range(16):
            z = 1.0 - 2.0 * (idx + 0.5) / 16.0
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, z))))
            rot = ((idx * 137.508) % 360.0) - 180.0
            psi = ((idx * 73.123) % 360.0) - 180.0
            defu = 12000.0 + 300.0 * (idx % 4)
            mic = f"Micrographs/mic_{(idx // 8) + 1:03d}.mrc"
            fh.write(
                f"{rot:.4f} {tilt:.4f} {psi:.4f} 0.0 0.0 1 {defu:.1f} {defu + 200.0:.1f} 15.0 {mic} {(idx % 2) + 1}\n"
            )

    proj_bin = os.path.join(bin_dir, "relion_project")
    proj_prefix = os.path.join(work, "proj")
    run_cmd(
        [
            proj_bin,
            "--i", h1_path,
            "--o", proj_prefix,
            "--ang", ang_star,
            "--angpix", str(angpix),
            "--ctf",
            "--add_noise",
            "--white_noise", "0.05",
        ],
        cwd=work,
    )

    in_star = proj_prefix + ".star"
    ctf_bin = os.path.join(bin_dir, "relion_ctf_refine")

    # 1. --fit_aberr determinism across --j 1, 2, 4
    z_by_j = {}
    for nt in (1, 2, 4):
        odir = os.path.join(work, f"aberr_j{nt}") + "/"
        os.makedirs(odir, exist_ok=True)
        run_cmd(
            [ctf_bin, "--i", in_star, "--f", pp_star, "--o", odir, "--fit_aberr", "--j", str(nt)],
            cwd=work,
        )
        z_by_j[nt] = _extract_even_zernike(os.path.join(odir, "particles_ctf_refine.star"))

    for nt in (2, 4):
        md = max(abs(a - b) for a, b in zip(z_by_j[1], z_by_j[nt]))
        assert md == 0.0, f"--fit_aberr non-deterministic across --j 1 vs --j {nt}: max_abs={md:.3e}"

    # 2. --fit_defocus --fit_mode fpmff parity across --j 1 vs --j 4 (and GPU if available)
    def_outs = {}
    for tag, extra in (("j1", ["--j", "1"]), ("j4", ["--j", "4"])):
        odir = os.path.join(work, f"fpmff_{tag}") + "/"
        os.makedirs(odir, exist_ok=True)
        run_cmd(
            [ctf_bin, "--i", in_star, "--f", pp_star, "--o", odir, "--fit_defocus", "--fit_mode", "fpmff"] + extra,
            cwd=work,
        )
        _, rows = parse_star_table(os.path.join(odir, "particles_ctf_refine.star"), "data_particles")
        def_outs[tag] = [float(r["_rlnDefocusU"]) for r in rows]

    md_def = max(abs(a - b) for a, b in zip(def_outs["j1"], def_outs["j4"]))
    assert md_def < 1e-6, f"--fit_mode fpmff differed across --j 1 vs --j 4: max_abs={md_def:.3e}"

    if has_usable_gpu():
        odir_gpu = os.path.join(work, "fpmfm_gpu_chk") + "/"
        os.makedirs(odir_gpu, exist_ok=True)
        env_chk = os.environ.copy()
        env_chk["RELION_CTF_REG_FAST"] = "2"
        env_chk["RELION_CTF_GPU_OPT"] = "2"
        run_cmd(
            [
                ctf_bin,
                "--i", in_star,
                "--f", pp_star,
                "--o", odir_gpu,
                "--fit_defocus",
                "--fit_mode", "fpmfm",
                "--gpu",
                "--j", "2",
            ],
            cwd=work,
            env=env_chk,
        )

    print(
        f"[v511_nonrefine] PASS: BUG-W2B-04 (ctf_refine --fit_aberr j1==j2==j4 max_abs=0.0, "
        f"fpmff j1 vs j4 max_abs={md_def:.3e})"
    )


def main():
    if len(sys.argv) < 2:
        print("Usage: test_v511_nonrefine_regressions.py <relion_bin_dir>", file=sys.stderr)
        sys.exit(2)
    bin_dir = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="relion_v511_nonrefine_") as root:
        test_w2b01_motioncorr_stock_parity_gainref(bin_dir, root)
        test_w2b02_polish_m11_fast_fit_parity(bin_dir, root)
        test_w2b03_reconstruct_fsc_postprocess_star(bin_dir, root)
        test_w2b04_ctf_refine_aberr_determinism_and_defocus(bin_dir, root)
    print("[v511_nonrefine] ALL 4 REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
