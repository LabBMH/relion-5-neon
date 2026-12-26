#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI math-parity regression tests for RELION-5 Neon v5.1.0 Wave 4 performance engines.

Always runs CPU subtests first:
  - PERF-14: relion_tomo_bin_stack --bin 2 --0dc --j 2 (streaming vs RELION_STOCK_PARITY=1)
  - PERF-17: relion_suggest_tvalue (Parseval vs RELION_STOCK_PARITY=1) and
             relion_particle_reposition (hash-map vs RELION_STOCK_PARITY=1 bit-identical STAR)
  - PERF-18: relion_tomo_catalogue_tomos (single-slice read vs RELION_STOCK_PARITY=1)

Then runs GPU subtests (exiting with CTest skip code 77 if GPU/CUDA is unavailable):
  - PERF-06: Class2D --skip_rotate --gpu 0 & Class3D --skip_rotate --gpu 0 parity vs CPU,
             strict non-fallback check, Euler angle preservation, and RELION_STOCK_PARITY=1
             clean CPU fallback.
"""

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (
    generate_synthetic_dataset,
    gpu_skip_or_fail,
    has_usable_gpu,
    make_asymmetric_blob,
    parse_star_table,
    pearson_cc,
    read_mrc,
    write_mrc,
)


def run_cmd(cmd, env_extra=None, cwd=None, timeout=120):
    env = os.environ.copy()
    # Ensure a clean baseline unless explicitly requested by env_extra
    env.pop("RELION_STOCK_PARITY", None)
    if env_extra:
        for k, v in env_extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=cwd,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-3000:]}"
        )
    return res.stdout


def angle_diff_deg(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def test_perf14_tomo_bin_stack(bin_dir, tmp_root):
    """PERF-14: relion_tomo_bin_stack --bin 2 --0dc --j 2 streaming vs RELION_STOCK_PARITY=1."""
    bin_stack = os.path.join(bin_dir, "relion_tomo_bin_stack")
    work = os.path.join(tmp_root, "perf14_bin_stack")
    os.makedirs(work, exist_ok=True)

    nx, ny, nz = 64, 64, 8
    vol = []
    for z in range(nz):
        dc = 1.5 + 0.7 * z
        sl = []
        for y in range(ny):
            row = []
            for x in range(nx):
                dx = (x - 32.0 + 1.5 * (z - 3.5)) / 10.0
                dy = (y - 32.0 - 1.2 * (z - 3.5)) / 10.0
                val = (
                    dc
                    + 2.0 * math.exp(-0.5 * (dx * dx + dy * dy))
                    + 0.4 * math.sin(0.25 * x + 0.15 * y + 0.5 * z)
                    + 0.25 * math.cos(0.18 * x - 0.22 * y)
                )
                row.append(val)
            sl.append(row)
        vol.append(sl)

    in_mrc = os.path.join(work, "tilt_stack.mrc")
    out_fast = os.path.join(work, "binned_fast.mrc")
    out_stock = os.path.join(work, "binned_stock.mrc")
    write_mrc(in_mrc, vol, angpix=2.0, is_stack=False)

    run_cmd(
        [bin_stack, "--i", in_mrc, "--bin", "2", "--0dc", "--j", "2", "--o", out_fast],
        env_extra={"RELION_STOCK_PARITY": "0"},
    )
    run_cmd(
        [bin_stack, "--i", in_mrc, "--bin", "2", "--0dc", "--j", "2", "--o", out_stock],
        env_extra={"RELION_STOCK_PARITY": "1"},
    )

    fx, fy, fz, fv = read_mrc(out_fast)
    sx, sy, sz, sv = read_mrc(out_stock)
    assert (fx, fy, fz) == (32, 32, 8), f"Unexpected streaming shape: {(fx, fy, fz)}"
    assert (sx, sy, sz) == (32, 32, 8), f"Unexpected stock shape: {(sx, sy, sz)}"
    assert all(math.isfinite(v) for v in fv), "Non-finite value in binned_fast.mrc"

    # Confirm --0dc removed the large DC offset identically to Stock
    slice_sz = fx * fy
    for z in range(fz):
        sl_mean = sum(fv[z * slice_sz : (z + 1) * slice_sz]) / slice_sz
        st_mean = sum(sv[z * slice_sz : (z + 1) * slice_sz]) / slice_sz
        assert abs(sl_mean) < 1e-2, f"Slice {z} DC offset not removed by --0dc: {sl_mean}"
        assert abs(sl_mean - st_mean) < 1e-5, f"Slice {z} mean mismatch vs stock: fast={sl_mean} stock={st_mean}"

    max_abs = max(abs(a - b) for a, b in zip(fv, sv))
    cc = pearson_cc(fv, sv)
    print(f"[PERF-14] relion_tomo_bin_stack 64x64x8->32x32x8: max_abs_diff={max_abs:.3e} CC={cc:.6f}")
    assert max_abs < 1e-5, f"relion_tomo_bin_stack parity mismatch: max_abs_diff={max_abs}"

    # Odd-dimension stack (65x63x5) with BOTH --F (Fourier scaling) and real-space lowpass+subsample
    onx, ony, onz = 65, 63, 5
    odd_vol = []
    for z in range(onz):
        dc = -2.2 + 0.9 * z
        sl = []
        for y in range(ony):
            row = []
            for x in range(onx):
                dx = (x - 31.5 + 1.1 * (z - 2.0)) / 9.5
                dy = (y - 30.5 - 0.9 * (z - 2.0)) / 9.5
                val = (
                    dc
                    + 1.8 * math.exp(-0.5 * (dx * dx + dy * dy))
                    + 0.35 * math.sin(0.23 * x + 0.19 * y - 0.4 * z)
                    + 0.20 * math.cos(0.14 * x - 0.21 * y + 0.3 * z)
                )
                row.append(val)
            sl.append(row)
        odd_vol.append(sl)

    odd_in_mrc = os.path.join(work, "tilt_stack_odd.mrc")
    write_mrc(odd_in_mrc, odd_vol, angpix=2.0, is_stack=False)

    for tag, extra_flags in (("fourier_odd", ["--F"]), ("real_odd", [])):
        out_f = os.path.join(work, f"binned_{tag}_fast.mrc")
        out_s = os.path.join(work, f"binned_{tag}_stock.mrc")
        run_cmd(
            [bin_stack, "--i", odd_in_mrc, "--bin", "2", "--0dc", "--j", "2"] + extra_flags + ["--o", out_f],
            env_extra={"RELION_STOCK_PARITY": "0"},
        )
        run_cmd(
            [bin_stack, "--i", odd_in_mrc, "--bin", "2", "--0dc", "--j", "2"] + extra_flags + ["--o", out_s],
            env_extra={"RELION_STOCK_PARITY": "1"},
        )
        ofx, ofy, ofz, ofv = read_mrc(out_f)
        osx, osy, osz, osv = read_mrc(out_s)
        assert (ofx, ofy, ofz) == (32, 30, 5), f"Unexpected {tag} streaming shape: {(ofx, ofy, ofz)}"
        assert (osx, osy, osz) == (32, 30, 5), f"Unexpected {tag} stock shape: {(osx, osy, osz)}"
        assert all(math.isfinite(v) for v in ofv), f"Non-finite value in {out_f}"
        odd_max_abs = max(abs(a - b) for a, b in zip(ofv, osv))
        odd_cc = pearson_cc(ofv, osv)
        print(
            f"[PERF-14] relion_tomo_bin_stack ({tag}) 65x63x5->32x30x5: "
            f"max_abs_diff={odd_max_abs:.3e} CC={odd_cc:.6f}"
        )
        assert odd_max_abs < 1e-5, f"relion_tomo_bin_stack ({tag}) parity mismatch: max_abs_diff={odd_max_abs}"
        assert odd_cc >= 0.999999, f"relion_tomo_bin_stack ({tag}) CC mismatch: {odd_cc}"


def _parse_suggest_tvalue_output(out):
    patterns = {
        "sum_ori": r"Power of input map\s*=\s*([0-9eE.+\-]+)",
        "sum_msk": r"Power of masked map\s*=\s*([0-9eE.+\-]+)",
        "t_masked": r"Suggested T-value based on power in masked region:\s*([0-9eE.+\-]+)",
        "t_other": r"Suggested T-value based on power in other regions:\s*([0-9eE.+\-]+)",
    }
    parsed = {}
    for key, pat in patterns.items():
        m = re.search(pat, out)
        if not m:
            raise AssertionError(f"Could not parse '{key}' from relion_suggest_tvalue output:\n{out}")
        parsed[key] = float(m.group(1))
        assert math.isfinite(parsed[key]) and parsed[key] > 0.0, f"Invalid {key}={parsed[key]}"
    return parsed


def test_perf17_suggest_tvalue(bin_dir, tmp_root):
    """PERF-17a: relion_suggest_tvalue Parseval mode vs RELION_STOCK_PARITY=1."""
    tval_bin = os.path.join(bin_dir, "relion_suggest_tvalue")
    work = os.path.join(tmp_root, "perf17_suggest_tvalue")
    os.makedirs(work, exist_ok=True)

    box = 24
    vol = make_asymmetric_blob(box=box, sym="C1")
    # Build a smooth off-center spherical soft mask strictly in [0, 1]
    mask = []
    cx, cy, cz = 14.0, 11.0, 12.5
    r_in, r_out = 4.5, 7.5
    for k in range(box):
        sl = []
        for i in range(box):
            row = []
            for j in range(box):
                r = math.sqrt((j - cx) ** 2 + (i - cy) ** 2 + (k - cz) ** 2)
                if r <= r_in:
                    m = 1.0
                elif r >= r_out:
                    m = 0.0
                else:
                    m = 0.5 * (1.0 + math.cos(math.pi * (r - r_in) / (r_out - r_in)))
                row.append(m)
            sl.append(row)
        mask.append(sl)

    map_mrc = os.path.join(work, "map.mrc")
    mask_mrc = os.path.join(work, "mask.mrc")
    write_mrc(map_mrc, vol, angpix=2.0, is_stack=False)
    write_mrc(mask_mrc, mask, angpix=2.0, is_stack=False)

    # Use --try 0 for exact deterministic parity on both masked and shifted T-values
    out_fast = run_cmd(
        [tval_bin, "--map", map_mrc, "--mask", mask_mrc, "--T", "4", "--try", "0"],
        env_extra={"RELION_STOCK_PARITY": "0"},
    )
    out_stock = run_cmd(
        [tval_bin, "--map", map_mrc, "--mask", mask_mrc, "--T", "4", "--try", "0"],
        env_extra={"RELION_STOCK_PARITY": "1"},
    )
    p_fast = _parse_suggest_tvalue_output(out_fast)
    p_stock = _parse_suggest_tvalue_output(out_stock)

    tval_tol = 1e-4 if binary_is_fp32_cpu(bin_dir) else 1e-5
    for key in ("sum_ori", "sum_msk", "t_masked", "t_other"):
        rel_err = abs(p_fast[key] - p_stock[key]) / max(1e-12, abs(p_stock[key]))
        assert rel_err < tval_tol, (
            f"relion_suggest_tvalue {key} mismatch: fast={p_fast[key]} stock={p_stock[key]} rel_err={rel_err}"
        )

    # Also exercise the random-shift loop (--try 4) and verify deterministic t_masked parity
    out_fast_loop = run_cmd(
        [tval_bin, "--map", map_mrc, "--mask", mask_mrc, "--T", "4", "--try", "4"],
        env_extra={"RELION_STOCK_PARITY": "0"},
    )
    p_loop = _parse_suggest_tvalue_output(out_fast_loop)
    rel_masked = abs(p_loop["t_masked"] - p_stock["t_masked"]) / max(1e-12, abs(p_stock["t_masked"]))
    assert rel_masked < tval_tol, f"relion_suggest_tvalue (--try 4) t_masked mismatch: rel_err={rel_masked}"

    # Odd non-cubic 25x23x21 box check: verifies Parseval exactness on odd + non-cubic dimensions
    onx, ony, onz = 25, 23, 21
    odd_vol = []
    odd_mask = []
    ocx, ocy, ocz = 13.2, 10.7, 11.4
    or_in, or_out = 4.0, 7.0
    for k in range(onz):
        v_sl = []
        m_sl = []
        for i in range(ony):
            v_row = []
            m_row = []
            for j in range(onx):
                dx = (j - 12.0) / 5.5
                dy = (i - 11.0) / 5.0
                dz = (k - 10.0) / 4.5
                val = (
                    1.2 * math.exp(-0.5 * (dx * dx + dy * dy + dz * dz))
                    + 0.45 * math.sin(0.31 * j - 0.27 * i + 0.23 * k)
                    + 0.25 * math.cos(0.19 * j + 0.37 * i - 0.29 * k)
                )
                v_row.append(val)
                r = math.sqrt((j - ocx) ** 2 + (i - ocy) ** 2 + (k - ocz) ** 2)
                if r <= or_in:
                    mv = 1.0
                elif r >= or_out:
                    mv = 0.0
                else:
                    mv = 0.5 * (1.0 + math.cos(math.pi * (r - or_in) / (or_out - or_in)))
                m_row.append(mv)
            v_sl.append(v_row)
            m_sl.append(m_row)
        odd_vol.append(v_sl)
        odd_mask.append(m_sl)

    odd_map_mrc = os.path.join(work, "map_odd_25x23x21.mrc")
    odd_mask_mrc = os.path.join(work, "mask_odd_25x23x21.mrc")
    write_mrc(odd_map_mrc, odd_vol, angpix=2.0, is_stack=False)
    write_mrc(odd_mask_mrc, odd_mask, angpix=2.0, is_stack=False)

    out_odd_fast = run_cmd(
        [tval_bin, "--map", odd_map_mrc, "--mask", odd_mask_mrc, "--T", "4", "--try", "0"],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_SUGGEST_TVALUE_OPT": "2"},
    )
    out_odd_stock = run_cmd(
        [tval_bin, "--map", odd_map_mrc, "--mask", odd_mask_mrc, "--T", "4", "--try", "0"],
        env_extra={"RELION_STOCK_PARITY": "1"},
    )
    p_odd_fast = _parse_suggest_tvalue_output(out_odd_fast)
    p_odd_stock = _parse_suggest_tvalue_output(out_odd_stock)
    for key in ("sum_ori", "sum_msk", "t_masked", "t_other"):
        rel_err = abs(p_odd_fast[key] - p_odd_stock[key]) / max(1e-12, abs(p_odd_stock[key]))
        assert rel_err < tval_tol, (
            f"relion_suggest_tvalue 25x23x21 {key} mismatch: "
            f"fast={p_odd_fast[key]} stock={p_odd_stock[key]} rel_err={rel_err}"
        )

    print(
        f"[PERF-17a] relion_suggest_tvalue: t_masked={p_fast['t_masked']:.6f} "
        f"(stock={p_stock['t_masked']:.6f}), t_other={p_fast['t_other']:.6f}; "
        f"odd 25x23x21 t_masked={p_odd_fast['t_masked']:.6f} PASS"
    )


def test_perf17_particle_reposition(bin_dir, tmp_root):
    """PERF-17b: relion_particle_reposition hash-map mode vs RELION_STOCK_PARITY=1 bit-identical STAR."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    repos_bin = os.path.join(bin_dir, "relion_particle_reposition")
    work = os.path.join(tmp_root, "perf17_reposition")
    mics_dir = os.path.join(work, "Micrographs")
    os.makedirs(mics_dir, exist_ok=True)

    # Create 3 synthetic 64x64 micrographs (2 with particles, 1 empty) with non-zero stddev
    mic_rel_paths = [
        "Micrographs/mic_001.mrc",
        "Micrographs/mic_002.mrc",
        "Micrographs/mic_003.mrc",
    ]
    for mi, rel_p in enumerate(mic_rel_paths):
        sl = []
        for y in range(64):
            row = []
            for x in range(64):
                v = 0.5 * math.sin(0.17 * x + 0.11 * y + mi) + 0.25 * math.cos(0.09 * x - 0.13 * y)
                row.append(v)
            sl.append(row)
        write_mrc(os.path.join(work, rel_p), [sl], angpix=2.0, is_stack=False)

    # Create a tiny synthetic 12-particle 24x24 dataset and augment with MicrographName + Coordinates
    ref_mrc, raw_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=12, box=24, angpix=2.0, sym="C1"
    )
    cols, rows = parse_star_table(raw_star, "data_particles")
    assert len(rows) == 12

    part_star = os.path.join(work, "particles_with_mics.star")
    with open(part_star, "w") as fh:
        fh.write("\ndata_optics\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnVoltage #3\n")
        fh.write("_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n")
        fh.write("_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8\n")
        fh.write("opticsGroup1 1 300.0 2.7 0.1 2.0000 24 2\n")
        fh.write("\ndata_particles\nloop_\n")
        out_cols = list(cols)
        for extra_c in ("_rlnMicrographName", "_rlnCoordinateX", "_rlnCoordinateY"):
            if extra_c not in out_cols:
                out_cols.append(extra_c)
        for ci, c in enumerate(out_cols, 1):
            fh.write(f"{c} #{ci}\n")
        for ri, row in enumerate(rows):
            # Assign particles across mic_001 and mic_002 (leaving mic_003 with 0 particles)
            row_copy = dict(row)
            row_copy["_rlnMicrographName"] = mic_rel_paths[ri % 2]
            row_copy["_rlnCoordinateX"] = f"{20.0 + 6.0 * (ri % 4):.2f}"
            row_copy["_rlnCoordinateY"] = f"{20.0 + 7.0 * ((ri // 4) % 3):.2f}"
            fh.write(" ".join(row_copy[c] for c in out_cols) + "\n")

    mics_star = os.path.join(work, "micrographs.star")
    with open(mics_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnMicrographPixelSize #3\n")
        fh.write("_rlnVoltage #4\n_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("opticsGroup1 1 2.0000 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_micrographs\n\nloop_\n")
        fh.write("_rlnMicrographName #1\n_rlnOpticsGroup #2\n")
        for rel_p in mic_rel_paths:
            fh.write(f"{rel_p} 1\n")

    # Produce an authentic optimiser.star & data.star via a fast 1-iteration CPU Class3D --skip_align
    run_cmd(
        [
            refine_bin,
            "--i", part_star,
            "--ref", ref_mrc,
            "--o", os.path.join(work, "run"),
            "--K", "1",
            "--sym", "C1",
            "--iter", "1",
            "--skip_align",
            "--particle_diameter", "36",
            "--angpix", "2.0",
            "--j", "2",
            "--dont_combine_weights_via_disc",
            "--no_parallel_disc_io",
            "--zero_mask",
            "--random_seed", "1",
            "--verb", "0",
        ],
        cwd=work,
    )

    opt_star = os.path.join(work, "run_it001_optimiser.star")
    data_star = os.path.join(work, "run_it001_data.star")
    assert os.path.isfile(opt_star), f"Missing optimiser star: {opt_star}"

    def run_reposition_and_capture(stock_parity_val):
        odir_rel = "out_repo"
        odir_abs = os.path.join(work, odir_rel)
        if os.path.exists(odir_abs):
            shutil.rmtree(odir_abs)
        os.makedirs(odir_abs, exist_ok=True)
        run_cmd(
            [
                repos_bin,
                "--i", "micrographs.star",
                "--opt", "run_it001_optimiser.star",
                "--data", "run_it001_data.star",
                "--odir", odir_rel,
            ],
            env_extra={"RELION_STOCK_PARITY": stock_parity_val},
            cwd=work,
        )
        captured_stars = {}
        captured_mrcs = {}
        for root, _, files in os.walk(odir_abs):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, odir_abs)
                if fn.endswith(".star"):
                    with open(full, "rb") as fh:
                        captured_stars[rel] = fh.read()
                elif fn.endswith(".mrc"):
                    captured_mrcs[rel] = read_mrc(full)
        return captured_stars, captured_mrcs

    stars_fast, mrcs_fast = run_reposition_and_capture("0")
    stars_stock, mrcs_stock = run_reposition_and_capture("1")

    assert "micrographs_reposition.star" in stars_fast, f"Missing output STAR: {list(stars_fast)}"
    assert set(stars_fast.keys()) == set(stars_stock.keys()), (
        f"STAR file set mismatch: {sorted(stars_fast)} vs {sorted(stars_stock)}"
    )
    for rel in sorted(stars_fast.keys()):
        assert stars_fast[rel] == stars_stock[rel], (
            f"relion_particle_reposition STAR {rel} is NOT bit-identical vs RELION_STOCK_PARITY=1!"
        )

    assert len(mrcs_fast) == 2, f"Expected 2 repositioned micrographs, got {sorted(mrcs_fast)}"
    assert set(mrcs_fast.keys()) == set(mrcs_stock.keys())
    max_mrc_diff = 0.0
    for rel in sorted(mrcs_fast.keys()):
        nx_f, ny_f, nz_f, vf = mrcs_fast[rel]
        nx_s, ny_s, nz_s, vs = mrcs_stock[rel]
        assert (nx_f, ny_f, nz_f) == (nx_s, ny_s, nz_s) == (64, 64, 1)
        assert all(math.isfinite(v) for v in vf)
        max_mrc_diff = max(max_mrc_diff, max(abs(a - b) for a, b in zip(vf, vs)))
    assert max_mrc_diff < 1e-6, f"Repositioned MRC diff too large: {max_mrc_diff}"
    print(
        f"[PERF-17b] relion_particle_reposition: {len(stars_fast)} STAR files bit-identical, "
        f"max_mrc_diff={max_mrc_diff:.3e} PASS"
    )


def test_perf18_catalogue_tomos(bin_dir, tmp_root):
    """PERF-18: relion_tomo_catalogue_tomos single-slice read vs RELION_STOCK_PARITY=1."""
    cat_bin = os.path.join(bin_dir, "relion_tomo_catalogue_tomos")
    work = os.path.join(tmp_root, "perf18_catalogue_tomos")
    os.makedirs(work, exist_ok=True)

    tomo_lines = []
    for t in range(3):
        ts_path = os.path.join(work, f"ts_{t}.mrc")
        vol = []
        for z in range(7):
            sl = []
            for y in range(32):
                row = []
                for x in range(32):
                    # Distinct value per (t, z) so reading wrong slice would immediately fail parity
                    val = (
                        0.4 * (t + 1)
                        + 0.3 * (z - 3)
                        + math.sin(0.22 * x + 0.17 * y + 0.5 * t + 0.8 * z)
                    )
                    row.append(val)
                sl.append(row)
            vol.append(sl)
        write_mrc(ts_path, vol, angpix=2.0, is_stack=False)
        tomo_lines.append(f"{t} {ts_path} dummy_proj dummy_ctf dummy_dose\n")

    tomolist_fn = os.path.join(work, "tomolist.txt")
    with open(tomolist_fn, "w") as fh:
        fh.writelines(tomo_lines)

    out_fast = os.path.join(work, "cat_fast")
    out_stock = os.path.join(work, "cat_stock")

    run_cmd(
        [cat_bin, "--t", tomolist_fn, "--bin", "2", "--j", "2", "--o", out_fast],
        env_extra={"RELION_STOCK_PARITY": "0"},
    )
    run_cmd(
        [cat_bin, "--t", tomolist_fn, "--bin", "2", "--j", "2", "--o", out_stock],
        env_extra={"RELION_STOCK_PARITY": "1"},
    )

    with open(out_fast + "_indices.dat", "rb") as f1, open(out_stock + "_indices.dat", "rb") as f2:
        assert f1.read() == f2.read(), "catalogue_tomos indices.dat mismatch"

    fx, fy, fz, fv = read_mrc(out_fast + "_catalogue.mrc")
    sx, sy, sz, sv = read_mrc(out_stock + "_catalogue.mrc")
    assert (fx, fy, fz) == (16, 16, 3), f"Unexpected catalogue shape: {(fx, fy, fz)}"
    assert (sx, sy, sz) == (16, 16, 3)
    assert all(math.isfinite(v) for v in fv), "Non-finite value in catalogue_tomos output"
    max_abs = max(abs(a - b) for a, b in zip(fv, sv))
    print(f"[PERF-18] relion_tomo_catalogue_tomos 3x32x32x7->16x16x3: max_abs_diff={max_abs:.3e} PASS")
    assert max_abs < 1e-5, f"catalogue_tomos parity mismatch: max_abs_diff={max_abs}"


def _assert_gpu_not_fallback(stdout_text, label):
    forbidden = (
        "Will continue on CPU",
        "no GPU context allocated",
        "not applicable",
        "compiled without CUDA",
    )
    for msg in forbidden:
        assert msg not in stdout_text, (
            f"{label} unexpectedly fell back to CPU (found '{msg}'):\n{stdout_text[-2000:]}"
        )
    positive_markers = (
        "mapped to device 0",
        "CUDA GPU",
        "GPU acceleration",
        "device 0",
    )
    assert any(m in stdout_text for m in positive_markers), (
        f"{label} did not report active GPU execution in stdout:\n{stdout_text[-2000:]}"
    )


def _assert_angles_preserved(in_rows, out_rows, label):
    assert len(in_rows) == len(out_rows), f"{label}: particle count mismatch ({len(in_rows)} vs {len(out_rows)})"
    in_by_img = {r["_rlnImageName"]: r for r in in_rows}
    out_by_img = {r["_rlnImageName"]: r for r in out_rows}
    assert set(in_by_img.keys()) == set(out_by_img.keys()), f"{label}: image name set mismatch"

    max_err = 0.0
    for img, r_in in in_by_img.items():
        r_out = out_by_img[img]
        for col in ("_rlnAngleRot", "_rlnAngleTilt", "_rlnAnglePsi"):
            assert col in r_out, f"{label}: missing column {col} in output data.star"
            a_in = float(r_in[col])
            a_out = float(r_out[col])
            diff = angle_diff_deg(a_in, a_out)
            max_err = max(max_err, diff)
            assert diff < 1e-4, (
                f"{label}: {col} changed for {img}: input={a_in} output={a_out} (diff={diff})"
            )
    return max_err


def test_perf06_skip_rotate_gpu(bin_dir, tmp_root):
    """PERF-06: Class2D & Class3D --skip_rotate --gpu 0 parity vs CPU, Euler preservation, & STOCK_PARITY fallback."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    work = os.path.join(tmp_root, "perf06_skip_rotate")
    os.makedirs(work, exist_ok=True)

    ref_mrc, part_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=24, box=24, angpix=2.0, sym="C1"
    )
    _, in_rows = parse_star_table(part_star, "data_particles")
    assert len(in_rows) == 24

    common_args = [
        refine_bin,
        "--i", part_star,
        "--skip_rotate",
        "--K", "2",
        "--iter", "2",
        "--offset_range", "2",
        "--offset_step", "1",
        "--pad", "2",
        "--particle_diameter", "40",
        "--angpix", "2.0",
        "--j", "2",
        "--pool", "16",
        "--dont_combine_weights_via_disc",
        "--no_parallel_disc_io",
        "--zero_mask",
        "--random_seed", "1",
        "--perturb", "0",
        "--verb", "1",
    ]

    # 1. Class3D --skip_rotate (CPU vs GPU + RELION_STOCK_PARITY=1 fallback)
    c3d_extra = ["--ref", ref_mrc, "--sym", "C1"]
    c3d_cpu_out = os.path.join(work, "c3d_cpu")
    c3d_gpu_out = os.path.join(work, "c3d_gpu")
    c3d_sp_out = os.path.join(work, "c3d_stock_parity")

    run_cmd(
        common_args + c3d_extra + ["--o", c3d_cpu_out],
        env_extra={"RELION_SKIP_ROTATE_GPU": "0", "RELION_STOCK_PARITY": "0"},
    )
    out_c3d_gpu = run_cmd(
        common_args + c3d_extra + ["--o", c3d_gpu_out, "--gpu", "0"],
        env_extra={"RELION_SKIP_ROTATE_GPU": "1", "RELION_STOCK_PARITY": "0"},
    )
    _assert_gpu_not_fallback(out_c3d_gpu, "Class3D --skip_rotate --gpu 0")

    c3d_ccs = []
    for k in (1, 2):
        _, _, _, v_cpu = read_mrc(f"{c3d_cpu_out}_it002_class{k:03d}.mrc")
        _, _, _, v_gpu = read_mrc(f"{c3d_gpu_out}_it002_class{k:03d}.mrc")
        assert all(math.isfinite(v) for v in v_gpu), f"Non-finite Class3D GPU map class{k:03d}"
        cc = pearson_cc(v_cpu, v_gpu)
        c3d_ccs.append(cc)
        assert cc >= 0.999, f"Class3D --skip_rotate class{k:03d} GPU vs CPU CC too low: {cc}"

    _, r_c3d_gpu = parse_star_table(f"{c3d_gpu_out}_it002_data.star", "data_particles")
    c3d_ang_err = _assert_angles_preserved(in_rows, r_c3d_gpu, "Class3D --skip_rotate --gpu 0")

    out_c3d_sp = run_cmd(
        common_args + c3d_extra + ["--o", c3d_sp_out, "--gpu", "0"],
        env_extra={"RELION_STOCK_PARITY": "1"},
    )
    assert "Will continue on CPU" in out_c3d_sp or "no GPU context allocated" in out_c3d_sp, (
        f"Class3D RELION_STOCK_PARITY=1 did not cleanly fall back to CPU:\n{out_c3d_sp[-1500:]}"
    )
    _, _, _, v_c3d_sp = read_mrc(f"{c3d_sp_out}_it002_class001.mrc")
    assert all(math.isfinite(v) for v in v_c3d_sp), "Non-finite Class3D RELION_STOCK_PARITY=1 map"
    print(
        f"[PERF-06] Class3D --skip_rotate: CC={[round(c, 6) for c in c3d_ccs]}, "
        f"max_euler_err={c3d_ang_err:.2e} deg, STOCK_PARITY fallback PASS"
    )

    # 2. Class2D --skip_rotate (CPU vs GPU + RELION_STOCK_PARITY=1 fallback)
    c2d_cpu_out = os.path.join(work, "c2d_cpu")
    c2d_gpu_out = os.path.join(work, "c2d_gpu")
    c2d_sp_out = os.path.join(work, "c2d_stock_parity")

    run_cmd(
        common_args + ["--o", c2d_cpu_out],
        env_extra={"RELION_SKIP_ROTATE_GPU": "0", "RELION_STOCK_PARITY": "0"},
    )
    out_c2d_gpu = run_cmd(
        common_args + ["--o", c2d_gpu_out, "--gpu", "0"],
        env_extra={"RELION_SKIP_ROTATE_GPU": "1", "RELION_STOCK_PARITY": "0"},
    )
    _assert_gpu_not_fallback(out_c2d_gpu, "Class2D --skip_rotate --gpu 0")

    nx_c, ny_c, nz_c, v2_cpu = read_mrc(f"{c2d_cpu_out}_it002_classes.mrcs")
    nx_g, ny_g, nz_g, v2_gpu = read_mrc(f"{c2d_gpu_out}_it002_classes.mrcs")
    assert (nx_c, ny_c, nz_c) == (nx_g, ny_g, nz_g) == (24, 24, 2)
    assert all(math.isfinite(v) for v in v2_gpu), "Non-finite Class2D GPU classes.mrcs"
    c2d_cc_all = pearson_cc(v2_cpu, v2_gpu)
    assert c2d_cc_all >= 0.999, f"Class2D --skip_rotate GPU vs CPU stack CC too low: {c2d_cc_all}"
    sl_sz = nx_c * ny_c
    for k in range(nz_c):
        s_cpu = v2_cpu[k * sl_sz : (k + 1) * sl_sz]
        s_gpu = v2_gpu[k * sl_sz : (k + 1) * sl_sz]
        if max(abs(x) for x in s_cpu) > 1e-8:
            c2d_cc_k = pearson_cc(s_cpu, s_gpu)
            assert c2d_cc_k >= 0.999, f"Class2D --skip_rotate class {k+1} CC too low: {c2d_cc_k}"

    _, r_c2d_gpu = parse_star_table(f"{c2d_gpu_out}_it002_data.star", "data_particles")
    c2d_ang_err = _assert_angles_preserved(in_rows, r_c2d_gpu, "Class2D --skip_rotate --gpu 0")

    out_c2d_sp = run_cmd(
        common_args + ["--o", c2d_sp_out, "--gpu", "0"],
        env_extra={"RELION_STOCK_PARITY": "1"},
    )
    assert "Will continue on CPU" in out_c2d_sp or "no GPU context allocated" in out_c2d_sp, (
        f"Class2D RELION_STOCK_PARITY=1 did not cleanly fall back to CPU:\n{out_c2d_sp[-1500:]}"
    )
    _, _, _, v2_sp = read_mrc(f"{c2d_sp_out}_it002_classes.mrcs")
    assert all(math.isfinite(v) for v in v2_sp), "Non-finite Class2D RELION_STOCK_PARITY=1 stack"
    print(
        f"[PERF-06] Class2D --skip_rotate: stack CC={c2d_cc_all:.6f}, "
        f"max_euler_err={c2d_ang_err:.2e} deg, STOCK_PARITY fallback PASS"
    )


def binary_is_fp32_cpu(bin_dir):
    """Detect whether RELION was compiled with DoublePrec_CPU=OFF (RELION_SINGLE_PRECISION)."""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("DoublePrec_CPU:BOOL="):
                    return line.strip().endswith("=OFF")
    return False


def binary_has_cuda(bin_dir, refine_bin):
    """Detect whether relion_refine was compiled with CUDA enabled."""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("CUDA:BOOL="):
                    return line.strip().endswith("=ON")
    ldd_bin = shutil.which("ldd")
    if ldd_bin:
        r = subprocess.run([ldd_bin, refine_bin], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
        if r.returncode == 0:
            return ("libcudart" in r.stdout) or ("libcublas" in r.stdout) or ("libcufft" in r.stdout)
    return True


def test_odd_box_skip_align_gpu(bin_dir, tmp_root):
    """Regression: odd-box (31^3) GPU --skip_align must match CPU parity (CenterFFTbySign requires even box)."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    work = os.path.join(tmp_root, "odd_box_skip_align_gpu")
    os.makedirs(work, exist_ok=True)
    ref_mrc, part_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=24, box=31, angpix=2.0, sym="C1"
    )
    out_cpu = os.path.join(work, "cpu_odd")
    out_gpu = os.path.join(work, "gpu_odd")
    base_args = [
        refine_bin,
        "--i", part_star,
        "--ref", ref_mrc,
        "--sym", "C1",
        "--K", "1",
        "--iter", "2",
        "--skip_align",
        "--zero_mask",
        "--flatten_solvent",
        "--particle_diameter", "48",
        "--angpix", "2.0",
        "--dont_check_norm",
        "--random_seed", "42",
        "--j", "2",
        "--verb", "0",
    ]
    run_cmd(base_args + ["--o", out_cpu], env_extra={"RELION_STOCK_PARITY": "1"})
    run_cmd(base_args + ["--o", out_gpu, "--gpu", "0"], env_extra={"RELION_STOCK_PARITY": "0"})

    _, _, _, v_cpu = read_mrc(f"{out_cpu}_it002_class001.mrc")
    _, _, _, v_gpu = read_mrc(f"{out_gpu}_it002_class001.mrc")
    cc = pearson_cc(v_cpu, v_gpu)
    assert cc >= 0.99999, f"Odd-box 31^3 GPU --skip_align parity regression: CC={cc:.8f}"
    print(f"[OddBox] 31^3 GPU --skip_align vs CPU parity: CC={cc:.8f} PASS")


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: test_wave4_perf_parity.py <relion_bin_dir>\n")
        sys.exit(2)
    bin_dir = sys.argv[1]

    with tempfile.TemporaryDirectory(prefix="relion_cli_wave4_perf_") as tmp_root:
        # Always run CPU parity subtests unconditionally
        test_perf14_tomo_bin_stack(bin_dir, tmp_root)
        test_perf17_suggest_tvalue(bin_dir, tmp_root)
        test_perf17_particle_reposition(bin_dir, tmp_root)
        test_perf18_catalogue_tomos(bin_dir, tmp_root)

        refine_bin = os.path.join(bin_dir, "relion_refine")
        if not binary_has_cuda(bin_dir, refine_bin):
            print("[Wave 4] relion_refine compiled without CUDA; CPU parity subtests passed (skipping GPU subtests).")
            return

        # GPU parity subtests (return CTest skip code 77 if GPU unavailable at runtime)
        if not has_usable_gpu():
            gpu_skip_or_fail("No usable CUDA GPU detected for PERF-06 (--skip_rotate --gpu 0)")

        test_perf06_skip_rotate_gpu(bin_dir, tmp_root)
        test_odd_box_skip_align_gpu(bin_dir, tmp_root)


if __name__ == "__main__":
    main()
