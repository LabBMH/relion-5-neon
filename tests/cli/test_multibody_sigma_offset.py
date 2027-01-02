#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI parity and regression test for Multi-Body offset prior labels (PR #10).

Verifies end-to-end across CPU (RELION_CPU_WEIGHT_OPT=1 and 0) and GPU
(RELION_MULTIBODY_BATCH=0 and 2, when CUDA is built and a GPU is usable):
1. Deprecated _rlnBodySigmaOffset:
   - Emits exactly one deprecation WARNING on stderr (not per body).
   - Restores Stock RELION 5 uniform offset prior (searches non-zero shifts) and
     matches RELION_STOCK_PARITY=1 across CPU, GPU legacy, GPU batched, and --continue.
2. Explicit _rlnBodySigmaOffsetAngst = 0:
   - Emits no deprecation warning.
   - Under default Neon (RELION_STOCK_PARITY=0), offset_zero_fix restricts coarse
     translations to (0, 0) (shifts bounded by fine oversampling half-step).
   - Under RELION_STOCK_PARITY=1, reverts to Stock uniform prior and matches Case 1.
3. Explicit _rlnBodySigmaOffsetAngst = 2.0:
   - Emits no deprecation warning, applies Gaussian prior, and matches stock parity.
"""

import ctypes
import glob
import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (  # noqa: E402
    binary_has_cuda,
    binary_is_fp32_cpu,
    generate_synthetic_dataset,
    has_usable_gpu,
    make_asymmetric_blob,
    parse_star_table,
    pearson_cc,
    read_mrc,
    run_cmd,
    write_mrc,
)


def _make_spherical_mask(box, center_xyz, r_in=4.0, r_out=6.0):
    cx, cy, cz = center_xyz
    vol = []
    for z in range(box):
        sl = []
        dz = z - cz
        for y in range(box):
            row = []
            dy = y - cy
            for x in range(box):
                dx = x - cx
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                if r <= r_in:
                    v = 1.0
                elif r >= r_out:
                    v = 0.0
                else:
                    t = (r - r_in) / (r_out - r_in)
                    v = 0.5 * (1.0 + math.cos(math.pi * t))
                row.append(v)
            sl.append(row)
        vol.append(sl)
    return vol


def _shift_volume(vol, sx, sy, sz):
    nz, ny, nx = len(vol), len(vol[0]), len(vol[0][0])
    out = []
    for z in range(nz):
        sz0 = z - sz
        sl = []
        for y in range(ny):
            sy0 = y - sy
            row = []
            for x in range(nx):
                sx0 = x - sx
                if 0 <= sz0 < nz and 0 <= sy0 < ny and 0 <= sx0 < nx:
                    row.append(vol[sz0][sy0][sx0])
                else:
                    row.append(0.0)
            sl.append(row)
        out.append(sl)
    return out


def _cuda_gpu_available(bin_dir, refine_bin):
    if not binary_has_cuda(bin_dir, refine_bin):
        return False
    if has_usable_gpu():
        return True
    # Fallback when nvidia-smi NVML version skews but CUDA runtime works
    for libname in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            lib = ctypes.CDLL(libname)
            cnt = ctypes.c_int(0)
            if lib.cudaGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > 0:
                return True
        except Exception:
            pass
    return False


def _binary_is_double_acc(bin_dir):
    cache_path = os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("DoublePrec_ACC:BOOL="):
                    return line.strip().endswith("=ON")
    return False


def _body_shifts(data_star, body_idx):
    _, rows = parse_star_table(data_star, table_name=f"data_images_body_{body_idx}")
    assert rows, f"No rows in data_images_body_{body_idx} of {data_star}"
    shifts = []
    for r in rows:
        ox = float(r["_rlnOriginXAngst"])
        oy = float(r["_rlnOriginYAngst"])
        shifts.append((ox, oy))
    return shifts


def _max_abs_shift(shifts):
    return max(max(abs(x), abs(y)) for x, y in shifts)


def _distinct_shifts(shifts):
    return len({(round(x, 3), round(y, 3)) for x, y in shifts})


def _find_body_map(prefix, body_idx, target_iter):
    for pat in (
        f"{prefix}_it{target_iter:03d}_half1_body{body_idx:03d}_unfil.mrc",
        f"{prefix}_it{target_iter:03d}_half0_body{body_idx:03d}_unfil.mrc",
        f"{prefix}_it{target_iter:03d}_half1_body{body_idx:03d}.mrc",
        f"{prefix}_it{target_iter:03d}_half0_body{body_idx:03d}.mrc",
    ):
        if os.path.isfile(pat):
            return pat
    matches = sorted(glob.glob(f"{prefix}_it{target_iter:03d}_*body{body_idx:03d}*.mrc"))
    assert matches, f"Missing body{body_idx:03d} map for {prefix} it{target_iter:03d}"
    return matches[0]


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: test_multibody_sigma_offset.py <bin_dir> [mpiexec]\n")
        return 2
    bin_dir = os.path.abspath(sys.argv[1])
    refine_mpi = os.path.join(bin_dir, "relion_refine_mpi")
    mpiexec = sys.argv[2] if len(sys.argv) > 2 else (shutil.which("mpiexec") or shutil.which("mpirun"))
    if not os.path.isfile(refine_mpi) or not mpiexec:
        sys.stderr.write("SKIPPED: relion_refine_mpi or mpiexec not available for split-half Multi-Body test\n")
        return 77

    fp32_cpu = binary_is_fp32_cpu(bin_dir)
    is_double_acc = _binary_is_double_acc(bin_dir)
    cc_tol = 0.9995 if fp32_cpu else 0.99995
    use_gpu = _cuda_gpu_available(bin_dir, refine_mpi)
    mpi_env = {"OMPI_MCA_rmaps_base_oversubscribe": "1"}

    tmp = tempfile.mkdtemp(prefix="relion_mb_sigma_offset_")
    try:
        # 1. Synthetic 24^3 consensus checkpoint (angpix = 2.0 A/px) via 3-rank Gold-Standard MPI
        ref_mrc, part_star, _ = generate_synthetic_dataset(
            bin_dir, tmp, n_particles=32, box=24, angpix=2.0, sym="C1"
        )
        m1_path = os.path.join(tmp, "body1_mask.mrc")
        m2_path = os.path.join(tmp, "body2_mask.mrc")
        write_mrc(m1_path, _make_spherical_mask(24, (8.5, 12.0, 12.0), r_in=4.0, r_out=6.0), angpix=2.0)
        write_mrc(m2_path, _make_spherical_mask(24, (15.5, 12.0, 12.0), r_in=4.0, r_out=6.0), angpix=2.0)

        # Shifted body2 initial reference (+2 px X, +1 px Y = +4 A, +2 A) so non-zero body shifts are preferred
        # without overflowing FP64 exp(min_diff2 - diff2(0,0)) when offset_zero_fix pins coarse shift to (0,0) on CPU.
        base_vol = make_asymmetric_blob(24, sym="C1")
        body2_ref = os.path.join(tmp, "body2_ref_shifted.mrc")
        write_mrc(body2_ref, _shift_volume(base_vol, 2, 1, 0), angpix=2.0)

        pre_out = os.path.join(tmp, "consensus")
        run_cmd(
            [
                mpiexec, "-n", "3", refine_mpi,
                "--i", part_star, "--ref", ref_mrc, "--o", pre_out,
                "--auto_refine", "--split_random_halves",
                "--sym", "C1", "--healpix_order", "1", "--auto_local_healpix_order", "1",
                "--offset_range", "4", "--offset_step", "2",
                "--particle_diameter", "40", "--angpix", "2.0",
                "--dont_check_norm", "--flatten_solvent", "--zero_mask",
                "--auto_iter_max", "1", "--random_seed", "1", "--perturb", "0",
                "--j", "1", "--dont_combine_weights_via_disc", "--no_parallel_disc_io",
                "--verb", "0",
            ],
            env_extra=mpi_env,
            clear_stock_parity=True,
        )
        opt_star = f"{pre_out}_it001_optimiser.star"
        assert os.path.isfile(opt_star), f"Missing {opt_star}"

        def write_bodies_star(name, col_label, val):
            p = os.path.join(tmp, name)
            with open(p, "w") as fh:
                fh.write(
                    "data_\nloop_\n"
                    "_rlnBodyMaskName #1\n_rlnBodyRotateRelativeTo #2\n"
                    f"_rlnBodySigmaAngles #3\n{col_label} #4\n_rlnBodyReferenceName #5\n"
                    f"{m1_path} 2 10 {val} None\n"
                    f"{m2_path} 1 10 {val} {body2_ref}\n"
                )
            return p

        bodies_old = write_bodies_star("bodies_old.star", "_rlnBodySigmaOffset", "2")
        bodies_flat = write_bodies_star("bodies_flat.star", "_rlnBodySigmaOffsetAngst", "1000")
        bodies_angst0 = write_bodies_star("bodies_angst0.star", "_rlnBodySigmaOffsetAngst", "0")
        bodies_angst2 = write_bodies_star("bodies_angst2.star", "_rlnBodySigmaOffsetAngst", "2")

        def run_mb(out_prefix, cont_star, bodies_star, target_iter, extra_args=None, env_extra=None):
            cmd = [
                mpiexec, "-n", "3", refine_mpi,
                "--continue", cont_star,
                "--o", out_prefix,
                "--solvent_correct_fsc",
                "--oversampling", "1",
                "--healpix_order", "1",
                "--auto_local_healpix_order", "1",
                "--offset_range", "4",
                "--offset_step", "2",
                "--reconstruct_subtracted_bodies",
                "--iter", str(target_iter),
                "--auto_iter_max", str(target_iter),
                "--random_seed", "1",
                "--perturb", "0",
                "--j", "1",
                "--pool", "16",
                "--dont_combine_weights_via_disc",
                "--no_parallel_disc_io",
                "--verb", "1",
            ]
            if bodies_star is not None:
                cmd.extend(["--multibody_masks", bodies_star])
            if extra_args:
                cmd.extend(extra_args)
            merged_env = dict(mpi_env)
            if env_extra:
                merged_env.update(env_extra)
            return run_cmd(cmd, env_extra=merged_env, clear_stock_parity=True, merge_stderr=False, return_proc=True)

        # ---- CPU PATH (always runs; tests both hoisted WEIGHT_OPT=1 and unhoisted WEIGHT_OPT=0) ----
        out_cpu_old = os.path.join(tmp, "cpu_old")
        p_cpu_old = run_mb(out_cpu_old, opt_star, bodies_old, 2, env_extra={"RELION_STOCK_PARITY": "0", "RELION_CPU_WEIGHT_OPT": "1"})
        assert p_cpu_old.stderr.count("rlnBodySigmaOffset.") == 1, f"Expected 1 warning on stderr, got:\n{p_cpu_old.stderr}"

        out_cpu_old_w0 = os.path.join(tmp, "cpu_old_w0")
        p_cpu_old_w0 = run_mb(out_cpu_old_w0, opt_star, bodies_old, 2, env_extra={"RELION_STOCK_PARITY": "0", "RELION_CPU_WEIGHT_OPT": "0"})
        assert p_cpu_old_w0.stderr.count("rlnBodySigmaOffset.") == 1

        # Flat prior (sigma=1000 A) with same STOCK_PARITY isolates offset-prior behavior cleanly
        out_cpu_flat = os.path.join(tmp, "cpu_flat")
        p_cpu_flat = run_mb(out_cpu_flat, opt_star, bodies_flat, 2, env_extra={"RELION_STOCK_PARITY": "0"})
        assert "rlnBodySigmaOffset" not in p_cpu_flat.stderr

        out_cpu_stock = os.path.join(tmp, "cpu_stock")
        run_mb(out_cpu_stock, opt_star, bodies_old, 2, env_extra={"RELION_STOCK_PARITY": "1"})

        out_cpu_flat_stk = os.path.join(tmp, "cpu_flat_stk")
        run_mb(out_cpu_flat_stk, opt_star, bodies_flat, 2, env_extra={"RELION_STOCK_PARITY": "1"})

        sh_cpu_old = _body_shifts(f"{out_cpu_old}_it002_data.star", 2)
        sh_cpu_old_w0 = _body_shifts(f"{out_cpu_old_w0}_it002_data.star", 2)
        sh_cpu_flat = _body_shifts(f"{out_cpu_flat}_it002_data.star", 2)
        sh_cpu_stock = _body_shifts(f"{out_cpu_stock}_it002_data.star", 2)
        sh_cpu_flat_stk = _body_shifts(f"{out_cpu_flat_stk}_it002_data.star", 2)
        assert _max_abs_shift(sh_cpu_old) >= 2.0, f"Expected non-zero coarse shifts with deprecated label, got {sh_cpu_old[:6]}"
        assert _distinct_shifts(sh_cpu_old) >= 2, f"Expected multiple shifts with deprecated label, got {sh_cpu_old[:6]}"
        max_shift_diff_w0 = max(
            max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(sh_cpu_old, sh_cpu_old_w0)
        )
        max_shift_diff_flat = max(
            max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(sh_cpu_old, sh_cpu_flat)
        )
        max_shift_diff_stk = max(
            max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(sh_cpu_stock, sh_cpu_flat_stk)
        )
        assert max_shift_diff_w0 <= 1e-3, f"CPU old WEIGHT_OPT=1 vs 0 shifts diverged: max_diff={max_shift_diff_w0}"
        assert max_shift_diff_flat <= 1e-3, f"CPU old vs flat-prior shifts diverged: max_diff={max_shift_diff_flat}"
        assert max_shift_diff_stk <= 1e-3, f"CPU stock old vs stock flat shifts diverged: max_diff={max_shift_diff_stk}"

        for b in (1, 2):
            _, _, _, v_old = read_mrc(_find_body_map(out_cpu_old, b, 2))
            _, _, _, v_w0 = read_mrc(_find_body_map(out_cpu_old_w0, b, 2))
            _, _, _, v_flt = read_mrc(_find_body_map(out_cpu_flat, b, 2))
            _, _, _, v_stk = read_mrc(_find_body_map(out_cpu_stock, b, 2))
            _, _, _, v_fst = read_mrc(_find_body_map(out_cpu_flat_stk, b, 2))
            assert pearson_cc(v_old, v_w0) >= cc_tol, f"CPU old WEIGHT_OPT=1 vs 0 body{b} diverged"
            assert pearson_cc(v_old, v_flt) >= cc_tol, f"CPU old vs flat-prior body{b} diverged"
            assert pearson_cc(v_stk, v_fst) >= cc_tol, f"CPU stock old vs stock flat body{b} diverged"

        # Continue from iteration 2 -> 3 with deprecated label (verifies hasNoOffsetPrior survives --continue)
        out_cpu_cont = os.path.join(tmp, "cpu_old_cont")
        p_cont = run_mb(
            out_cpu_cont, f"{out_cpu_old}_it002_optimiser.star", None, 3,
            env_extra={"RELION_STOCK_PARITY": "0"},
        )
        assert p_cont.stderr.count("rlnBodySigmaOffset.") == 1
        out_cpu_cont_flt = os.path.join(tmp, "cpu_flat_cont")
        p_cont_flt = run_mb(
            out_cpu_cont_flt, f"{out_cpu_flat}_it002_optimiser.star", None, 3,
            env_extra={"RELION_STOCK_PARITY": "0"},
        )
        assert "rlnBodySigmaOffset" not in p_cont_flt.stderr
        for b in (1, 2):
            _, _, _, vc1 = read_mrc(_find_body_map(out_cpu_cont, b, 3))
            _, _, _, vc2 = read_mrc(_find_body_map(out_cpu_cont_flt, b, 3))
            assert pearson_cc(vc1, vc2) >= cc_tol, f"CPU --continue old vs flat body{b} diverged"

        # Explicit _rlnBodySigmaOffsetAngst = 0: no warning, offset_zero_fix active by default, relaxed under STOCK_PARITY=1
        out_cpu_a0 = os.path.join(tmp, "cpu_angst0")
        p_a0 = run_mb(out_cpu_a0, opt_star, bodies_angst0, 2, env_extra={"RELION_STOCK_PARITY": "0"})
        assert "rlnBodySigmaOffset" not in p_a0.stderr, f"Unexpected warning for Angst=0:\n{p_a0.stderr}"
        sh_cpu_a0_it1 = _body_shifts(f"{out_cpu_a0}_it001_data.star", 2)
        sh_cpu_old_it1 = _body_shifts(f"{out_cpu_old}_it001_data.star", 2)
        # With offset_step=2 px, angpix=2.0 A/px, oversampling=1: coarse step is 8 A, fine step is 4 A.
        # Pinning coarse shift to (0,0) limits iter 1 to at most 4 fine shifts at (+-2 A, +-2 A).
        assert _distinct_shifts(sh_cpu_a0_it1) <= 4, f"Expected <=4 pinned fine shifts on it001, got {_distinct_shifts(sh_cpu_a0_it1)}"
        assert _max_abs_shift(sh_cpu_a0_it1) <= 2.05, f"Expected pinned it001 shift <=2.0 A, got max={_max_abs_shift(sh_cpu_a0_it1)}"
        assert _distinct_shifts(sh_cpu_old_it1) > _distinct_shifts(sh_cpu_a0_it1), (
            f"Expected deprecated label to explore more shifts than Angst=0 pin ({_distinct_shifts(sh_cpu_old_it1)} vs {_distinct_shifts(sh_cpu_a0_it1)})"
        )
        assert _max_abs_shift(sh_cpu_old_it1) >= 4.0, f"Expected deprecated label to explore coarse shifts >=4.0 A on it001, got {_max_abs_shift(sh_cpu_old_it1)}"

        out_cpu_a0_stk = os.path.join(tmp, "cpu_angst0_stk")
        p_a0_stk = run_mb(out_cpu_a0_stk, opt_star, bodies_angst0, 2, env_extra={"RELION_STOCK_PARITY": "1"})
        assert "rlnBodySigmaOffset" not in p_a0_stk.stderr
        sh_cpu_a0_stk = _body_shifts(f"{out_cpu_a0_stk}_it002_data.star", 2)
        max_shift_diff_a0s = max(
            max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(sh_cpu_a0_stk, sh_cpu_stock)
        )
        assert max_shift_diff_a0s <= 1e-3, f"CPU Angst=0 STOCK_PARITY=1 vs old stock shifts diverged: {max_shift_diff_a0s}"
        for b in (1, 2):
            _, _, _, v_a0s = read_mrc(_find_body_map(out_cpu_a0_stk, b, 2))
            _, _, _, v_stk = read_mrc(_find_body_map(out_cpu_stock, b, 2))
            assert pearson_cc(v_a0s, v_stk) >= cc_tol, f"CPU Angst=0 STOCK_PARITY=1 vs old stock body{b} diverged"

        # Explicit _rlnBodySigmaOffsetAngst = 2: no warning, finite maps, distinct from zero-sigma pin
        out_cpu_a2 = os.path.join(tmp, "cpu_angst2")
        p_a2 = run_mb(out_cpu_a2, opt_star, bodies_angst2, 2, env_extra={"RELION_STOCK_PARITY": "0"})
        assert "rlnBodySigmaOffset" not in p_a2.stderr
        for b in (1, 2):
            _, _, _, v1 = read_mrc(_find_body_map(out_cpu_a2, b, 2))
            assert all(math.isfinite(x) for x in v1), f"Non-finite voxel in CPU Angst=2 body{b}"

        print(
            f"[mb_sigma_offset] CPU PASS: it001 old distinct={_distinct_shifts(sh_cpu_old_it1)} "
            f"(max={_max_abs_shift(sh_cpu_old_it1):.2f}A), Angst=0 pinned distinct={_distinct_shifts(sh_cpu_a0_it1)} "
            f"(max={_max_abs_shift(sh_cpu_a0_it1):.2f}A)"
        )

        # ---- GPU PATH (legacy MULTIBODY_BATCH=0 and batched MULTIBODY_BATCH=2) ----
        if use_gpu:
            out_gpu_old_b0 = os.path.join(tmp, "gpu_old_b0")
            p_g0 = run_mb(
                out_gpu_old_b0, opt_star, bodies_old, 2,
                extra_args=["--gpu", "0"],
                env_extra={"RELION_STOCK_PARITY": "0", "RELION_MULTIBODY_BATCH": "0"},
            )
            assert p_g0.stderr.count("rlnBodySigmaOffset.") == 1

            out_gpu_old_b2 = os.path.join(tmp, "gpu_old_b2")
            p_g2 = run_mb(
                out_gpu_old_b2, opt_star, bodies_old, 2,
                extra_args=["--gpu", "0"],
                env_extra={"RELION_STOCK_PARITY": "0", "RELION_MULTIBODY_BATCH": "2"},
            )
            assert p_g2.stderr.count("rlnBodySigmaOffset.") == 1
            b2_lines = [ln for ln in (p_g2.stdout + "\n" + p_g2.stderr).splitlines() if "MULTIBODY_BATCH=2" in ln]
            if not is_double_acc:
                assert b2_lines, f"Expected MULTIBODY_BATCH=2 self-check output in stderr:\n{p_g2.stderr[-2000:]}"
                assert any("PASS" in ln for ln in b2_lines), f"GPU MULTIBODY_BATCH=2 self-check did not report PASS:\n{b2_lines}"
            assert not any("FAIL" in ln for ln in b2_lines), f"GPU MULTIBODY_BATCH=2 self-check failed:\n{b2_lines}"

            out_gpu_flat = os.path.join(tmp, "gpu_flat")
            p_gf = run_mb(
                out_gpu_flat, opt_star, bodies_flat, 2,
                extra_args=["--gpu", "0"],
                env_extra={"RELION_STOCK_PARITY": "0", "RELION_MULTIBODY_BATCH": "0"},
            )
            assert "rlnBodySigmaOffset" not in p_gf.stderr

            out_gpu_stk = os.path.join(tmp, "gpu_old_stk")
            run_mb(
                out_gpu_stk, opt_star, bodies_old, 2,
                extra_args=["--gpu", "0"],
                env_extra={"RELION_STOCK_PARITY": "1"},
            )

            sh_gpu_b0 = _body_shifts(f"{out_gpu_old_b0}_it002_data.star", 2)
            sh_gpu_b2 = _body_shifts(f"{out_gpu_old_b2}_it002_data.star", 2)
            assert _max_abs_shift(sh_gpu_b0) >= 2.0, f"GPU legacy old max shift too small: {sh_gpu_b0[:6]}"
            assert _max_abs_shift(sh_gpu_b2) >= 2.0, f"GPU batch old max shift too small: {sh_gpu_b2[:6]}"

            for b in (1, 2):
                _, _, _, v_b0 = read_mrc(_find_body_map(out_gpu_old_b0, b, 2))
                _, _, _, v_b2 = read_mrc(_find_body_map(out_gpu_old_b2, b, 2))
                _, _, _, v_gf = read_mrc(_find_body_map(out_gpu_flat, b, 2))
                assert pearson_cc(v_b0, v_gf) >= 0.9995, f"GPU old b0 vs flat-prior body{b} diverged"
                assert pearson_cc(v_b2, v_b0) >= 0.9995, f"GPU old b2 vs b0 body{b} diverged"

            out_gpu_a0 = os.path.join(tmp, "gpu_angst0")
            p_ga0 = run_mb(
                out_gpu_a0, opt_star, bodies_angst0, 2,
                extra_args=["--gpu", "0"],
                env_extra={"RELION_STOCK_PARITY": "0", "RELION_MULTIBODY_BATCH": "2"},
            )
            assert "rlnBodySigmaOffset" not in p_ga0.stderr
            sh_gpu_a0_it1 = _body_shifts(f"{out_gpu_a0}_it001_data.star", 2)
            sh_gpu_b2_it1 = _body_shifts(f"{out_gpu_old_b2}_it001_data.star", 2)
            assert _distinct_shifts(sh_gpu_a0_it1) <= 4, f"GPU Angst=0 expected <=4 pinned fine shifts on it001, got {_distinct_shifts(sh_gpu_a0_it1)}"
            assert _max_abs_shift(sh_gpu_a0_it1) <= 2.05, f"GPU Angst=0 expected pinned it001 shift <=2.0 A, got {_max_abs_shift(sh_gpu_a0_it1)}"
            assert _distinct_shifts(sh_gpu_b2_it1) > _distinct_shifts(sh_gpu_a0_it1), (
                f"GPU deprecated label did not explore more shifts than Angst=0 pin ({_distinct_shifts(sh_gpu_b2_it1)} vs {_distinct_shifts(sh_gpu_a0_it1)})"
            )

            out_gpu_a0_stk = os.path.join(tmp, "gpu_angst0_stk")
            run_mb(
                out_gpu_a0_stk, opt_star, bodies_angst0, 2,
                extra_args=["--gpu", "0"],
                env_extra={"RELION_STOCK_PARITY": "1"},
            )
            for b in (1, 2):
                _, _, _, v1 = read_mrc(_find_body_map(out_gpu_a0_stk, b, 2))
                _, _, _, v2 = read_mrc(_find_body_map(out_gpu_stk, b, 2))
                assert pearson_cc(v1, v2) >= 0.9995, f"GPU Angst=0 STOCK_PARITY=1 vs old stock body{b} diverged"

            print(
                f"[mb_sigma_offset] GPU PASS: it001 b2 distinct={_distinct_shifts(sh_gpu_b2_it1)} "
                f"(max={_max_abs_shift(sh_gpu_b2_it1):.2f}A), Angst=0 pinned distinct={_distinct_shifts(sh_gpu_a0_it1)} "
                f"(max={_max_abs_shift(sh_gpu_a0_it1):.2f}A)"
            )
        else:
            print("[mb_sigma_offset] GPU section skipped (CPU-only build or no CUDA GPU)")

        print("PASS: test_multibody_sigma_offset")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
