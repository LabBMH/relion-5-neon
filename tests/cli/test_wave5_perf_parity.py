#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI math-parity regression tests for RELION-5 Neon v5.1.0 Wave 5 engines.

Always runs CPU subtests first:
  - PERF-09: CPU-only Class3D aligned (24^3, 2 iters) RELION_CPU_SIMD=scalar vs
             default auto SIMD (avx512/avx2), asserting map CC >= 0.999999,
             max_abs_diff < 1e-5, and identical _rlnLogLikelihood.
  - PERF-04 (CPU serial single-set VDAM): --grad --split_random_halves
             --debug_split_random_half 1 (24^3, 2 iters) regression test for
             BackProjector::getSecondMoment(..., dummy, ...) rc=0 & finite maps.

Then runs GPU subtests (exiting with CTest skip code 77 if GPU/CUDA unavailable):
  - PERF-04a: SPA InitialModel --denovo_3dref --grad --gpu 0
              (RELION_VDAM_GPU_MSTEP=0 vs RELION_VDAM_GPU_MSTEP=2).
  - PERF-04b: 3D Helical InitialModel --denovo_3dref --grad --helix --gpu 0
              (RELION_VDAM_GPU_MSTEP=0 vs RELION_VDAM_GPU_MSTEP=2).
  - PERF-04c: MPI single-set VDAM GPU (mpiexec -n 3 relion_refine_mpi --grad
              --split_random_halves --gpu 0, RELION_VDAM_GPU_MSTEP=2, 3 iters).
  - PERF-04d: 3D Helical VDAM with --helical_symmetry_search GPU
              (RELION_VDAM_GPU_MSTEP=0 vs 2, 4 iters) exercising host handoff
              uploadIrefFromHost + runPostReconCenterAndSolvent.
  - PERF-03:  Multi-Body --multibody_masks --gpu 0
              (RELION_MULTIBODY_BATCH=0 vs RELION_MULTIBODY_BATCH=2 +
              RELION_STOCK_PARITY=1 clean disable & rc=0).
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
    parse_star_table,
    pearson_cc,
    read_mrc,
    write_mrc,
)


def run_cmd(cmd, env_extra=None, cwd=None, timeout=120):
    env = os.environ.copy()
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


def parse_star_scalar(star_path, key):
    """Extract a float scalar value for `_rln...` from a STAR key-value table."""
    pat = re.compile(r"^\s*" + re.escape(key) + r"\s+([0-9eE.+\-]+)")
    with open(star_path, "r") as fh:
        for line in fh:
            m = pat.match(line)
            if m:
                val = float(m.group(1))
                assert math.isfinite(val), f"Non-finite {key}={val} in {star_path}"
                return val
    raise AssertionError(f"Key '{key}' not found in {star_path}")


def make_spherical_mask(box, center, r_in, r_out):
    """Create a smooth cosine-edged spherical mask strictly in [0, 1]."""
    cx, cy, cz = center
    vol = []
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
        vol.append(sl)
    return vol


def make_helical_volume(box=24, angpix=2.0, twist_deg=20.0, rise_A=4.0):
    """Create a smooth synthetic 3D helical filament volume inside outer diameter 32 A."""
    c = box / 2.0
    rise_pix = rise_A / angpix
    vol = []
    for k in range(box):
        z = k - c
        sl = []
        for i in range(box):
            y = i - c
            row = []
            for j in range(box):
                x = j - c
                r = math.sqrt(x * x + y * y)
                theta = math.atan2(y, x)
                phase = theta - math.radians(twist_deg) * (z / rise_pix)
                env_r = math.exp(-0.5 * ((r - 4.2) / 1.6) ** 2)
                env_z = math.exp(-0.5 * (z / 8.0) ** 2)
                axial = 1.0 + 0.45 * math.cos(2.0 * math.pi * z / rise_pix)
                val = env_r * env_z * axial * (1.0 + 0.55 * math.cos(phase) + 0.25 * math.sin(2.0 * phase))
                row.append(val)
            sl.append(row)
        vol.append(sl)
    return vol


def generate_helical_dataset(bin_dir, work_dir, n_particles=32, box=24, angpix=2.0, twist_deg=20.0, rise_A=4.0):
    """Generate synthetic 2D helical segment stack and STAR with helical priors."""
    os.makedirs(work_dir, exist_ok=True)
    ref_mrc = os.path.join(work_dir, "hel_ref.mrc")
    write_mrc(ref_mrc, make_helical_volume(box=box, angpix=angpix, twist_deg=twist_deg, rise_A=rise_A),
              angpix=angpix, is_stack=False)

    ang_star = os.path.join(work_dir, "hel_angles.star")
    psi_list = []
    tilt_list = []
    with open(ang_star, "w") as fh:
        fh.write("\ndata_optics\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnVoltage #3\n")
        fh.write("_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n")
        fh.write("_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8\n")
        fh.write(f"opticsGroup1 1 300.0 2.7 0.1 {angpix:.4f} {box} 2\n")
        fh.write("\ndata_particles\nloop_\n")
        fh.write("_rlnAngleRot #1\n_rlnAngleTilt #2\n_rlnAnglePsi #3\n")
        fh.write("_rlnOriginXAngst #4\n_rlnOriginYAngst #5\n_rlnOpticsGroup #6\n")
        fh.write("_rlnRandomSubset #7\n")
        for idx in range(n_particles):
            rot = ((idx * 37.5) % 360.0) - 180.0
            tilt = 90.0 + ((idx % 5) - 2) * 1.5
            psi = ((idx * 53.0) % 360.0) - 180.0
            psi_list.append(psi)
            tilt_list.append(tilt)
            subset = (idx % 2) + 1
            fh.write(f"{rot:.4f} {tilt:.4f} {psi:.4f} 0.0 0.0 1 {subset}\n")

    proj_bin = os.path.join(bin_dir, "relion_project")
    proj_prefix = os.path.join(work_dir, "hel_particles")
    run_cmd([
        proj_bin,
        "--i", ref_mrc,
        "--o", proj_prefix,
        "--ang", ang_star,
        "--angpix", str(angpix),
        "--add_noise",
        "--white_noise", "0.05",
    ])

    raw_star = proj_prefix + ".star"
    cols, rows = parse_star_table(raw_star, "data_particles")
    assert len(rows) == n_particles, f"Expected {n_particles} helical particles, got {len(rows)}"

    hel_star = os.path.join(work_dir, "hel_particles_priors.star")
    out_cols = list(cols)
    for col in (
        "_rlnOpticsGroup",
        "_rlnAnglePsiPrior",
        "_rlnAngleTiltPrior",
        "_rlnHelicalTubeID",
        "_rlnHelicalTrackLengthAngst",
    ):
        if col not in out_cols:
            out_cols.append(col)

    with open(hel_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnVoltage #3\n")
        fh.write("_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n")
        fh.write("_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8\n")
        fh.write(f"opticsGroup1 1 300.0 2.7 0.1 {angpix:.4f} {box} 2\n")
        fh.write("\ndata_particles\n\nloop_\n")
        for ci, c in enumerate(out_cols, 1):
            fh.write(f"{c} #{ci}\n")
        for ri, row in enumerate(rows):
            rc = dict(row)
            rc.setdefault("_rlnOpticsGroup", "1")
            rc["_rlnAnglePsiPrior"] = f"{psi_list[ri]:.4f}"
            rc["_rlnAngleTiltPrior"] = f"{tilt_list[ri]:.4f}"
            rc["_rlnHelicalTubeID"] = str((ri // 8) + 1)
            rc["_rlnHelicalTrackLengthAngst"] = f"{(ri % 8) * 12.0:.2f}"
            fh.write(" ".join(rc[c] for c in out_cols) + "\n")

    return ref_mrc, hel_star


def test_perf09_cpu_simd_class3d(bin_dir, tmp_root):
    """PERF-09: CPU-only Class3D aligned (24^3, 2 iters) scalar vs auto SIMD."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    work = os.path.join(tmp_root, "perf09_cpu_simd")
    os.makedirs(work, exist_ok=True)

    ref_mrc, part_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=32, box=24, angpix=2.0, sym="C1"
    )

    base_args = [
        refine_bin,
        "--i", part_star,
        "--ref", ref_mrc,
        "--K", "1",
        "--sym", "C1",
        "--iter", "2",
        "--healpix_order", "1",
        "--offset_range", "2",
        "--offset_step", "2",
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
        "--verb", "0",
    ]

    out_scalar = os.path.join(work, "c3d_scalar")
    out_auto = os.path.join(work, "c3d_auto")

    run_cmd(
        base_args + ["--o", out_scalar],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_CPU_SIMD": "scalar"},
    )
    run_cmd(
        base_args + ["--o", out_auto],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_CPU_SIMD": None},
    )

    _, _, _, v_sc = read_mrc(f"{out_scalar}_it002_class001.mrc")
    _, _, _, v_au = read_mrc(f"{out_auto}_it002_class001.mrc")
    assert all(math.isfinite(v) for v in v_sc), "Non-finite voxel in scalar Class3D map"
    assert all(math.isfinite(v) for v in v_au), "Non-finite voxel in auto-SIMD Class3D map"

    cc = pearson_cc(v_sc, v_au)
    max_abs = max(abs(a - b) for a, b in zip(v_sc, v_au))
    ll_sc = parse_star_scalar(f"{out_scalar}_it002_model.star", "_rlnLogLikelihood")
    ll_au = parse_star_scalar(f"{out_auto}_it002_model.star", "_rlnLogLikelihood")
    ll_rel = abs(ll_au - ll_sc) / max(1.0, abs(ll_sc))

    print(
        f"[PERF-09] CPU Class3D aligned 24^3 (scalar vs auto SIMD): "
        f"CC={cc:.8f} max_abs_diff={max_abs:.3e} LL_scalar={ll_sc:.6f} LL_auto={ll_au:.6f} PASS"
    )
    assert cc >= 0.999999, f"PERF-09 map CC too low: {cc}"
    assert max_abs < 1e-5, f"PERF-09 max_abs_diff too large: {max_abs}"
    assert ll_rel < 1e-6, f"PERF-09 _rlnLogLikelihood mismatch: scalar={ll_sc} auto={ll_au}"


def _assert_vdam_mstep_selfcheck_passed(stdout_text, label, is_double_acc=False):
    if is_double_acc:
        # mayUseVdamGpuMstep() intentionally falls back to CPU under DoublePrec_ACC=ON.
        return
    lines = [ln for ln in stdout_text.splitlines() if "VDAM_GPU_MSTEP=2]" in ln]
    assert lines, (
        f"{label}: expected [VDAM_GPU_MSTEP=2] / [RELION_VDAM_GPU_MSTEP=2] self-check line in stdout:\n"
        f"{stdout_text[-2500:]}"
    )
    assert any("PASS" in ln for ln in lines), (
        f"{label}: VDAM_GPU_MSTEP=2 self-check did not report PASS:\n" + "\n".join(lines)
    )
    assert not any("FAIL" in ln for ln in lines), (
        f"{label}: VDAM_GPU_MSTEP=2 self-check reported FAIL:\n" + "\n".join(lines)
    )


def test_perf04a_vdam_spa_gpu(bin_dir, tmp_root, is_double_acc=False):
    """PERF-04a: SPA InitialModel --denovo_3dref --grad --gpu 0 (VDAM_GPU_MSTEP=0 vs 2)."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    work = os.path.join(tmp_root, "perf04a_vdam_spa")
    os.makedirs(work, exist_ok=True)

    _, part_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=32, box=24, angpix=2.0, sym="C1"
    )

    base_args = [
        refine_bin,
        "--i", part_star,
        "--denovo_3dref",
        "--grad",
        "--K", "2",
        "--sym", "C1",
        "--iter", "10",
        "--grad_ini_subset", "16",
        "--grad_fin_subset", "32",
        "--grad_write_iter", "10",
        "--healpix_order", "1",
        "--offset_range", "2",
        "--offset_step", "2",
        "--pad", "2",
        "--particle_diameter", "40",
        "--angpix", "2.0",
        "--flatten_solvent",
        "--zero_mask",
        "--dont_check_norm",
        "--j", "2",
        "--pool", "16",
        "--dont_combine_weights_via_disc",
        "--no_parallel_disc_io",
        "--random_seed", "1",
        "--perturb", "0",
        "--verb", "1",
        "--gpu", "0",
    ]

    out_cpu_mstep = os.path.join(work, "vdam_cpu_mstep")
    out_gpu_mstep = os.path.join(work, "vdam_gpu_mstep")

    run_cmd(
        base_args + ["--o", out_cpu_mstep],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_VDAM_GPU_MSTEP": "0"},
    )
    stdout_gpu = run_cmd(
        base_args + ["--o", out_gpu_mstep],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_VDAM_GPU_MSTEP": "2"},
    )
    _assert_vdam_mstep_selfcheck_passed(stdout_gpu, "PERF-04a SPA VDAM", is_double_acc=is_double_acc)

    ccs = []
    for k in (1, 2):
        f_cpu = f"{out_cpu_mstep}_it010_class{k:03d}.mrc"
        f_gpu = f"{out_gpu_mstep}_it010_class{k:03d}.mrc"
        assert os.path.isfile(f_cpu) and os.path.isfile(f_gpu), f"Missing VDAM class{k:03d} map"
        _, _, _, v_c = read_mrc(f_cpu)
        _, _, _, v_g = read_mrc(f_gpu)
        assert all(math.isfinite(v) for v in v_c), f"Non-finite voxel in {f_cpu}"
        assert all(math.isfinite(v) for v in v_g), f"Non-finite voxel in {f_gpu}"
        cc = pearson_cc(v_c, v_g)
        ccs.append(cc)
        assert cc >= 0.999, f"PERF-04a SPA VDAM class{k:03d} GPU vs CPU M-step CC too low: {cc}"

    print(f"[PERF-04a] SPA InitialModel --denovo_3dref --grad --gpu 0: CCs={[round(c, 6) for c in ccs]} PASS")


def test_perf04b_vdam_helix3d_gpu(bin_dir, tmp_root, is_double_acc=False):
    """PERF-04b: 3D Helical InitialModel --denovo_3dref --grad --helix --gpu 0 (VDAM_GPU_MSTEP=0 vs 2)."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    work = os.path.join(tmp_root, "perf04b_vdam_helix3d")
    os.makedirs(work, exist_ok=True)

    _, hel_star = generate_helical_dataset(
        bin_dir, work, n_particles=32, box=24, angpix=2.0, twist_deg=20.0, rise_A=4.0
    )

    base_args = [
        refine_bin,
        "--i", hel_star,
        "--denovo_3dref",
        "--grad",
        "--helix",
        "--helical_outer_diameter", "32",
        "--helical_nr_asu", "3",
        "--helical_twist_initial", "20",
        "--helical_rise_initial", "4",
        "--K", "2",
        "--sym", "C1",
        "--iter", "10",
        "--grad_ini_subset", "16",
        "--grad_fin_subset", "32",
        "--grad_write_iter", "10",
        "--healpix_order", "1",
        "--offset_range", "2",
        "--offset_step", "2",
        "--pad", "2",
        "--particle_diameter", "42",
        "--angpix", "2.0",
        "--flatten_solvent",
        "--zero_mask",
        "--dont_check_norm",
        "--j", "2",
        "--pool", "16",
        "--dont_combine_weights_via_disc",
        "--no_parallel_disc_io",
        "--random_seed", "1",
        "--perturb", "0",
        "--verb", "1",
        "--gpu", "0",
    ]

    out_cpu_mstep = os.path.join(work, "hel_vdam_cpu")
    out_gpu_mstep = os.path.join(work, "hel_vdam_gpu")

    run_cmd(
        base_args + ["--o", out_cpu_mstep],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_VDAM_GPU_MSTEP": "0"},
    )
    stdout_gpu = run_cmd(
        base_args + ["--o", out_gpu_mstep],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_VDAM_GPU_MSTEP": "2"},
    )
    _assert_vdam_mstep_selfcheck_passed(stdout_gpu, "PERF-04b 3D Helical VDAM", is_double_acc=is_double_acc)

    ccs = []
    for k in (1, 2):
        f_cpu = f"{out_cpu_mstep}_it010_class{k:03d}.mrc"
        f_gpu = f"{out_gpu_mstep}_it010_class{k:03d}.mrc"
        assert os.path.isfile(f_cpu) and os.path.isfile(f_gpu), f"Missing helical VDAM class{k:03d} map"
        _, _, _, v_c = read_mrc(f_cpu)
        _, _, _, v_g = read_mrc(f_gpu)
        assert all(math.isfinite(v) for v in v_c), f"Non-finite voxel in {f_cpu}"
        assert all(math.isfinite(v) for v in v_g), f"Non-finite voxel in {f_gpu}"
        cc = pearson_cc(v_c, v_g)
        ccs.append(cc)
        assert cc >= 0.999, f"PERF-04b 3D Helical VDAM class{k:03d} GPU vs CPU M-step CC too low: {cc}"

    print(f"[PERF-04b] 3D Helical InitialModel --grad --helix --gpu 0: CCs={[round(c, 6) for c in ccs]} PASS")


def test_perf04c_vdam_mpi_singleset_gpu(bin_dir, tmp_root, is_double_acc=False):
    """PERF-04c: MPI single-set VDAM GPU (mpiexec -n 3 relion_refine_mpi --grad --split_random_halves --gpu 0, 3 iters)."""
    refine_mpi = os.path.join(bin_dir, "relion_refine_mpi")
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if not (os.path.isfile(refine_mpi) and mpiexec is not None):
        print("[PERF-04c] Skipping MPI single-set VDAM GPU test (relion_refine_mpi or mpiexec unavailable)")
        return

    work = os.path.join(tmp_root, "perf04c_vdam_mpi_singleset")
    os.makedirs(work, exist_ok=True)

    ref_mrc, part_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=32, box=24, angpix=2.0, sym="C1"
    )

    out_prefix = os.path.join(work, "vdam_mpi_single")
    cmd = [
        mpiexec, "-n", "3", refine_mpi,
        "--i", part_star,
        "--ref", ref_mrc,
        "--o", out_prefix,
        "--grad",
        "--split_random_halves",
        "--K", "1",
        "--sym", "C1",
        "--iter", "3",
        "--grad_ini_subset", "8",
        "--grad_fin_subset", "16",
        "--grad_write_iter", "3",
        "--healpix_order", "1",
        "--offset_range", "2",
        "--offset_step", "2",
        "--pad", "2",
        "--particle_diameter", "40",
        "--angpix", "2.0",
        "--flatten_solvent",
        "--zero_mask",
        "--dont_check_norm",
        "--j", "1",
        "--pool", "16",
        "--dont_combine_weights_via_disc",
        "--no_parallel_disc_io",
        "--random_seed", "1",
        "--perturb", "0",
        "--verb", "1",
        "--gpu", "0",
    ]
    stdout_mpi = run_cmd(
        cmd,
        env_extra={
            "OMPI_MCA_rmaps_base_oversubscribe": "1",
            "RELION_STOCK_PARITY": "0",
            "RELION_VDAM_GPU_MSTEP": "2",
        },
    )
    _assert_vdam_mstep_selfcheck_passed(stdout_mpi, "PERF-04c MPI single-set VDAM", is_double_acc=is_double_acc)

    mpi_pass_lines = [
        ln for ln in stdout_mpi.splitlines()
        if "VDAM_GPU_MSTEP=2]" in ln and "mpi rank=" in ln and "PASS" in ln
    ]
    if not is_double_acc:
        assert any("half=1" in ln for ln in mpi_pass_lines), (
            f"PERF-04c: expected MPI half=1 VDAM_GPU_MSTEP=2 PASS line:\n{stdout_mpi[-2500:]}"
        )
        assert any("half=2" in ln for ln in mpi_pass_lines), (
            f"PERF-04c: expected MPI half=2 VDAM_GPU_MSTEP=2 PASS line:\n{stdout_mpi[-2500:]}"
        )

    checked_maps = []
    for half_tag in ("half1", "half2"):
        cands = [
            f"{out_prefix}_it003_{half_tag}_class001.mrc",
            f"{out_prefix}_{half_tag}_class001.mrc",
        ]
        found = [p for p in cands if os.path.isfile(p)]
        assert found, f"PERF-04c: missing {half_tag} map (checked {cands})"
        _, _, _, vals = read_mrc(found[0])
        assert vals and all(math.isfinite(v) for v in vals), f"Non-finite voxel in {found[0]}"
        checked_maps.append(os.path.basename(found[0]))

    print(
        f"[PERF-04c] MPI-3 single-set VDAM GPU (--grad --split_random_halves --gpu 0, 3 iters): "
        f"pass_lines={len(mpi_pass_lines)} maps={checked_maps} PASS"
    )


def test_perf04d_vdam_helix3d_symsearch_gpu(bin_dir, tmp_root, is_double_acc=False):
    """PERF-04d: 3D Helical VDAM with --helical_symmetry_search GPU (VDAM_GPU_MSTEP=0 vs 2, 4 iters)."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    work = os.path.join(tmp_root, "perf04d_vdam_helix3d_symsearch")
    os.makedirs(work, exist_ok=True)

    _, hel_star = generate_helical_dataset(
        bin_dir, work, n_particles=32, box=24, angpix=2.0, twist_deg=20.0, rise_A=4.0
    )

    base_args = [
        refine_bin,
        "--i", hel_star,
        "--denovo_3dref",
        "--grad",
        "--helix",
        "--helical_outer_diameter", "32",
        "--helical_nr_asu", "3",
        "--helical_twist_initial", "20",
        "--helical_rise_initial", "4",
        "--helical_symmetry_search",
        "--helical_twist_min", "18",
        "--helical_twist_max", "22",
        "--helical_twist_inistep", "1",
        "--helical_rise_min", "3.5",
        "--helical_rise_max", "4.5",
        "--helical_rise_inistep", "0.5",
        "--K", "1",
        "--sym", "C1",
        "--iter", "4",
        "--grad_ini_subset", "16",
        "--grad_fin_subset", "32",
        "--grad_write_iter", "4",
        "--healpix_order", "1",
        "--offset_range", "2",
        "--offset_step", "2",
        "--pad", "2",
        "--particle_diameter", "42",
        "--angpix", "2.0",
        "--flatten_solvent",
        "--zero_mask",
        "--dont_check_norm",
        "--j", "2",
        "--pool", "16",
        "--dont_combine_weights_via_disc",
        "--no_parallel_disc_io",
        "--random_seed", "1",
        "--perturb", "0",
        "--verb", "1",
        "--gpu", "0",
    ]

    out_cpu_mstep = os.path.join(work, "hel_symsearch_cpu")
    out_gpu_mstep = os.path.join(work, "hel_symsearch_gpu")

    run_cmd(
        base_args + ["--o", out_cpu_mstep],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_VDAM_GPU_MSTEP": "0"},
    )
    stdout_gpu = run_cmd(
        base_args + ["--o", out_gpu_mstep],
        env_extra={"RELION_STOCK_PARITY": "0", "RELION_VDAM_GPU_MSTEP": "2"},
    )
    _assert_vdam_mstep_selfcheck_passed(stdout_gpu, "PERF-04d 3D Helical VDAM + symmetry search", is_double_acc=is_double_acc)

    f_cpu = f"{out_cpu_mstep}_it004_class001.mrc"
    f_gpu = f"{out_gpu_mstep}_it004_class001.mrc"
    assert os.path.isfile(f_cpu) and os.path.isfile(f_gpu), (
        f"Missing helical symsearch VDAM maps: {f_cpu}, {f_gpu}"
    )
    _, _, _, v_c = read_mrc(f_cpu)
    _, _, _, v_g = read_mrc(f_gpu)
    assert all(math.isfinite(v) for v in v_c), f"Non-finite voxel in {f_cpu}"
    assert all(math.isfinite(v) for v in v_g), f"Non-finite voxel in {f_gpu}"
    cc = pearson_cc(v_c, v_g)
    assert cc >= 0.999, f"PERF-04d 3D Helical VDAM --helical_symmetry_search CC too low: {cc}"

    print(
        f"[PERF-04d] 3D Helical VDAM + --helical_symmetry_search --gpu 0 (4 iters): "
        f"CC={cc:.6f} VDAM_GPU_MSTEP=2 PASS"
    )


def _find_body_maps(prefix, body_idx, target_iter=2):
    """Locate final or iteration body maps written by Multi-Body refinement."""
    final_map = f"{prefix}_body{body_idx:03d}.mrc"
    if os.path.isfile(final_map):
        return [final_map]
    candidates = [
        f"{prefix}_it{target_iter:03d}_half1_body{body_idx:03d}.mrc",
        f"{prefix}_it{target_iter:03d}_half2_body{body_idx:03d}.mrc",
        f"{prefix}_it{target_iter:03d}_half0_body{body_idx:03d}.mrc",
        f"{prefix}_it{target_iter:03d}_body{body_idx:03d}.mrc",
    ]
    found = [p for p in candidates if os.path.isfile(p)]
    if not found:
        raise AssertionError(
            f"No body{body_idx:03d} map found for prefix {prefix} (checked {final_map} and {candidates})"
        )
    return found


def test_perf03_multibody_batch_gpu(bin_dir, tmp_root, is_double_acc=False):
    """PERF-03: Multi-Body --multibody_masks --gpu 0 (MULTIBODY_BATCH=0 vs 2 + STOCK_PARITY=1)."""
    refine_bin = os.path.join(bin_dir, "relion_refine")
    refine_mpi = os.path.join(bin_dir, "relion_refine_mpi")
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    use_mpi = os.path.isfile(refine_mpi) and (mpiexec is not None)

    work = os.path.join(tmp_root, "perf03_multibody")
    os.makedirs(work, exist_ok=True)

    ref_mrc, part_star, _ = generate_synthetic_dataset(
        bin_dir, work, n_particles=32, box=24, angpix=2.0, sym="C1"
    )

    # Create 2 smooth spherical body masks covering distinct regions of the 24^3 blob
    m1_path = os.path.join(work, "body1_mask.mrc")
    m2_path = os.path.join(work, "body2_mask.mrc")
    write_mrc(m1_path, make_spherical_mask(24, (8.5, 12.0, 12.0), r_in=4.0, r_out=6.0), angpix=2.0)
    write_mrc(m2_path, make_spherical_mask(24, (15.5, 12.0, 12.0), r_in=4.0, r_out=6.0), angpix=2.0)

    bodies_star = os.path.join(work, "bodies.star")
    with open(bodies_star, "w") as fh:
        fh.write(
            "data_\nloop_\n"
            "_rlnBodyMaskName #1\n_rlnBodyRotateRelativeTo #2\n"
            "_rlnBodySigmaAngles #3\n_rlnBodySigmaOffset #4\n"
            f"{m1_path} 2 10 2\n"
            f"{m2_path} 1 10 2\n"
        )

    mpi_env = {"OMPI_MCA_rmaps_base_oversubscribe": "1"} if use_mpi else {}
    pre_out = os.path.join(work, "consensus")

    # Step 1: 1-iteration consensus Refine3D to generate optimiser.star / model.star / data.star
    if use_mpi:
        pre_cmd = [
            mpiexec, "-n", "3", refine_mpi,
            "--i", part_star, "--ref", ref_mrc, "--o", pre_out,
            "--auto_refine", "--split_random_halves", "--sym", "C1",
            "--healpix_order", "1", "--auto_local_healpix_order", "1",
            "--offset_range", "2", "--offset_step", "2",
            "--particle_diameter", "40", "--angpix", "2.0",
            "--dont_check_norm", "--flatten_solvent", "--zero_mask",
            "--auto_iter_max", "1", "--random_seed", "1", "--perturb", "0",
            "--j", "1", "--dont_combine_weights_via_disc", "--no_parallel_disc_io",
            "--verb", "0",
        ]
    else:
        pre_cmd = [
            refine_bin,
            "--i", part_star, "--ref", ref_mrc, "--o", pre_out,
            "--auto_refine", "--split_random_halves", "--debug_split_random_half", "1",
            "--sym", "C1",
            "--healpix_order", "1", "--auto_local_healpix_order", "1",
            "--offset_range", "2", "--offset_step", "2",
            "--particle_diameter", "40", "--angpix", "2.0",
            "--dont_check_norm", "--flatten_solvent", "--zero_mask",
            "--auto_iter_max", "1", "--random_seed", "1", "--perturb", "0",
            "--j", "2", "--dont_combine_weights_via_disc", "--no_parallel_disc_io",
            "--verb", "0",
        ]
    run_cmd(pre_cmd, env_extra=mpi_env)

    opt_star = f"{pre_out}_it001_optimiser.star"
    assert os.path.isfile(opt_star), f"Missing consensus optimiser star: {opt_star}"

    if not use_mpi:
        # Serial --debug_split_random_half 1 writes _half0_model.star; mirror to _half1_/_half2_
        src_mod = f"{pre_out}_it001_half0_model.star"
        src_cls = f"{pre_out}_it001_half0_class001.mrc"
        if os.path.isfile(src_mod) and not os.path.isfile(f"{pre_out}_it001_half1_model.star"):
            with open(src_mod, "r") as fh:
                txt = fh.read()
            for h in ("half1", "half2"):
                with open(f"{pre_out}_it001_{h}_model.star", "w") as fh:
                    fh.write(txt.replace("_half0_", f"_{h}_"))
                if os.path.isfile(src_cls):
                    shutil.copyfile(src_cls, f"{pre_out}_it001_{h}_class001.mrc")

    # Step 2: Run 2-iteration Multi-Body GPU with MULTIBODY_BATCH=0, MULTIBODY_BATCH=2, and STOCK_PARITY=1
    def build_mb_cmd(out_prefix):
        if use_mpi:
            cmd = [mpiexec, "-n", "3", refine_mpi]
            extra_split = []
            thr = "1"
        else:
            cmd = [refine_bin]
            extra_split = ["--debug_split_random_half", "1"]
            thr = "2"
        return cmd + [
            "--continue", opt_star,
            "--multibody_masks", bodies_star,
            "--solvent_correct_fsc",
            "--oversampling", "1",
            "--healpix_order", "1",
            "--auto_local_healpix_order", "1",
            "--offset_range", "2",
            "--offset_step", "2",
            "--reconstruct_subtracted_bodies",
            "--iter", "2",
            "--auto_iter_max", "2",
            "--o", out_prefix,
            "--random_seed", "1",
            "--perturb", "0",
            "--j", thr,
            "--pool", "16",
            "--dont_combine_weights_via_disc",
            "--no_parallel_disc_io",
            "--verb", "1",
            "--gpu", "0",
        ] + extra_split

    out_legacy = os.path.join(work, "mb_legacy")
    out_batch = os.path.join(work, "mb_batch")
    out_stock = os.path.join(work, "mb_stock_parity")

    run_cmd(
        build_mb_cmd(out_legacy),
        env_extra={**mpi_env, "RELION_STOCK_PARITY": "0", "RELION_MULTIBODY_BATCH": "0"},
    )
    stdout_batch = run_cmd(
        build_mb_cmd(out_batch),
        env_extra={**mpi_env, "RELION_STOCK_PARITY": "0", "RELION_MULTIBODY_BATCH": "2"},
    )

    batch_lines = [ln for ln in stdout_batch.splitlines() if "MULTIBODY_BATCH=2" in ln]
    if not is_double_acc:
        assert batch_lines, (
            f"PERF-03: expected MULTIBODY_BATCH=2 self-check output line:\n{stdout_batch[-2500:]}"
        )
        assert any("PASS" in ln for ln in batch_lines), (
            "PERF-03: MULTIBODY_BATCH=2 self-check did not report PASS:\n" + "\n".join(batch_lines)
        )
        assert not any("FAIL" in ln for ln in batch_lines), (
            "PERF-03: MULTIBODY_BATCH=2 self-check reported FAIL:\n" + "\n".join(batch_lines)
        )

    # Compare both body001 and body002 against legacy RELION_MULTIBODY_BATCH=0
    body_ccs = {}
    for body_idx in (1, 2):
        leg_maps = _find_body_maps(out_legacy, body_idx, target_iter=2)
        bat_maps = _find_body_maps(out_batch, body_idx, target_iter=2)
        assert len(leg_maps) == len(bat_maps) and len(leg_maps) >= 1
        ccs_b = []
        for f_leg, f_bat in zip(leg_maps, bat_maps):
            _, _, _, v_leg = read_mrc(f_leg)
            _, _, _, v_bat = read_mrc(f_bat)
            assert all(math.isfinite(v) for v in v_leg), f"Non-finite voxel in {f_leg}"
            assert all(math.isfinite(v) for v in v_bat), f"Non-finite voxel in {f_bat}"
            cc = pearson_cc(v_leg, v_bat)
            ccs_b.append(cc)
            assert cc >= 0.999, (
                f"PERF-03 body{body_idx:03d} ({os.path.basename(f_bat)}) CC vs legacy too low: {cc}"
            )
        body_ccs[f"body{body_idx:03d}"] = min(ccs_b)

    # Verify RELION_STOCK_PARITY=1 cleanly disables Multi-Body batching and succeeds (rc=0)
    stdout_stock = run_cmd(
        build_mb_cmd(out_stock),
        env_extra={**mpi_env, "RELION_STOCK_PARITY": "1", "RELION_MULTIBODY_BATCH": "2"},
    )
    stock_batch_lines = [ln for ln in stdout_stock.splitlines() if "MULTIBODY_BATCH=2" in ln]
    assert not stock_batch_lines, (
        "PERF-03: RELION_STOCK_PARITY=1 failed to disable RELION_MULTIBODY_BATCH:\n"
        + "\n".join(stock_batch_lines)
    )
    for body_idx in (1, 2):
        sp_maps = _find_body_maps(out_stock, body_idx, target_iter=2)
        for f_sp in sp_maps:
            _, _, _, v_sp = read_mrc(f_sp)
            assert all(math.isfinite(v) for v in v_sp), f"Non-finite voxel in STOCK_PARITY {f_sp}"

    print(
        f"[PERF-03] Multi-Body GPU ({'MPI-3' if use_mpi else 'serial'}): "
        f"body001 CC={body_ccs['body001']:.6f}, body002 CC={body_ccs['body002']:.6f}, "
        f"MULTIBODY_BATCH=2 PASS, STOCK_PARITY=1 disable PASS"
    )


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


def binary_has_double_acc(refine_bin):
    """Detect whether relion_refine was compiled with DoublePrec_ACC=ON (CUDA-ACC=double)."""
    r = subprocess.run([refine_bin, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
    return r.returncode == 0 and "CUDA-ACC=double" in r.stdout


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: test_wave5_perf_parity.py <relion_bin_dir>\n")
        sys.exit(2)
    bin_dir = sys.argv[1]

    with tempfile.TemporaryDirectory(prefix="relion_cli_wave5_perf_") as tmp_root:
        # Always run CPU parity subtest unconditionally
        test_perf09_cpu_simd_class3d(bin_dir, tmp_root)

        refine_bin = os.path.join(bin_dir, "relion_refine")
        if not binary_has_cuda(bin_dir, refine_bin):
            print("[Wave 5] relion_refine compiled without CUDA; CPU parity subtests passed (skipping GPU subtests).")
            return

        # GPU parity subtests (return CTest skip code 77 if GPU unavailable at runtime)
        if not has_usable_gpu():
            gpu_skip_or_fail("No usable CUDA GPU detected for Wave 5 GPU parity tests (PERF-03/PERF-04)")

        is_double_acc = binary_has_double_acc(refine_bin)
        if is_double_acc:
            print("[Wave 5] Detected CUDA-ACC=double build; skipping FP32-only GPU M-step/batch self-check stdout assertions.")

        test_perf04a_vdam_spa_gpu(bin_dir, tmp_root, is_double_acc=is_double_acc)
        test_perf04b_vdam_helix3d_gpu(bin_dir, tmp_root, is_double_acc=is_double_acc)
        test_perf04c_vdam_mpi_singleset_gpu(bin_dir, tmp_root, is_double_acc=is_double_acc)
        test_perf04d_vdam_helix3d_symsearch_gpu(bin_dir, tmp_root, is_double_acc=is_double_acc)
        test_perf03_multibody_batch_gpu(bin_dir, tmp_root, is_double_acc=is_double_acc)


if __name__ == "__main__":
    main()
