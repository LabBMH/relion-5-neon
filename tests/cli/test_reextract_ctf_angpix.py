#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI regression test for NEON-S0-01: unbinned --reextract_data_star --premultiply_ctf
with _rlnEvenZernike across pixel sizes.

Verifies:
  1. Both WITH (stale) and WITHOUT _rlnMicrographPixelSize in input particles.star,
     unbinned --reextract_data_star --premultiply_ctf evaluates BOTH CTF and
     _rlnEvenZernike gammaOffset at the target micrograph pixel size (1.0 A/px),
     NOT the binned input particle pixel size (2.0 A/px) or stale _rlnMicrographPixelSize.
  2. CPU Neon (RELION_PREPROCESS_OPT=1), CPU Stock (RELION_PREPROCESS_OPT=0), and
     GPU (--gpu 0, when a CUDA GPU is present) all match the exact target_angpix=1.0
     ground-truth extraction and each other.
  3. Output particles.star does NOT retain stale _rlnMicrographPixelSize in data_optics
     and records _rlnImagePixelSize == 1.0 and _rlnCtfDataAreCtfPremultiplied == 1.
"""

import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (
    has_usable_gpu,
    parse_star_table,
    pearson_cc,
    read_mrc,
    write_mrc,
)


def run_cmd(cmd, cwd, env_extra=None, timeout=120):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    res = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        env=env,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-3000:]}"
        )
    return res.stdout


def build_synthetic_micrograph(mic_path, size=128, angpix=1.0, coords=None):
    """Write a deterministic 2D float32 micrograph with rich multi-frequency features."""
    if coords is None:
        coords = [(40, 40), (88, 40), (40, 88), (88, 88)]
    img = [[0.0] * size for _ in range(size)]
    for y in range(size):
        for x in range(size):
            v = (
                0.25 * math.cos(2.0 * math.pi * (0.11 * x + 0.07 * y))
                + 0.20 * math.sin(2.0 * math.pi * (0.19 * x - 0.13 * y))
                + 0.15 * math.cos(2.0 * math.pi * (0.29 * x + 0.23 * y))
            )
            for idx, (cx, cy) in enumerate(coords):
                dx = x - cx
                dy = y - cy
                r2 = dx * dx + dy * dy
                v += (1.2 + 0.1 * idx) * math.exp(-r2 / 14.0)
                v -= 0.7 * math.exp(-((dx - 3.0) ** 2 + (dy + 2.0) ** 2) / 6.0)
            img[y][x] = v
    write_mrc(mic_path, [img], angpix=angpix, is_stack=False)


def write_micrographs_star(path, mic_rel_path, mic_angpix, even_zernike):
    with open(path, "w") as f:
        f.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        f.write("_rlnOpticsGroupName #1\n")
        f.write("_rlnOpticsGroup #2\n")
        f.write("_rlnMicrographPixelSize #3\n")
        f.write("_rlnVoltage #4\n")
        f.write("_rlnSphericalAberration #5\n")
        f.write("_rlnAmplitudeContrast #6\n")
        f.write("_rlnEvenZernike #7\n")
        f.write(
            f"opticsGroup1 1 {mic_angpix:.4f} 300.0 2.7 0.1 {even_zernike}\n"
        )
        f.write("\n# version 50001\n\ndata_micrographs\n\nloop_\n")
        f.write("_rlnMicrographName #1\n")
        f.write("_rlnOpticsGroup #2\n")
        f.write("_rlnDefocusU #3\n")
        f.write("_rlnDefocusV #4\n")
        f.write("_rlnDefocusAngle #5\n")
        f.write("_rlnCtfBfactor #6\n")
        f.write("_rlnCtfScalefactor #7\n")
        f.write("_rlnPhaseShift #8\n")
        f.write(f"{mic_rel_path} 1 15000.0 14000.0 30.0 0.0 1.0 0.0\n")


def write_coords_star(path, coords):
    with open(path, "w") as f:
        f.write("\ndata_\n\nloop_\n")
        f.write("_rlnCoordinateX #1\n")
        f.write("_rlnCoordinateY #2\n")
        for cx, cy in coords:
            f.write(f"{float(cx):.2f} {float(cy):.2f}\n")


def write_particles_star(path, mic_rel_path, coords, img_angpix, even_zernike, stale_mic_angpix=None, vary_defocus=False):
    with open(path, "w") as f:
        f.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        f.write("_rlnOpticsGroupName #1\n")
        f.write("_rlnOpticsGroup #2\n")
        f.write("_rlnImagePixelSize #3\n")
        f.write("_rlnImageSize #4\n")
        f.write("_rlnImageDimensionality #5\n")
        f.write("_rlnVoltage #6\n")
        f.write("_rlnSphericalAberration #7\n")
        f.write("_rlnAmplitudeContrast #8\n")
        f.write("_rlnEvenZernike #9\n")
        if stale_mic_angpix is not None:
            f.write("_rlnMicrographPixelSize #10\n")
            f.write(
                f"opticsGroup1 1 {img_angpix:.4f} 16 2 300.0 2.7 0.1 {even_zernike} {stale_mic_angpix:.4f}\n"
            )
        else:
            f.write(
                f"opticsGroup1 1 {img_angpix:.4f} 16 2 300.0 2.7 0.1 {even_zernike}\n"
            )

        f.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        f.write("_rlnMicrographName #1\n")
        f.write("_rlnCoordinateX #2\n")
        f.write("_rlnCoordinateY #3\n")
        f.write("_rlnOriginXAngst #4\n")
        f.write("_rlnOriginYAngst #5\n")
        f.write("_rlnOpticsGroup #6\n")
        f.write("_rlnDefocusU #7\n")
        f.write("_rlnDefocusV #8\n")
        f.write("_rlnDefocusAngle #9\n")
        f.write("_rlnCtfBfactor #10\n")
        f.write("_rlnCtfScalefactor #11\n")
        f.write("_rlnPhaseShift #12\n")
        f.write("_rlnImageName #13\n")
        for idx, (cx, cy) in enumerate(coords, start=1):
            du = 15000.0 + (250.0 * idx if vary_defocus else 0.0)
            dv = 14000.0 + (250.0 * idx if vary_defocus else 0.0)
            f.write(
                f"{mic_rel_path} {float(cx):.2f} {float(cy):.2f} 0.0 0.0 1 "
                f"{du:.1f} {dv:.1f} 30.0 0.0 1.0 0.0 {idx:06d}@dummy.mrcs\n"
            )


def max_abs_diff(a, b):
    assert len(a) == len(b) and len(a) > 0
    return max(abs(x - y) for x, y in zip(a, b))


def verify_output_optics(part_star_path, expected_angpix, label):
    cols, rows = parse_star_table(part_star_path, "data_optics")
    assert len(rows) == 1, f"[{label}] Expected 1 optics row in {part_star_path}, got {len(rows)}"
    assert "_rlnMicrographPixelSize" not in cols, (
        f"[{label}] Stale _rlnMicrographPixelSize leaked into output {part_star_path}: cols={cols}"
    )
    out_ap = float(rows[0]["_rlnImagePixelSize"])
    assert abs(out_ap - expected_angpix) < 1e-5, (
        f"[{label}] Expected _rlnImagePixelSize={expected_angpix}, got {out_ap}"
    )
    premult = int(rows[0]["_rlnCtfDataAreCtfPremultiplied"])
    assert premult == 1, f"[{label}] Expected _rlnCtfDataAreCtfPremultiplied=1, got {premult}"


def load_extracted_stack(tmp_dir, part_dir_name):
    mrcs_path = os.path.join(tmp_dir, part_dir_name, "Micrographs", "mic_001.mrcs")
    assert os.path.isfile(mrcs_path), f"Missing extracted stack: {mrcs_path}"
    nx, ny, nz, vals = read_mrc(mrcs_path)
    assert nx == 32 and ny == 32 and nz == 4, f"Unexpected stack dims: {(nx, ny, nz)}"
    assert all(math.isfinite(v) for v in vals), f"Non-finite pixel in {mrcs_path}"
    return vals


def main():
    bin_dir = sys.argv[1]
    preproc_bin = os.path.join(bin_dir, "relion_preprocess")
    assert os.path.isfile(preproc_bin), f"Missing binary: {preproc_bin}"

    tmp = tempfile.mkdtemp(prefix="relion_cli_reextract_ctf_")
    try:
        mic_dir = os.path.join(tmp, "Micrographs")
        os.makedirs(mic_dir, exist_ok=True)
        coords = [(40, 40), (88, 40), (40, 88), (88, 88)]
        mic_rel = "Micrographs/mic_001.mrc"
        mic_path = os.path.join(tmp, mic_rel)
        target_angpix = 1.0
        binned_angpix = 2.0
        # Strong even Zernike phase terms so angpix=1.0 vs angpix=2.0 yields huge measurable divergence
        even_zernike = "[0,0,120,0,0,0,5000,0,5000]"

        build_synthetic_micrograph(mic_path, size=128, angpix=target_angpix, coords=coords)
        write_coords_star(os.path.join(mic_dir, "mic_001_pick.star"), coords)

        mics_star = os.path.join(tmp, "micrographs_ctf.star")
        mics_wrong_star = os.path.join(tmp, "micrographs_wrong_ap.star")
        write_micrographs_star(mics_star, mic_rel, target_angpix, even_zernike)
        write_micrographs_star(mics_wrong_star, mic_rel, binned_angpix, even_zernike)

        # 1. Exact ground-truth extraction directly from micrographs at target_angpix = 1.0
        run_cmd(
            [
                preproc_bin,
                "--i", mics_star,
                "--coord_dir", ".",
                "--coord_suffix", "_pick.star",
                "--extract", "--extract_size", "32",
                "--premultiply_ctf",
                "--part_dir", "ref_1p0",
                "--part_star", "ref_1p0/particles.star",
                "--j", "1",
            ],
            cwd=tmp,
            env_extra={"RELION_PREPROCESS_OPT": "0"},
        )
        ref_vals = load_extracted_stack(tmp, "ref_1p0")

        # Negative control: verify wrong angpix=2.0 produces clearly different CTF premultiplication
        run_cmd(
            [
                preproc_bin,
                "--i", mics_wrong_star,
                "--coord_dir", ".",
                "--coord_suffix", "_pick.star",
                "--extract", "--extract_size", "32",
                "--premultiply_ctf",
                "--part_dir", "ctrl_2p0",
                "--part_star", "ctrl_2p0/particles.star",
                "--j", "1",
            ],
            cwd=tmp,
            env_extra={"RELION_PREPROCESS_OPT": "0"},
        )
        wrong_vals = load_extracted_stack(tmp, "ctrl_2p0")
        ctrl_cc = pearson_cc(ref_vals, wrong_vals)
        ctrl_diff = max_abs_diff(ref_vals, wrong_vals)
        print(f"[reextract_ctf_angpix] control 1.0 vs 2.0 A/px: CC={ctrl_cc:.6f}, max_diff={ctrl_diff:.4e}")
        assert ctrl_cc < 0.95 and ctrl_diff > 1e-2, (
            f"Test sensitivity too weak: angpix 1.0 vs 2.0 CC={ctrl_cc}, max_diff={ctrl_diff}"
        )

        # 2. Build both re-extraction inputs: WITHOUT and WITH stale _rlnMicrographPixelSize=2.0
        part_no_mic_ap = os.path.join(tmp, "particles_no_mic_ap.star")
        part_stale_mic_ap = os.path.join(tmp, "particles_stale_mic_ap.star")
        write_particles_star(
            part_no_mic_ap, mic_rel, coords, binned_angpix, even_zernike, stale_mic_angpix=None
        )
        write_particles_star(
            part_stale_mic_ap, mic_rel, coords, binned_angpix, even_zernike, stale_mic_angpix=binned_angpix
        )

        use_gpu = has_usable_gpu()
        cases = [
            ("without_mic_ap", part_no_mic_ap),
            ("with_stale_mic_ap", part_stale_mic_ap),
        ]

        for case_name, in_star in cases:
            # CPU Stock (OPT=0)
            dir_cpu0 = f"{case_name}_cpu0"
            run_cmd(
                [
                    preproc_bin,
                    "--i", mics_star,
                    "--reextract_data_star", in_star,
                    "--extract", "--extract_size", "32",
                    "--premultiply_ctf",
                    "--part_dir", dir_cpu0,
                    "--part_star", f"{dir_cpu0}/particles.star",
                    "--j", "2",
                ],
                cwd=tmp,
                env_extra={"RELION_PREPROCESS_OPT": "0"},
            )
            vals_cpu0 = load_extracted_stack(tmp, dir_cpu0)
            verify_output_optics(os.path.join(tmp, dir_cpu0, "particles.star"), target_angpix, f"{case_name}/cpu0")
            cc0 = pearson_cc(ref_vals, vals_cpu0)
            md0 = max_abs_diff(ref_vals, vals_cpu0)
            print(f"[reextract_ctf_angpix] {case_name}/cpu0 vs ref(1.0 A/px): CC={cc0:.7f}, max_diff={md0:.3e}")
            assert cc0 >= 0.99999 and md0 < 1e-4, f"[{case_name}/cpu0] mismatch vs target_angpix=1.0: CC={cc0}, md={md0}"

            # CPU Neon (OPT=1)
            dir_cpu1 = f"{case_name}_cpu1"
            run_cmd(
                [
                    preproc_bin,
                    "--i", mics_star,
                    "--reextract_data_star", in_star,
                    "--extract", "--extract_size", "32",
                    "--premultiply_ctf",
                    "--part_dir", dir_cpu1,
                    "--part_star", f"{dir_cpu1}/particles.star",
                    "--j", "2",
                ],
                cwd=tmp,
                env_extra={"RELION_PREPROCESS_OPT": "1"},
            )
            vals_cpu1 = load_extracted_stack(tmp, dir_cpu1)
            verify_output_optics(os.path.join(tmp, dir_cpu1, "particles.star"), target_angpix, f"{case_name}/cpu1")
            cc1 = pearson_cc(ref_vals, vals_cpu1)
            md1 = max_abs_diff(ref_vals, vals_cpu1)
            print(f"[reextract_ctf_angpix] {case_name}/cpu1 vs ref(1.0 A/px): CC={cc1:.7f}, max_diff={md1:.3e}")
            assert cc1 >= 0.99999 and md1 < 1e-4, f"[{case_name}/cpu1] mismatch vs target_angpix=1.0: CC={cc1}, md={md1}"

            # GPU (--gpu 0) when available
            if use_gpu:
                dir_gpu = f"{case_name}_gpu"
                run_cmd(
                    [
                        preproc_bin,
                        "--i", mics_star,
                        "--reextract_data_star", in_star,
                        "--extract", "--extract_size", "32",
                        "--premultiply_ctf",
                        "--part_dir", dir_gpu,
                        "--part_star", f"{dir_gpu}/particles.star",
                        "--j", "2",
                        "--gpu", "0",
                    ],
                    cwd=tmp,
                    env_extra={"RELION_PREPROCESS_OPT": "1"},
                )
                vals_gpu = load_extracted_stack(tmp, dir_gpu)
                verify_output_optics(os.path.join(tmp, dir_gpu, "particles.star"), target_angpix, f"{case_name}/gpu")
                cc_g_ref = pearson_cc(ref_vals, vals_gpu)
                md_g_ref = max_abs_diff(ref_vals, vals_gpu)
                cc_g_cpu = pearson_cc(vals_cpu1, vals_gpu)
                md_g_cpu = max_abs_diff(vals_cpu1, vals_gpu)
                print(
                    f"[reextract_ctf_angpix] {case_name}/gpu vs ref: CC={cc_g_ref:.7f}, max_diff={md_g_ref:.3e}; "
                    f"vs cpu1: CC={cc_g_cpu:.7f}, max_diff={md_g_cpu:.3e}"
                )
                assert cc_g_ref >= 0.99999 and md_g_ref < 1e-4, (
                    f"[{case_name}/gpu] mismatch vs target_angpix=1.0: CC={cc_g_ref}, md={md_g_ref}"
                )
                assert cc_g_cpu >= 0.99999 and md_g_cpu < 1e-4, (
                    f"[{case_name}/gpu] CPU vs GPU parity failed: CC={cc_g_cpu}, md={md_g_cpu}"
                )

        # 3. Per-particle defocus (!ctf_all_same) exercising GPU d_gamma_offset kernel vs CPU
        part_var_def = os.path.join(tmp, "particles_var_defocus.star")
        write_particles_star(
            part_var_def, mic_rel, coords, binned_angpix, even_zernike,
            stale_mic_angpix=binned_angpix, vary_defocus=True
        )
        run_cmd(
            [
                preproc_bin, "--i", mics_star, "--reextract_data_star", part_var_def,
                "--extract", "--extract_size", "32", "--premultiply_ctf",
                "--part_dir", "var_def_cpu", "--part_star", "var_def_cpu/particles.star", "--j", "2",
            ],
            cwd=tmp, env_extra={"RELION_PREPROCESS_OPT": "1"},
        )
        vals_vd_cpu = load_extracted_stack(tmp, "var_def_cpu")
        verify_output_optics(os.path.join(tmp, "var_def_cpu", "particles.star"), target_angpix, "var_def/cpu")
        if use_gpu:
            run_cmd(
                [
                    preproc_bin, "--i", mics_star, "--reextract_data_star", part_var_def,
                    "--extract", "--extract_size", "32", "--premultiply_ctf",
                    "--part_dir", "var_def_gpu", "--part_star", "var_def_gpu/particles.star", "--j", "2", "--gpu", "0",
                ],
                cwd=tmp, env_extra={"RELION_PREPROCESS_OPT": "1"},
            )
            vals_vd_gpu = load_extracted_stack(tmp, "var_def_gpu")
            verify_output_optics(os.path.join(tmp, "var_def_gpu", "particles.star"), target_angpix, "var_def/gpu")
            cc_vd = pearson_cc(vals_vd_cpu, vals_vd_gpu)
            md_vd = max_abs_diff(vals_vd_cpu, vals_vd_gpu)
            print(f"[reextract_ctf_angpix] var_def(!ctf_all_same) gpu vs cpu: CC={cc_vd:.7f}, max_diff={md_vd:.3e}")
            assert cc_vd >= 0.99999 and md_vd < 1e-4, f"[var_def] CPU vs GPU parity failed: CC={cc_vd}, md={md_vd}"

        print("[reextract_ctf_angpix] PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
