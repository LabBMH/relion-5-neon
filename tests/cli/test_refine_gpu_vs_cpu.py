#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI test #2: GPU vs CPU relion_refine parity (aligned, --skip_align, and --pad 1)."""

import math
import os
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
)


def run_cmd(cmd, env=None, timeout=120):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=timeout)
    if res.returncode != 0:
        raise AssertionError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-2000:]}")
    return res.stdout


def main():
    bin_dir = sys.argv[1]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    if not has_usable_gpu():
        gpu_skip_or_fail("No usable CUDA GPU detected")

    # Quick probe that relion_refine was compiled with CUDA
    h = subprocess.run([refine_bin, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if "--gpu" not in h.stdout:
        gpu_skip_or_fail("relion_refine compiled without CUDA")

    tmp = tempfile.mkdtemp(prefix="relion_cli_gpu_vs_cpu_")
    try:
        ref_mrc, part_star, _ = generate_synthetic_dataset(
            bin_dir, tmp, n_particles=48, box=24, angpix=2.0, sym="C1"
        )

        # (label, extra_args, extra_env)
        modes = [
            ("aligned_pad2", ["--healpix_order", "1", "--offset_range", "2", "--offset_step", "2", "--pad", "2"], {}),
            ("aligned_pad1", ["--healpix_order", "1", "--offset_range", "2", "--offset_step", "2", "--pad", "1"], {"RELION_FD2_FINE": "2"}),
            ("skip_align", ["--skip_align", "--K", "2", "--pad", "2"], {}),
        ]

        for label, extra, extra_env in modes:
            base_args = [
                refine_bin,
                "--i", part_star,
                "--ref", ref_mrc,
                "--sym", "C1",
                "--iter", "2",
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
            if "--K" not in extra:
                base_args += ["--K", "1"]

            cpu_out = os.path.join(tmp, f"cpu_{label}")
            gpu_out = os.path.join(tmp, f"gpu_{label}")
            env = os.environ.copy()
            env.update(extra_env)

            run_cmd(base_args + extra + ["--o", cpu_out], env=env)
            run_cmd(base_args + extra + ["--o", gpu_out, "--gpu", "0"], env=env)

            _, _, _, v_cpu = read_mrc(f"{cpu_out}_it002_class001.mrc")
            _, _, _, v_gpu = read_mrc(f"{gpu_out}_it002_class001.mrc")
            assert all(math.isfinite(v) for v in v_gpu), f"Non-finite GPU map in {label}"
            cc = pearson_cc(v_cpu, v_gpu)

            _, r_cpu = parse_star_table(f"{cpu_out}_it002_data.star")
            _, r_gpu = parse_star_table(f"{gpu_out}_it002_data.star")
            assert len(r_cpu) == len(r_gpu) == 48
            max_nc_rel = max(
                abs(float(a["_rlnNormCorrection"]) - float(b["_rlnNormCorrection"]))
                / max(1e-6, abs(float(a["_rlnNormCorrection"])))
                for a, b in zip(r_cpu, r_gpu)
            )
            print(f"[gpu_vs_cpu] {label}: map CC={cc:.6f} max_norm_rel={max_nc_rel:.3e}")
            min_cc = 0.99 if label == "aligned_pad1" else 0.999
            assert cc > min_cc, f"GPU vs CPU map CC too low for {label}: {cc}"
            assert max_nc_rel < 5e-2, f"GPU vs CPU NormCorrection mismatch for {label}: {max_nc_rel}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
