#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI test #3: A single NaN pixel in a particle stack must error cleanly on CPU and GPU (P2A-01)."""

import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import generate_synthetic_dataset, gpu_skip_or_fail, has_usable_gpu


def inject_nan_pixel(mrcs_path):
    with open(mrcs_path, "r+b") as fh:
        fh.seek(1024 + 4 * 17)
        fh.write(struct.pack("<f", float("nan")))


def main():
    bin_dir = sys.argv[1]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    with tempfile.TemporaryDirectory(prefix="relion_cli_nan_") as tmp:
        ref_mrc, part_star, mrcs_path = generate_synthetic_dataset(
            bin_dir, tmp, n_particles=16, box=24, angpix=2.0, sym="C1"
        )
        inject_nan_pixel(mrcs_path)

        base = [
            refine_bin,
            "--i", part_star,
            "--ref", ref_mrc,
            "--K", "1",
            "--sym", "C1",
            "--iter", "1",
            "--healpix_order", "1",
            "--offset_range", "2",
            "--offset_step", "2",
            "--particle_diameter", "40",
            "--angpix", "2.0",
            "--j", "2",
            "--dont_combine_weights_via_disc",
            "--no_parallel_disc_io",
            "--verb", "0",
        ]

        r_cpu = subprocess.run(
            base + ["--o", os.path.join(tmp, "out_cpu")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        print(f"[nan_pixel] CPU rc={r_cpu.returncode}")
        assert r_cpu.returncode != 0, f"CPU refine silently succeeded on NaN pixel!\n{r_cpu.stdout[-1000:]}"

        h = subprocess.run([refine_bin, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if "--gpu" not in h.stdout or not has_usable_gpu():
            gpu_skip_or_fail("No usable CUDA GPU detected; GPU NaN pixel check skipped")

        r_gpu = subprocess.run(
            base + ["--o", os.path.join(tmp, "out_gpu"), "--gpu", "0"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        print(f"[nan_pixel] GPU rc={r_gpu.returncode}")
        assert r_gpu.returncode != 0, f"GPU refine silently succeeded on NaN pixel!\n{r_gpu.stdout[-1000:]}"


if __name__ == "__main__":
    main()
