#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI test #5: Sweep failing the n-th CUDA allocation — must never SIGSEGV or produce corrupt maps."""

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
    pearson_cc,
    read_mrc,
)


def main():
    bin_dir = sys.argv[1]
    shim_so = sys.argv[2]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    if not has_usable_gpu():
        gpu_skip_or_fail("No usable CUDA GPU detected")
    if not os.path.isfile(shim_so):
        gpu_skip_or_fail(f"CUDA fault shim not built: {shim_so}")

    tmp = tempfile.mkdtemp(prefix="relion_cli_fault_")
    try:
        ref_mrc, part_star, _ = generate_synthetic_dataset(
            bin_dir, tmp, n_particles=24, box=24, angpix=2.0, sym="C1"
        )
        # Baseline clean GPU run
        base_out = os.path.join(tmp, "base")
        base_cmd = [
            refine_bin,
            "--i", part_star, "--ref", ref_mrc, "--K", "1", "--sym", "C1",
            "--iter", "1", "--healpix_order", "1", "--offset_range", "2", "--offset_step", "2",
            "--particle_diameter", "40", "--angpix", "2.0", "--j", "1",
            "--dont_combine_weights_via_disc", "--no_parallel_disc_io",
            "--random_seed", "1", "--perturb", "0", "--gpu", "0", "--verb", "0",
        ]
        r0 = subprocess.run(base_cmd + ["--o", base_out], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        assert r0.returncode == 0, f"Clean GPU baseline failed:\n{r0.stdout[-1000:]}"
        _, _, _, v_base = read_mrc(f"{base_out}_it001_class001.mrc")

        # Sweep fault points n = 1..15
        n_clean_err = 0
        n_clean_ok = 0
        n_injected = 0
        for n in range(1, 16):
            env = os.environ.copy()
            env["LD_PRELOAD"] = shim_so
            env["RELION_CUDA_FAULT_N"] = str(n)
            out_n = os.path.join(tmp, f"fault_{n}")
            r = subprocess.run(
                base_cmd + ["--o", out_n],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=60,
            )
            if "[CUDA_FAULT_SHIM] injected_fail" in r.stdout:
                n_injected += 1
            # Negative returncode means killed by signal (e.g. -11 SIGSEGV / -6 SIGABRT)
            if r.returncode < 0:
                raise AssertionError(f"Signal crash (rc={r.returncode}) at RELION_CUDA_FAULT_N={n}:\n{r.stdout[-1000:]}")
            if r.returncode == 0:
                _, _, _, vn = read_mrc(f"{out_n}_it001_class001.mrc")
                assert all(math.isfinite(v) for v in vn), f"Non-finite map at fault N={n}"
                cc = pearson_cc(v_base, vn)
                assert cc > 0.999, f"Corrupt map at fault N={n}: CC={cc}"
                n_clean_ok += 1
            else:
                n_clean_err += 1
        assert n_injected > 0, "LD_PRELOAD CUDA fault shim never intercepted any allocation!"
        print(f"[gpu_fault_sweep] PASS (15 points: {n_injected} injected, {n_clean_err} clean errors, {n_clean_ok} exact-parity fallbacks, 0 crashes)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
