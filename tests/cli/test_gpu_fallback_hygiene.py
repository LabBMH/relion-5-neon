#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI regression tests for v5.0.13 Wave 1 & Wave 2 GPU fallback hygiene."""

import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (
    generate_synthetic_dataset,
    write_mrc,
)


def run_cmd(cmd, env_extra=None, timeout=120):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
    if res.returncode != 0:
        raise AssertionError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-2500:]}")
    return res.stdout


def has_nvidia_smi():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def poll_process_gpu_pids(cmd, env_extra=None, timeout=120):
    """Run cmd redirecting output to a temp file (avoiding pipe-buffer deadlocks) while polling nvidia-smi."""
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    saw_gpu = False
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        try:
            while proc.poll() is None:
                if time.time() - t0 > timeout:
                    proc.kill()
                    proc.wait(timeout=10)
                    raise AssertionError(f"Timeout running: {' '.join(cmd)}")
                try:
                    smi = subprocess.run(
                        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
                    )
                    pids = {line.strip() for line in smi.stdout.splitlines() if line.strip()}
                    if str(proc.pid) in pids:
                        saw_gpu = True
                except Exception:
                    pass
                time.sleep(0.05)
            proc.wait(timeout=10)
            logf.seek(0)
            out = logf.read()
            if proc.returncode != 0:
                raise AssertionError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{out[-2500:]}")
            return out, saw_gpu
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def main():
    bin_dir = sys.argv[1]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    helix_bin = os.path.join(bin_dir, "relion_helix_toolbox")
    mask_bin = os.path.join(bin_dir, "relion_mask_create")
    post_bin = os.path.join(bin_dir, "relion_postprocess")
    tmp = tempfile.mkdtemp(prefix="relion_cli_gpu_fallback_")
    gpu_present = has_nvidia_smi()

    try:
        # 1. Wave 1: relion_refine --skip_align & --skip_rotate fallback reasons + zero idle GPU context
        # Run on CUDA+GPU hosts (or -DCUDA=OFF builds where --gpu is cleanly ignored with warning).
        case_dir = os.path.join(tmp, "refine_fallback")
        ref_mrc, part_star, _ = generate_synthetic_dataset(
            bin_dir, case_dir, n_particles=48, box=24, angpix=2.0, sym="C1"
        )

        # Probe whether this binary was built with CUDA support
        probe_cmd = [
            refine_bin,
            "--i", part_star, "--ref", ref_mrc, "--o", os.path.join(case_dir, "nn"),
            "--K", "2", "--sym", "C1", "--iter", "1", "--skip_align", "--NN",
            "--particle_diameter", "40", "--angpix", "2.0", "--j", "2",
            "--dont_combine_weights_via_disc", "--no_parallel_disc_io", "--gpu", "0",
        ]
        if gpu_present:
            out_nn, saw_gpu = poll_process_gpu_pids(probe_cmd)
            cuda_enabled_build = ("compiled without CUDA" not in out_nn)
            if cuda_enabled_build:
                assert not saw_gpu, "relion_refine --skip_align --NN --gpu 0 created an idle CUDA context!"
                assert "non-trilinear interpolation (--NN)" in out_nn, f"Missing --NN reason:\n{out_nn[-1500:]}"
                assert "no GPU context allocated" in out_nn, f"Missing zero-context message:\n{out_nn[-1500:]}"
            print(f"[gpu_fallback] refine --skip_align --NN --gpu 0 PASS (cuda_build={cuda_enabled_build})")

            # 1b. RELION_STOCK_PARITY=1 --skip_align --gpu 0 -> clean CPU fallback with 0 MiB GPU context
            cmd_sp = [
                refine_bin,
                "--i", part_star, "--ref", ref_mrc, "--o", os.path.join(case_dir, "sp"),
                "--K", "2", "--sym", "C1", "--iter", "1", "--skip_align",
                "--particle_diameter", "40", "--angpix", "2.0", "--j", "2",
                "--dont_combine_weights_via_disc", "--no_parallel_disc_io", "--gpu", "0",
            ]
            out_sp, saw_gpu = poll_process_gpu_pids(cmd_sp, env_extra={"RELION_STOCK_PARITY": "1"})
            if cuda_enabled_build:
                assert not saw_gpu, "RELION_STOCK_PARITY=1 relion_refine --skip_align --gpu 0 created a CUDA context!"
                assert "RELION_STOCK_PARITY=1" in out_sp, f"Missing STOCK_PARITY reason:\n{out_sp[-1500:]}"
            print("[gpu_fallback] RELION_STOCK_PARITY=1 refine --skip_align --gpu 0 PASS")

            # 1c. --skip_rotate --gpu 0 -> clean CPU fallback with explicit --skip_rotate reason and 0 MiB GPU context
            cmd_sr = [
                refine_bin,
                "--i", part_star, "--ref", ref_mrc, "--o", os.path.join(case_dir, "sr"),
                "--K", "1", "--sym", "C1", "--iter", "1", "--skip_rotate",
                "--offset_range", "2", "--offset_step", "2",
                "--particle_diameter", "40", "--angpix", "2.0", "--j", "2",
                "--dont_combine_weights_via_disc", "--no_parallel_disc_io", "--gpu", "0",
            ]
            out_sr, saw_gpu = poll_process_gpu_pids(cmd_sr)
            if cuda_enabled_build:
                assert not saw_gpu, "relion_refine --skip_rotate --gpu 0 created an idle CUDA context!"
                assert "--skip_rotate" in out_sr and "no GPU context allocated" in out_sr, f"Missing --skip_rotate reason:\n{out_sr[-1500:]}"
            print("[gpu_fallback] refine --skip_rotate --gpu 0 PASS")
        else:
            # CPU-only host: probe gracefully (passes on -DCUDA=OFF; skips CUDA-device tests on -DCUDA=ON without GPU)
            res = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
            if res.returncode == 0 and "compiled without CUDA" in res.stdout:
                print("[gpu_fallback] -DCUDA=OFF refine --gpu cleanly ignored on CPU-only host PASS")
            else:
                print("[gpu_fallback] no GPU visible on host; skipping CUDA-device refine tests")

        # 2. Wave 2: relion_helix_toolbox --gpu "", bare --gpu --i ..., --gpu 0:0, --gpu false, invalid/-1/999, STOCK_PARITY=1, CPU-only subcommand
        hlx_dir = os.path.join(tmp, "helix_tb")
        os.makedirs(hlx_dir, exist_ok=True)
        in_vol = os.path.join(hlx_dir, "in.mrc")
        vol_data = [[[0.0] * 32 for _ in range(32)] for _ in range(32)]
        for z in range(6, 26):
            for y in range(12, 20):
                for x in range(12, 20):
                    vol_data[z][y][x] = 1.0
        write_mrc(in_vol, vol_data, angpix=2.0)

        # 2a. Bare --gpu followed directly by --i must NOT swallow --i
        run_cmd([
            helix_bin, "--impose", "--gpu", "--i", in_vol, "--o", os.path.join(hlx_dir, "out_bare.mrc"),
            "--angpix", "2.0", "--cyl_outer_diameter", "24", "--rise", "4.0", "--twist", "20.0",
            "--z_percentage", "0.3", "--width", "2",
        ])
        assert os.path.isfile(os.path.join(hlx_dir, "out_bare.mrc"))

        # 2b. Empty --gpu "", multi-device spec --gpu 0:0, and backward-compat --gpu false
        for tag, spec in [("empty", ""), ("colon", "0:0"), ("false", "false")]:
            out_path = os.path.join(hlx_dir, f"out_{tag}.mrc")
            out_h = run_cmd([
                helix_bin, "--impose", "--gpu", spec, "--i", in_vol, "--o", out_path,
                "--angpix", "2.0", "--cyl_outer_diameter", "24", "--rise", "4.0", "--twist", "20.0",
                "--z_percentage", "0.3", "--width", "2",
            ])
            assert os.path.isfile(out_path)
            if tag == "colon" and gpu_present:
                assert "Invalid --gpu device ID" not in out_h, f"Colon GPU spec rejected:\n{out_h}"
            if tag == "false":
                assert "WARNING" not in out_h or "did not specify" in out_h
        print("[gpu_fallback] helix_toolbox bare / empty / 0:0 / false PASS")

        # 2c. RELION_STOCK_PARITY=1 forces CPU with explicit message
        out_hlx_sp = run_cmd([
            helix_bin, "--impose", "--gpu", "0", "--i", in_vol, "--o", os.path.join(hlx_dir, "out_sp.mrc"),
            "--angpix", "2.0", "--cyl_outer_diameter", "24", "--rise", "4.0", "--twist", "20.0",
            "--z_percentage", "0.3", "--width", "2",
        ], env_extra={"RELION_STOCK_PARITY": "1"})
        assert "RELION_STOCK_PARITY=1" in out_hlx_sp, f"Missing STOCK_PARITY in helix_toolbox:\n{out_hlx_sp}"

        # 2d. Negative and out-of-range GPU ids warn and fall back to CPU cleanly
        for bad_id in ("-1", "999"):
            out_hlx_bad = run_cmd([
                helix_bin, "--impose", "--gpu", bad_id, "--i", in_vol, "--o", os.path.join(hlx_dir, f"out_bad_{bad_id}.mrc"),
                "--angpix", "2.0", "--cyl_outer_diameter", "24", "--rise", "4.0", "--twist", "20.0",
                "--z_percentage", "0.3", "--width", "2",
            ])
            assert "falling back to CPU" in out_hlx_bad or "compiled without CUDA" in out_hlx_bad, (
                f"Missing fallback warning for --gpu {bad_id}:\n{out_hlx_bad}"
            )

        # 2e. CPU-only subcommand with --gpu warns cleanly
        out_hlx_cyl = run_cmd([
            helix_bin, "--cylinder", "--gpu", "0", "--o", os.path.join(hlx_dir, "cyl.mrc"),
            "--boxdim", "32", "--cyl_outer_diameter", "20", "--angpix", "2.0",
        ])
        assert "only supported for --impose and --search" in out_hlx_cyl, f"Missing CPU-only warning:\n{out_hlx_cyl}"
        print("[gpu_fallback] helix_toolbox STOCK_PARITY / negative / OOB / CPU-only PASS")

        # 3. Wave 2: relion_mask_create bare --gpu (normal + STOCK_PARITY=1 + RELION_NO_GPU_MASK=1)
        mask_dir = os.path.join(tmp, "mask")
        os.makedirs(mask_dir, exist_ok=True)
        run_cmd([
            mask_bin, "--gpu", "--denovo", "--box_size", "16", "--outer_radius", "6",
            "--o", os.path.join(mask_dir, "m_bare.mrc"), "--angpix", "2.0",
        ])
        assert os.path.isfile(os.path.join(mask_dir, "m_bare.mrc"))
        out_msk_sp = run_cmd([
            mask_bin, "--gpu", "--denovo", "--box_size", "16", "--outer_radius", "6",
            "--o", os.path.join(mask_dir, "m_sp.mrc"), "--angpix", "2.0",
        ], env_extra={"RELION_STOCK_PARITY": "1"})
        assert "RELION_STOCK_PARITY=1" in out_msk_sp, f"Missing STOCK_PARITY in mask_create:\n{out_msk_sp}"
        out_msk_no = run_cmd([
            mask_bin, "--gpu", "0", "--denovo", "--box_size", "16", "--outer_radius", "6",
            "--o", os.path.join(mask_dir, "m_no.mrc"), "--angpix", "2.0",
        ], env_extra={"RELION_NO_GPU_MASK": "1"})
        assert "RELION_NO_GPU_MASK" in out_msk_no, f"Missing RELION_NO_GPU_MASK in mask_create:\n{out_msk_no}"
        print("[gpu_fallback] mask_create bare --gpu / STOCK_PARITY=1 / RELION_NO_GPU_MASK=1 PASS")

        # 4. Wave 2: relion_postprocess STOCK_PARITY=1 & --ampl_corr --auto_mask --gpu (0 MiB GPU context!)
        if os.path.isfile(post_bin):
            pp_dir = os.path.join(tmp, "post")
            os.makedirs(pp_dir, exist_ok=True)
            # Build two correlated synthetic half-maps with non-zero signal so FSC drops cleanly
            import math
            h1 = [[[0.0] * 24 for _ in range(24)] for _ in range(24)]
            h2 = [[[0.0] * 24 for _ in range(24)] for _ in range(24)]
            for z in range(24):
                for y in range(24):
                    for x in range(24):
                        dz, dy, dx = z - 12, y - 12, x - 12
                        r2 = dx * dx + dy * dy + dz * dz
                        sig = math.exp(-r2 / 18.0)
                        n1 = 0.05 * math.sin(1.7 * x + 2.3 * y + 3.1 * z)
                        n2 = 0.05 * math.cos(2.9 * x - 1.3 * y + 1.9 * z)
                        h1[z][y][x] = sig + n1
                        h2[z][y][x] = sig + n2
            h1_mrc = os.path.join(pp_dir, "run_half1_class001_unfil.mrc")
            h2_mrc = os.path.join(pp_dir, "run_half2_class001_unfil.mrc")
            write_mrc(h1_mrc, h1, angpix=2.0)
            write_mrc(h2_mrc, h2, angpix=2.0)

            out_pp_sp = run_cmd([
                post_bin, "--i", h1_mrc, "--o", os.path.join(pp_dir, "pp_sp"),
                "--angpix", "2.0", "--gpu", "0", "--adhoc_bfac", "0",
            ], env_extra={"RELION_STOCK_PARITY": "1"})
            assert "RELION_STOCK_PARITY=1" in out_pp_sp, f"Missing STOCK_PARITY in postprocess:\n{out_pp_sp}"

            cmd_pp_ac = [
                post_bin, "--i", h1_mrc, "--o", os.path.join(pp_dir, "pp_ac"),
                "--angpix", "2.0", "--gpu", "0", "--ampl_corr", "--adhoc_bfac", "0",
            ]
            if gpu_present:
                out_pp_ac, saw_gpu_pp = poll_process_gpu_pids(cmd_pp_ac)
                assert not saw_gpu_pp, "postprocess --ampl_corr --gpu 0 allocated a CUDA context!"
            else:
                out_pp_ac = run_cmd(cmd_pp_ac)
            assert "--ampl_corr runs on CPU" in out_pp_ac, f"Missing --ampl_corr CPU note:\n{out_pp_ac}"
            print("[gpu_fallback] postprocess STOCK_PARITY=1 & --ampl_corr --gpu 0 PASS")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
