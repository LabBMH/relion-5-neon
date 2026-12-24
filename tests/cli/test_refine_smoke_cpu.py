#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI test #1: CPU relion_refine smoke test vs synthetic truth (K=2, C1 & D2, plus zero-ref CC)."""

import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (
    generate_synthetic_dataset,
    parse_star_table,
    pearson_cc,
    read_mrc,
    write_mrc,
)


def run_cmd(cmd, timeout=120):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if res.returncode != 0:
        raise AssertionError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-2000:]}")
    return res.stdout


def main():
    bin_dir = sys.argv[1]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    tmp = tempfile.mkdtemp(prefix="relion_cli_smoke_cpu_")
    try:
        for sym in ("C1", "D2"):
            case_dir = os.path.join(tmp, f"case_{sym}")
            ref_mrc, part_star, _ = generate_synthetic_dataset(
                bin_dir, case_dir, n_particles=48, box=24, angpix=2.0, sym=sym
            )
            _, _, _, ref_vals = read_mrc(ref_mrc)

            out_prefix = os.path.join(case_dir, "run")
            run_cmd([
                refine_bin,
                "--i", part_star,
                "--ref", ref_mrc,
                "--o", out_prefix,
                "--K", "2",
                "--sym", sym,
                "--iter", "2",
                "--healpix_order", "1",
                "--offset_range", "2",
                "--offset_step", "2",
                "--particle_diameter", "40",
                "--angpix", "2.0",
                "--j", "2",
                "--pool", "16",
                "--dont_combine_weights_via_disc",
                "--no_parallel_disc_io",
                "--verb", "0",
            ])

            # At least one of the 2 classes must faithfully recover the reference (catches M18 class-offset bug!)
            ccs = []
            for k in (1, 2):
                cls_mrc = f"{out_prefix}_it002_class00{k}.mrc"
                assert os.path.isfile(cls_mrc), f"Missing {cls_mrc}"
                _, _, _, vals = read_mrc(cls_mrc)
                assert all(math.isfinite(v) for v in vals), f"Non-finite voxel in {cls_mrc}"
                ccs.append(pearson_cc(ref_vals, vals))
            best_cc = max(ccs)
            print(f"[smoke_cpu] sym={sym} K=2 class CCs={[round(c, 4) for c in ccs]} best={best_cc:.4f}")
            assert best_cc > 0.90, f"Low CC for sym={sym}: {ccs}"

            # Check data.star has finite NormCorrection and valid classes
            data_star = f"{out_prefix}_it002_data.star"
            _, rows = parse_star_table(data_star)
            assert len(rows) == 48, f"Expected 48 particles, got {len(rows)}"
            for r in rows:
                nc = float(r["_rlnNormCorrection"])
                assert math.isfinite(nc) and nc > 0.0

        # Also test zero-reference + --firstiter_cc stays completely finite (catches M17!)
        zdir = os.path.join(tmp, "case_zeroref_cc")
        _, part_star, _ = generate_synthetic_dataset(bin_dir, zdir, n_particles=24, box=24, angpix=2.0, sym="C1")
        zero_ref = os.path.join(zdir, "zero.mrc")
        write_mrc(zero_ref, [[[0.0] * 24 for _ in range(24)] for _ in range(24)], angpix=2.0)
        z_out = os.path.join(zdir, "run")
        run_cmd([
            refine_bin,
            "--i", part_star,
            "--ref", zero_ref,
            "--o", z_out,
            "--K", "1",
            "--sym", "C1",
            "--iter", "1",
            "--firstiter_cc",
            "--healpix_order", "1",
            "--offset_range", "2",
            "--offset_step", "2",
            "--particle_diameter", "40",
            "--angpix", "2.0",
            "--j", "2",
            "--dont_combine_weights_via_disc",
            "--no_parallel_disc_io",
            "--verb", "0",
        ])
        _, _, _, zvals = read_mrc(f"{z_out}_it001_class001.mrc")
        assert all(math.isfinite(v) for v in zvals), "Zero-ref --firstiter_cc produced NaN/Inf!"
        print("[smoke_cpu] zero-ref --firstiter_cc PASS (all finite)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
