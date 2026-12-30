#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI CUDA parity test for the first iteration's correlation search on 2D tilt stacks (RELION_FIRSTITER_CC_OPT).

Runs one --firstiter_cc iteration of a global search on synthetic tilt stacks with RELION_FIRSTITER_CC_OPT=0, 1 and 2:
- 33 translations (one block of the kernel) with --pad 2 and one class,
- 515 translations (five blocks, the last one partly filled) with --pad 1 and two classes,
- 7 translations, which stay with the original kernel.

With the switch at 2 every score of both kernels is compared inside relion_refine, which ends with an error if they
differ. Here the poses, classes and maps of the runs with 0 and 1 are compared.

    test_tomo_firstiter_cc_gpu.py <bin dir> [--bench]

--bench times the first iteration with 0 and 1 on larger images and a finer search instead.
"""

import os
import re
import shutil
import sys
import tempfile
import time

from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import binary_has_cuda, gpu_skip_or_fail, has_usable_gpu, parse_star_table, pearson_cc, read_mrc
from synth_helper import run_cmd as _run_cmd
from test_tomo_skip_align_gpu import build_synthetic_sta_mode_a

run_cmd = partial(_run_cmd, timeout=600, clear_stock_parity=True)

CHECKED = re.compile(r"RELION_FIRSTITER_CC_OPT=2: (\d+) scores, largest relative difference (\S+)")
POSE = (
    "_rlnAngleRot", "_rlnAngleTilt", "_rlnAnglePsi", "_rlnOriginXAngst", "_rlnOriginYAngst", "_rlnOriginZAngst",
    "_rlnClassNumber",
)


def synthetic_particles(work_dir, box, n_particles):
    """The skip-align test's tilt stacks without its first particle, which has no visible tilt: nothing can be aligned to it."""
    ios_star, ref_mrc = build_synthetic_sta_mode_a(work_dir, box=box, angpix=2.0, n_particles=n_particles + 1)
    particles_star = os.path.join(work_dir, "particles.star")
    with open(particles_star) as fh:
        lines = fh.readlines()
    with open(particles_star, "w") as fh:
        fh.writelines(line for line in lines if not line.startswith("TS_01 1 "))
    return ios_star, ref_mrc


def first_iteration(refine_bin, ios_star, ref_mrc, prefix, mode, n_classes, pad, offset_range, healpix_order=1, diameter=40):
    cmd = [
        refine_bin, "--ios", ios_star, "--ref", ref_mrc, "--o", prefix,
        "--K", str(n_classes), "--sym", "C1", "--iter", "1", "--firstiter_cc",
        "--healpix_order", str(healpix_order), "--oversampling", "1",
        "--offset_range", str(offset_range), "--offset_step", "1",
        "--particle_diameter", str(diameter), "--ctf", "--pad", str(pad), "--zero_mask", "--flatten_solvent",
        "--norm", "--scale", "--dont_check_norm", "--j", "2", "--pool", "8", "--dont_combine_weights_via_disc",
        "--preread_images", "--random_seed", "42", "--gpu", "0",
    ]
    t0 = time.time()
    out = run_cmd(cmd, env_extra={"RELION_FIRSTITER_CC_OPT": str(mode)})
    return out, time.time() - t0


def same_results(off, on, n_classes, label):
    _, rows_off = parse_star_table(f"{off}_it001_data.star", "data_particles")
    _, rows_on = parse_star_table(f"{on}_it001_data.star", "data_particles")
    assert len(rows_off) == len(rows_on) > 0, f"[{label}] particle tables differ in length"
    moved = [
        i for i, (a, b) in enumerate(zip(rows_off, rows_on)) if any(abs(float(a[c]) - float(b[c])) > 1e-4 for c in POSE)
    ]
    # Two poses can score the same to within the rounding of a sum, so one particle may go either way
    assert len(moved) <= 1, f"[{label}] {len(moved)} of {len(rows_on)} particles have another pose or class: {moved}"
    ccs = []
    for k in range(1, n_classes + 1):
        a = read_mrc(f"{off}_it001_class{k:03d}.mrc")[3]
        b = read_mrc(f"{on}_it001_class{k:03d}.mrc")[3]
        ccs.append(pearson_cc(a, b))
    print(f"[{label}] {len(rows_on) - len(moved)} of {len(rows_on)} poses the same, map CC {min(ccs):.8f}")
    if not moved:
        assert min(ccs) > 0.99999, f"[{label}] maps differ: CC {ccs}"


def bench(refine_bin, tmp):
    ios_star, ref_mrc = synthetic_particles(os.path.join(tmp, "data"), box=64, n_particles=18)
    seconds = {}
    for mode in (1, 0, 1, 0):  # the first run also warms up the driver and the file cache
        prefix = os.path.join(tmp, f"bench{mode}")
        _, seconds[mode] = first_iteration(
            refine_bin, ios_star, ref_mrc, prefix, mode, n_classes=1, pad=2, offset_range=5, healpix_order=3, diameter=110
        )
        print(f"RELION_FIRSTITER_CC_OPT={mode}: {seconds[mode]:.1f} s")
    print(f"first iteration {seconds[0] / seconds[1]:.1f}x faster")
    same_results(os.path.join(tmp, "bench0"), os.path.join(tmp, "bench1"), 1, "bench")


def main():
    bin_dir = sys.argv[1]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    if not binary_has_cuda(bin_dir, refine_bin):
        gpu_skip_or_fail("relion_refine was built without CUDA")
    if not has_usable_gpu():
        gpu_skip_or_fail("no GPU visible")
    tmp = tempfile.mkdtemp(prefix="relion_cli_tomo_cc_gpu_")
    try:
        if "--bench" in sys.argv[2:]:
            bench(refine_bin, tmp)
            return
        ios_star, ref_mrc = synthetic_particles(os.path.join(tmp, "data"), box=24, n_particles=18)
        cases = (("one_block", 1, 2, 2, True), ("five_blocks", 2, 1, 5, True), ("few_translations", 1, 2, 1, False))
        for label, n_classes, pad, offset_range, fused in cases:
            prefix = {mode: os.path.join(tmp, f"{label}{mode}") for mode in (0, 1, 2)}
            out = {
                mode: first_iteration(refine_bin, ios_star, ref_mrc, prefix[mode], mode, n_classes, pad, offset_range)[0]
                for mode in (0, 1, 2)
            }
            checked = CHECKED.findall(out[2])
            assert bool(checked) == fused, f"[{label}] self-check lines: {checked}\n{out[2][-2000:]}"
            assert not CHECKED.search(out[0]) and not CHECKED.search(out[1]), f"[{label}] self-check ran unasked"
            if checked:
                print(f"[{label}] self-check: largest relative difference {max(float(d) for _, d in checked):.2e}")
            same_results(prefix[0], prefix[1], n_classes, label)
        print("[tomo_firstiter_cc_gpu] PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
