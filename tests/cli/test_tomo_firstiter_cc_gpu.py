#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI CUDA parity test for the first iteration's correlation search on 2D tilt stacks (RELION_FIRSTITER_CC_OPT).

Runs one --firstiter_cc iteration of a global search on synthetic tilt stacks with RELION_FIRSTITER_CC_OPT=0, 1 and 2:
- 33 translations (one block of the kernel) with --pad 2 and one class,
- 257 translations (3 blocks, the last one partly filled) with --sym C3 (168 orientations, 168 % 16 == 8 tail),
- 515 translations (five blocks) with --pad 1 and two distinct references (refs.star, do_generate_seeds=false),
- 7 translations, which stay with the original kernel, plus RELION_STOCK_PARITY=1 override verification.

With the switch at 2 every score of both kernels is compared inside relion_refine, which ends with an error if they
differ. Here the poses, classes and maps of the runs with 0 and 1 are compared.

    test_tomo_firstiter_cc_gpu.py <bin dir> [--bench]

--bench times the first iteration with 0 and 1 on larger images and a finer search instead.
"""

import math
import os
import re
import shutil
import sys
import tempfile
import time

from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import binary_has_cuda, gpu_skip_or_fail, has_usable_gpu, parse_star_table, pearson_cc, read_mrc, write_mrc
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


def make_two_class_refs(work_dir, ref_mrc):
    """Build a 2-class refs.star with distinct 3D structures so do_generate_seeds=false and both classes score."""
    nx, ny, nz, vals = read_mrc(ref_mrc)
    ref2 = os.path.join(work_dir, "ref_class2.mrc")
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    vol = []
    for z in range(nz):
        sl = []
        for y in range(ny):
            row = []
            for x in range(nx):
                # Distinct asymmetric two-lobe volume at different coordinates from ref_mrc
                r1 = ((x - cx - 4.0) ** 2 + (y - cy + 3.0) ** 2 + (z - cz - 2.0) ** 2) / 10.0
                r2 = ((x - cx + 3.0) ** 2 + (y - cy - 4.0) ** 2 + (z - cz + 3.0) ** 2) / 7.0
                row.append(math.exp(-r1) + 0.6 * math.exp(-r2))
            sl.append(row)
        vol.append(sl)
    write_mrc(ref2, vol, angpix=2.0)
    refs_star = os.path.join(work_dir, "refs_2class.star")
    with open(refs_star, "w") as fh:
        fh.write("data_model_classes\n\nloop_\n_rlnReferenceImage #1\n")
        fh.write(f"{ref_mrc}\n{ref2}\n")
    return refs_star


def first_iteration(refine_bin, ios_star, ref_path, prefix, mode, n_classes, pad, offset_range,
                    healpix_order=1, diameter=40, sym="C1", extra_env=None):
    cmd = [
        refine_bin, "--ios", ios_star, "--ref", ref_path, "--o", prefix,
        "--K", str(n_classes), "--sym", sym, "--iter", "1", "--firstiter_cc",
        "--healpix_order", str(healpix_order), "--oversampling", "1",
        "--offset_range", str(offset_range), "--offset_step", "1",
        "--particle_diameter", str(diameter), "--ctf", "--pad", str(pad), "--zero_mask", "--flatten_solvent",
        "--norm", "--scale", "--dont_check_norm", "--j", "2", "--pool", "8", "--dont_combine_weights_via_disc",
        "--preread_images", "--random_seed", "42", "--gpu", "0",
    ]
    env = {"RELION_FIRSTITER_CC_OPT": str(mode)}
    if extra_env:
        env.update(extra_env)
    t0 = time.time()
    out = run_cmd(cmd, env_extra=env)
    return out, time.time() - t0


def _pose_diff(col, a, b):
    va, vb = float(a[col]), float(b[col])
    if not (math.isfinite(va) and math.isfinite(vb)):
        return float("inf")
    if col in ("_rlnAngleRot", "_rlnAnglePsi"):
        d = abs(va - vb) % 360.0
        return min(d, 360.0 - d)
    return abs(va - vb)


def same_results(off, on, n_classes, label):
    _, rows_off = parse_star_table(f"{off}_it001_data.star", "data_particles")
    _, rows_on = parse_star_table(f"{on}_it001_data.star", "data_particles")
    assert len(rows_off) == len(rows_on) > 0, f"[{label}] particle tables differ in length"
    moved = [
        i for i, (a, b) in enumerate(zip(rows_off, rows_on)) if any(_pose_diff(c, a, b) > 1e-4 for c in POSE)
    ]
    # Two poses can score the same to within the rounding of a sum, so one particle may go either way
    assert len(moved) <= 1, f"[{label}] {len(moved)} of {len(rows_on)} particles have another pose or class: {moved}"
    ccs = []
    for k in range(1, n_classes + 1):
        a = read_mrc(f"{off}_it001_class{k:03d}.mrc")[3]
        b = read_mrc(f"{on}_it001_class{k:03d}.mrc")[3]
        assert all(math.isfinite(x) for x in a) and all(math.isfinite(x) for x in b), f"[{label}] non-finite map voxel"
        ccs.append(pearson_cc(a, b))
    print(f"[{label}] {len(rows_on) - len(moved)} of {len(rows_on)} poses the same, map CC {min(ccs):.8f}")
    cc_thresh = 0.99999 if not moved else 0.95
    assert min(ccs) > cc_thresh, f"[{label}] maps differ: CC {ccs}"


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
        refs_2class = make_two_class_refs(os.path.join(tmp, "data"), ref_mrc)
        cases = (
            ("one_block", ref_mrc, 1, 2, 2, "C1", True),
            ("partial_block_tail_orient", ref_mrc, 1, 2, 4, "C3", True),
            ("five_blocks_2class", refs_2class, 2, 1, 5, "C1", True),
            ("few_translations", ref_mrc, 1, 2, 1, "C1", False),
        )
        for label, ref_path, n_classes, pad, offset_range, sym, fused in cases:
            prefix = {mode: os.path.join(tmp, f"{label}{mode}") for mode in (0, 1, 2)}
            out = {
                mode: first_iteration(
                    refine_bin, ios_star, ref_path, prefix[mode], mode, n_classes, pad, offset_range, sym=sym
                )[0]
                for mode in (0, 1, 2)
            }
            checked = CHECKED.findall(out[2])
            assert bool(checked) == fused, f"[{label}] self-check lines: {checked}\n{out[2][-2000:]}"
            assert not CHECKED.search(out[0]) and not CHECKED.search(out[1]), f"[{label}] self-check ran unasked"
            if label == "partial_block_tail_orient":
                n_scores = int(checked[0][0])
                assert n_scores % 257 == 0 and (n_scores // 257) % 16 != 0, (
                    f"[{label}] expected non-multiple-of-16 orientations with 257 translations, got n_scores={n_scores}"
                )
            if checked:
                print(f"[{label}] self-check: largest relative difference {max(float(d) for _, d in checked):.2e}")
            same_results(prefix[0], prefix[1], n_classes, label)
        # Verify RELION_STOCK_PARITY=1 disables fused CC search even when RELION_FIRSTITER_CC_OPT=2
        out_sp, _ = first_iteration(
            refine_bin, ios_star, ref_mrc, os.path.join(tmp, "stock_parity"), 2, 1, 2, 2,
            extra_env={"RELION_STOCK_PARITY": "1"},
        )
        assert not CHECKED.search(out_sp), "RELION_STOCK_PARITY=1 failed to disable RELION_FIRSTITER_CC_OPT=2"
        same_results(os.path.join(tmp, "one_block0"), os.path.join(tmp, "stock_parity"), 1, "stock_parity")
        print("[tomo_firstiter_cc_gpu] PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
