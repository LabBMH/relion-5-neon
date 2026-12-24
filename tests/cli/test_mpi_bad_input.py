#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI test #7: Every MPI binary given broken input must exit non-zero cleanly without hanging."""

import os
import shutil
import subprocess
import sys
import tempfile


def main():
    bin_dir = sys.argv[1]
    mpiexec = sys.argv[2]
    tmp = tempfile.mkdtemp(prefix="relion_cli_mpi_bad_")
    missing = os.path.join(tmp, "nonexistent_input.star")
    out_dir = os.path.join(tmp, "out")
    os.makedirs(out_dir, exist_ok=True)

    # (binary_name, extra_args)
    targets = [
        ("relion_refine_mpi", ["--i", missing, "--o", os.path.join(out_dir, "ref")]),
        ("relion_preprocess_mpi", ["--i", missing, "--extract", "--part_dir", out_dir, "--extract_size", "32"]),
        ("relion_particle_subtract_mpi", ["--i", missing, "--o", out_dir]),
        ("relion_reconstruct_mpi", ["--i", missing, "--o", os.path.join(out_dir, "rec.mrc")]),
        ("relion_run_motioncorr_mpi", ["--i", missing, "--o", out_dir, "--use_own"]),
        ("relion_run_ctffind_mpi", ["--i", missing, "--o", out_dir]),
        ("relion_autopick_mpi", ["--i", missing, "--odir", out_dir, "--LoG"]),
        ("relion_ctf_refine_mpi", ["--i", missing, "--o", out_dir]),
        ("relion_motion_refine_mpi", ["--i", missing, "--o", out_dir]),
        ("relion_tomo_reconstruct_particle_mpi", ["--i", missing, "--o", out_dir]),
        ("relion_tomo_subtomo_mpi", ["--i", missing, "--o", out_dir]),
        ("relion_tomo_reconstruct_tomogram_mpi", ["--t", missing, "--o", out_dir]),
        ("relion_flex_analyse_mpi", ["--data", missing, "--o", os.path.join(out_dir, "flex")]),
    ]

    env = os.environ.copy()
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    tested = 0
    try:
        for bname, args in targets:
            bpath = os.path.join(bin_dir, bname)
            if not os.path.isfile(bpath):
                continue
            cmd = [mpiexec, "-n", "2", bpath] + args
            try:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=25)
            except subprocess.TimeoutExpired:
                raise AssertionError(f"MPI HANG detected in {bname} on missing input!")
            print(f"[mpi_bad_input] {bname}: rc={res.returncode}")
            assert res.returncode != 0, f"{bname} exited 0 on missing input!"
            tested += 1
        assert tested >= 8, f"Too few MPI binaries found in {bin_dir}: {tested}"
        print(f"[mpi_bad_input] PASS ({tested} MPI binaries exited cleanly without hanging)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
