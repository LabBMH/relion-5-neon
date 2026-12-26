#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI test #8: MPI rank-count invariance (3 vs 5 ranks) and reconstruct_particle_mpi 2->4 resume refusal."""

import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import generate_synthetic_dataset, pearson_cc, read_mrc, write_mrc


def run_cmd(cmd, env, timeout=120):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=timeout)
    if res.returncode != 0:
        raise AssertionError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-2000:]}")
    return res.stdout


def binary_is_fp32_cpu(bin_dir):
    cache_path = os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("DoublePrec_CPU:BOOL="):
                    return line.strip().endswith("=OFF")
    return False


def main():
    bin_dir = sys.argv[1]
    mpiexec = sys.argv[2]
    refine_mpi = os.path.join(bin_dir, "relion_refine_mpi")
    recon_part_mpi = os.path.join(bin_dir, "relion_tomo_reconstruct_particle_mpi")

    env = os.environ.copy()
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    tmp = tempfile.mkdtemp(prefix="relion_cli_mpi_inv_")
    try:
        # 1) Multi-body 3 vs 5 ranks map invariance (P2B-02)
        ref_mrc, part_star, _ = generate_synthetic_dataset(
            bin_dir, tmp, n_particles=40, box=24, angpix=2.0, sym="C1", white_noise=0.35
        )
        # Create 2 disjoint cosine-feathered body masks
        def _feather(x, lo, hi, w=2.0):
            if lo <= x <= hi:
                return 1.0
            d = (lo - x) if x < lo else (x - hi)
            if d >= w:
                return 0.0
            return 0.5 * (1.0 + math.cos(math.pi * d / w))

        m1 = [[[_feather(j, 0.0, 10.0, 2.0) for j in range(24)] for _ in range(24)] for _ in range(24)]
        m2 = [[[_feather(j, 13.0, 23.0, 2.0) for j in range(24)] for _ in range(24)] for _ in range(24)]
        m1_p = os.path.join(tmp, "m1.mrc")
        m2_p = os.path.join(tmp, "m2.mrc")
        write_mrc(m1_p, m1, angpix=2.0)
        write_mrc(m2_p, m2, angpix=2.0)

        # Create consensus optimiser.star via 1-iter auto_refine (--auto_iter_max 1)
        pre_out = os.path.join(tmp, "pre")
        run_cmd([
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
        ], env=env)
        opt_star = f"{pre_out}_it001_optimiser.star"
        assert os.path.isfile(opt_star), f"Missing {opt_star}: {os.listdir(tmp)}"

        bodies_star = os.path.join(tmp, "bodies.star")
        with open(bodies_star, "w") as fh:
            fh.write(
                "data_\nloop_\n"
                "_rlnBodyMaskName #1\n_rlnBodyRotateRelativeTo #2\n"
                "_rlnBodySigmaAngles #3\n_rlnBodySigmaOffset #4\n"
                f"{m1_p} 2 25 2\n"
                f"{m2_p} 1 25 2\n"
            )

        out3 = os.path.join(tmp, "mb3")
        out5 = os.path.join(tmp, "mb5")
        for np_ranks, outp in ((3, out3), (5, out5)):
            run_cmd([
                mpiexec, "-n", str(np_ranks), refine_mpi,
                "--continue", opt_star,
                "--multibody_masks", bodies_star,
                "--solvent_correct_fsc", "--oversampling", "1",
                "--healpix_order", "1", "--auto_local_healpix_order", "1",
                "--offset_range", "2", "--offset_step", "2",
                "--reconstruct_subtracted_bodies",
                "--iter", "2", "--auto_iter_max", "2",
                "--o", outp,
                "--random_seed", "1", "--perturb", "0",
                "--j", "1", "--dont_combine_weights_via_disc", "--no_parallel_disc_io",
                "--verb", "0",
            ], env=env)

        rel_l2_tol = 1e-4 if binary_is_fp32_cpu(bin_dir) else 1e-5
        for body in ("body001", "body002"):
            for half in ("half1", "half2"):
                f3 = f"{out3}_it002_{half}_{body}_unfil.mrc"
                f5 = f"{out5}_it002_{half}_{body}_unfil.mrc"
                assert os.path.isfile(f3) and os.path.isfile(f5), f"Missing {half} {body} maps: {os.listdir(tmp)}"
                _, _, _, v3 = read_mrc(f3)
                _, _, _, v5 = read_mrc(f5)
                cc = pearson_cc(v3, v5)
                num = math.sqrt(sum((a - b) ** 2 for a, b in zip(v3, v5)))
                den = max(1e-12, math.sqrt(sum(a * a for a in v3)))
                rel_l2 = num / den
                print(f"[mpi_rank_inv] {body} {half} 3 vs 5 ranks: CC={cc:.8f} relL2={rel_l2:.3e}")
                assert cc > 0.999999 and rel_l2 < rel_l2_tol, f"P2B-02 regression: {body} {half} 3 vs 5 ranks diverged (CC={cc}, relL2={rel_l2})"

        # 2) Verify P3B-02 reconstruct_particle_mpi refuses 2->4 rank resume AND succeeds on 2->2 resume
        if os.path.isfile(recon_part_mpi):
            tomo_dir = os.path.join(tmp, "syn_tomo")
            os.makedirs(tomo_dir, exist_ok=True)
            w, h, d, tilts = 64, 64, 32, 3
            A = 2.0
            tl = [-30.0, 0.0, 30.0]
            glob_rows = []
            part_rows = []
            for t in range(4):
                name = f"TS_{t+1:02d}"
                td = os.path.join(tomo_dir, name)
                os.makedirs(td, exist_ok=True)
                t_rows = []
                for f in range(tilts):
                    fn = os.path.join(td, f"{name}_{f:03d}.mrc")
                    # Smooth deterministic non-zero 2D tilt image (1 slice)
                    sl = [[1.0 + 0.1 * math.sin(0.2 * (x + y + t + f)) for x in range(w)] for y in range(h)]
                    write_mrc(fn, [sl], angpix=A, is_stack=False)
                    t_rows.append(f"{fn} {f*3.0:.4f} 0.0 {tl[f]:.4f} 0.0 0.0 0.0 15000.0 15000.0 0.0 1.0")
                with open(os.path.join(tomo_dir, f"{name}.star"), "w") as sf:
                    cols = [
                        "rlnMicrographName", "rlnMicrographPreExposure", "rlnTomoXTilt", "rlnTomoYTilt",
                        "rlnTomoZRot", "rlnTomoXShiftAngst", "rlnTomoYShiftAngst", "rlnDefocusU",
                        "rlnDefocusV", "rlnDefocusAngle", "rlnCtfScalefactor",
                    ]
                    sf.write(f"\ndata_{name}\n\nloop_\n" + "".join(f"_{c} #{i+1}\n" for i, c in enumerate(cols)))
                    sf.write("\n".join(t_rows) + "\n")
                glob_rows.append(
                    f"{name} {os.path.join(tomo_dir, name + '.star')} 300.0 2.7 0.1 {A} {A} -1 optics{t+1} 3.0 {w} {h} {d}"
                )
                for q in range(4):
                    px = (-6.0 + 4.0 * q) * A
                    py = (-4.0 + 3.0 * q) * A
                    pz = 0.0
                    part_rows.append(
                        f"{name} {name}/{q+1} {px:.4f} {py:.4f} {pz:.4f} {q*45.0:.4f} {30.0+q*20.0:.4f} {q*30.0:.4f} 0 0 0 {t+1} {q%2+1}"
                    )
            with open(os.path.join(tomo_dir, "tomograms.star"), "w") as sf:
                cols = [
                    "rlnTomoName", "rlnTomoTiltSeriesStarFile", "rlnVoltage", "rlnSphericalAberration",
                    "rlnAmplitudeContrast", "rlnMicrographOriginalPixelSize", "rlnTomoTiltSeriesPixelSize",
                    "rlnTomoHand", "rlnOpticsGroupName", "rlnTomoImportFractionalDose",
                    "rlnTomoSizeX", "rlnTomoSizeY", "rlnTomoSizeZ",
                ]
                sf.write("\ndata_global\n\nloop_\n" + "".join(f"_{c} #{i+1}\n" for i, c in enumerate(cols)))
                sf.write("\n".join(glob_rows) + "\n")
            with open(os.path.join(tomo_dir, "particles.star"), "w") as sf:
                ocols = ["rlnOpticsGroup", "rlnOpticsGroupName", "rlnSphericalAberration", "rlnVoltage", "rlnAmplitudeContrast", "rlnTomoTiltSeriesPixelSize"]
                sf.write("\ndata_optics\n\nloop_\n" + "".join(f"_{c} #{i+1}\n" for i, c in enumerate(ocols)))
                for t in range(4):
                    sf.write(f"{t+1} optics{t+1} 2.7 300.0 0.1 {A}\n")
                pcols = [
                    "rlnTomoName", "rlnTomoParticleName", "rlnCenteredCoordinateXAngst",
                    "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst",
                    "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                    "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst",
                    "rlnOpticsGroup", "rlnRandomSubset",
                ]
                sf.write("\n\ndata_particles\n\nloop_\n" + "".join(f"_{c} #{i+1}\n" for i, c in enumerate(pcols)))
                sf.write("\n".join(part_rows) + "\n")
            opt_set = os.path.join(tomo_dir, "optimisation_set.star")
            with open(opt_set, "w") as sf:
                sf.write(f"\ndata_\n\n_rlnTomoParticlesFile {tomo_dir}/particles.star\n_rlnTomoTomogramsFile {tomo_dir}/tomograms.star\n")

            rp_env = env.copy()
            rp_env["RELION_TOMO_MPI_BALANCE"] = "0"

            # Clean 2-rank reference
            rp_ref = os.path.join(tmp, "rp_ref")
            os.makedirs(rp_ref, exist_ok=True)
            run_cmd([
                mpiexec, "-n", "2", recon_part_mpi,
                "--i", opt_set, "--o", rp_ref + "/",
                "--b", "16", "--crop", "16", "--bin", "1", "--j", "1", "--j_out", "1", "--j_in", "1",
            ], env=rp_env)

            # Break TS_04 tilt 0 so 2-rank run checkpoints TS_01/TS_02 then aborts
            bad_dir = os.path.join(tmp, "rp_bad")
            os.makedirs(bad_dir, exist_ok=True)
            with open(os.path.join(tomo_dir, "TS_04.star")) as f:
                ts4_txt = f.read()
            with open(os.path.join(bad_dir, "TS_04.star"), "w") as f:
                f.write(ts4_txt.replace("TS_04_000.mrc", "TS_04_000_MISSING.mrc"))
            with open(os.path.join(tomo_dir, "tomograms.star")) as f:
                tg_txt = f.read()
            with open(os.path.join(bad_dir, "tomograms.star"), "w") as f:
                f.write(tg_txt.replace(os.path.join(tomo_dir, "TS_04.star"), os.path.join(bad_dir, "TS_04.star")))
            bad_opt = os.path.join(bad_dir, "optimisation_set.star")
            with open(bad_opt, "w") as f:
                f.write(f"\ndata_\n\n_rlnTomoParticlesFile {tomo_dir}/particles.star\n_rlnTomoTomogramsFile {bad_dir}/tomograms.star\n")

            rp_res = os.path.join(tmp, "rp_res")
            os.makedirs(rp_res, exist_ok=True)
            r_fail = subprocess.run([
                mpiexec, "-n", "2", recon_part_mpi,
                "--i", bad_opt, "--o", rp_res + "/",
                "--b", "16", "--crop", "16", "--bin", "1", "--j", "1", "--j_out", "1", "--j_in", "1",
                "--only_do_unfinished",
            ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=rp_env, timeout=60)
            assert r_fail.returncode != 0, "Expected broken TS_04 run to abort after checkpointing"

            # Resume with 4 ranks MUST refuse with checkpoint metadata mismatch error!
            r_mismatch = subprocess.run([
                mpiexec, "-n", "4", recon_part_mpi,
                "--i", opt_set, "--o", rp_res + "/",
                "--b", "16", "--crop", "16", "--bin", "1", "--j", "1", "--j_out", "1", "--j_in", "1",
                "--only_do_unfinished",
            ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=rp_env, timeout=60)
            assert r_mismatch.returncode != 0, f"P3B-02 regression: 2->4 rank resume silently succeeded!\n{r_mismatch.stdout[-1000:]}"
            assert ("mpi_size" in r_mismatch.stdout or "MPI rank" in r_mismatch.stdout or "checkpoint" in r_mismatch.stdout), (
                f"Expected checkpoint mismatch diagnostic, got:\n{r_mismatch.stdout[-1000:]}"
            )

            # Resume with matching 2 ranks MUST succeed and match clean ref!
            run_cmd([
                mpiexec, "-n", "2", recon_part_mpi,
                "--i", opt_set, "--o", rp_res + "/",
                "--b", "16", "--crop", "16", "--bin", "1", "--j", "1", "--j_out", "1", "--j_in", "1",
                "--only_do_unfinished",
            ], env=rp_env)
            _, _, _, m_ref = read_mrc(os.path.join(rp_ref, "merged.mrc"))
            _, _, _, m_res = read_mrc(os.path.join(rp_res, "merged.mrc"))
            r_num = math.sqrt(sum((a - b) ** 2 for a, b in zip(m_ref, m_res)))
            r_den = max(1e-12, math.sqrt(sum(a * a for a in m_ref)))
            rp_err = r_num / r_den
            print(f"[mpi_rank_inv] P3B-02 2->4 refused (rc={r_mismatch.returncode}), 2->2 resume relL2={rp_err:.3e} PASS")
            assert rp_err < 1e-6, f"P3B-02 2->2 resume diverged: relL2={rp_err}"

        # 3) Verify MPI --auto_scratch last-man-out flock leaves 0 leaked scratch dirs across 5 trials
        auto_root = os.path.join(tmp, "auto_scratch_root")
        os.makedirs(auto_root, exist_ok=True)
        as_env = env.copy()
        as_env["RELION_AUTO_SCRATCH_ROOT"] = auto_root
        for trial in range(5):
            as_out = os.path.join(tmp, f"as_t{trial}")
            out_as = run_cmd([
                mpiexec, "-n", "3", refine_mpi,
                "--i", part_star, "--ref", ref_mrc, "--o", as_out,
                "--sym", "C1", "--K", "1", "--iter", "1", "--skip_align",
                "--particle_diameter", "40", "--angpix", "2.0",
                "--dont_check_norm", "--flatten_solvent", "--zero_mask",
                "--random_seed", "1", "--j", "1",
                "--dont_combine_weights_via_disc", "--auto_scratch", "--verb", "0",
            ], env=as_env)
            assert "Auto-scratch enabled" in out_as, f"MPI --auto_scratch did not activate on trial {trial}:\n{out_as[-1000:]}"
            leftovers = [x for x in os.listdir(auto_root) if x.startswith("relion_auto_")]
            assert not leftovers, f"MPI --auto_scratch leaked scratch dirs on trial {trial}: {leftovers}"
        print("[mpi_rank_inv] MPI --auto_scratch 5/5 trials zero-leak PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
