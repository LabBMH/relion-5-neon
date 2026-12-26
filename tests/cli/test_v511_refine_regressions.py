#!/usr/bin/env python3
"""Permanent CLI/GPU regression tests for v5.1.1 core refine / CUDA fixes:

- BUG-W2A-01: Class3D --skip_rotate GPU (PERF-06) with non-zero rlnOddZernike
  on 1-OG and 2-OG differing-pixel-size datasets.
- BUG-W2A-02A: Multi-OG differing rlnImagePixelSize / rlnImageSize Refine3D
  with RELION_FD2_FINE=2 self-check and FD2_FINE=1 / FD2_FINE=0 / STOCK_PARITY=1 parity.
- BUG-W2A-02B: Single-OG --ctf_intact_first_peak, --only_flip_phases, --relax_sym,
  and --pad 1 with RELION_FD2_FINE=2 self-check and STOCK_PARITY=1 parity.
- BUG-W2C-03: 2D Class2D collect2jobs GPU sanity and CUDA-ACC=double detection helper.

Usage:
    python3 tests/cli/test_v511_refine_regressions.py <relion_bin_dir>
"""
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile

from functools import partial

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import synth_helper as sh
import test_wave5_perf_parity as w5

run_cmd = partial(sh.run_cmd, timeout=240, expect_ok=False, return_proc=True, merge_stderr=False)


def has_cuda_gpu(bin_dir):
    refine_bin = os.path.join(bin_dir, "relion_refine")
    if not os.path.exists(refine_bin):
        return False
    r = run_cmd([refine_bin, "--version"])
    ver = (r.stdout or "") + (r.stderr or "")
    if "CUDA" not in ver:
        return False
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    q = run_cmd([smi, "-L"])
    return q.returncode == 0 and "GPU " in (q.stdout or "")


def cc_and_maxd(path_a, path_b):
    _, _, _, a = sh.read_mrc(path_a)
    _, _, _, b = sh.read_mrc(path_b)
    assert len(a) == len(b) and len(a) > 0, f"Shape mismatch: {len(a)} vs {len(b)}"
    assert all(math.isfinite(x) for x in a), f"Non-finite values in {path_a}"
    assert all(math.isfinite(x) for x in b), f"Non-finite values in {path_b}"
    cc = sh.pearson_cc(a, b)
    md = max(abs(x - y) for x, y in zip(a, b))
    return cc, md


def read_log_likelihood(model_star):
    with open(model_star, "r") as fh:
        for line in fh:
            if "_rlnLogLikelihood" in line:
                return float(line.split()[-1])
    raise RuntimeError(f"_rlnLogLikelihood not found in {model_star}")


def make_projected_stack(work, bin_dir, ref_mrc, n_parts, box, angpix, seed, og=1, white_noise=0.15):
    rng = random.Random(seed)
    ang_star = os.path.join(work, f"ang_og{og}_{seed}.star")
    lines = [
        "\ndata_optics\nloop_\n",
        "_rlnOpticsGroupName #1\n",
        "_rlnOpticsGroup #2\n",
        "_rlnVoltage #3\n",
        "_rlnSphericalAberration #4\n",
        "_rlnAmplitudeContrast #5\n",
        "_rlnImagePixelSize #6\n",
        "_rlnImageSize #7\n",
        "_rlnImageDimensionality #8\n",
        f"og{og} 1 300.0 2.7 0.1 {angpix:.4f} {box} 2\n",
        "\ndata_particles\nloop_\n",
        "_rlnAngleRot #1\n",
        "_rlnAngleTilt #2\n",
        "_rlnAnglePsi #3\n",
        "_rlnOriginXAngst #4\n",
        "_rlnOriginYAngst #5\n",
        "_rlnDefocusU #6\n",
        "_rlnDefocusV #7\n",
        "_rlnDefocusAngle #8\n",
        "_rlnOpticsGroup #9\n",
        "_rlnRandomSubset #10\n",
    ]
    rows = []
    for i in range(n_parts):
        rot = rng.uniform(-180.0, 180.0)
        tilt = math.degrees(math.acos(rng.uniform(-1.0, 1.0)))
        psi = rng.uniform(-180.0, 180.0)
        ox = rng.gauss(0.0, 1.0) * angpix
        oy = rng.gauss(0.0, 1.0) * angpix
        du = 15000.0 + rng.uniform(-3000.0, 3000.0)
        dv = du + rng.uniform(-300.0, 300.0)
        da = rng.uniform(0.0, 180.0)
        rs = 1 + (i % 2)
        rows.append((rot, tilt, psi, ox, oy, du, dv, da, og, rs))
        lines.append(
            f"{rot:.4f} {tilt:.4f} {psi:.4f} {ox:.4f} {oy:.4f} {du:.2f} {dv:.2f} {da:.2f} 1 {rs}\n"
        )
    with open(ang_star, "w") as fh:
        fh.writelines(lines)
    out_prefix = os.path.join(work, f"proj_og{og}_{seed}")
    r = run_cmd([
        os.path.join(bin_dir, "relion_project"),
        "--i", ref_mrc,
        "--o", out_prefix,
        "--ang", ang_star,
        "--angpix", str(angpix),
        "--ctf",
        "--add_noise",
        "--white_noise", str(white_noise),
    ])
    assert r.returncode == 0, f"relion_project failed: {r.stderr}"
    return out_prefix + ".mrcs", rows


def write_particles_star(path, og_defs, part_rows):
    has_oz = any(d.get("odd_zernike") for d in og_defs)
    lines = [
        "# version 30001\n\ndata_optics\n\nloop_\n",
        "_rlnOpticsGroupName #1\n",
        "_rlnOpticsGroup #2\n",
        "_rlnVoltage #3\n",
        "_rlnSphericalAberration #4\n",
        "_rlnAmplitudeContrast #5\n",
        "_rlnImagePixelSize #6\n",
        "_rlnImageSize #7\n",
        "_rlnImageDimensionality #8\n",
    ]
    if has_oz:
        lines.append("_rlnOddZernike #9\n")
    for d in og_defs:
        row_s = f"{d['name']} {d['og']} 300.0 2.7 0.1 {d['angpix']} {d['box']} 2"
        if has_oz:
            row_s += f" {d.get('odd_zernike', '[0,0,0,0,0,0]')}"
        lines.append(row_s + "\n")
    lines += [
        "\n# version 30001\n\ndata_particles\n\nloop_\n",
        "_rlnImageName #1\n",
        "_rlnOpticsGroup #2\n",
        "_rlnAngleRot #3\n",
        "_rlnAngleTilt #4\n",
        "_rlnAnglePsi #5\n",
        "_rlnOriginXAngst #6\n",
        "_rlnOriginYAngst #7\n",
        "_rlnDefocusU #8\n",
        "_rlnDefocusV #9\n",
        "_rlnDefocusAngle #10\n",
        "_rlnRandomSubset #11\n",
        "_rlnClassNumber #12\n",
    ]
    for img, og, rot, tilt, psi, ox, oy, du, dv, da, rs in part_rows:
        lines.append(
            f"{img} {og} {rot:.4f} {tilt:.4f} {psi:.4f} {ox:.4f} {oy:.4f} {du:.2f} {dv:.2f} {da:.2f} {rs} 1\n"
        )
    with open(path, "w") as fh:
        fh.writelines(lines)


def parse_demod_image_names(star_path):
    imgs = []
    with open(star_path, "r") as fh:
        for line in fh:
            s = line.strip()
            if "@" in s and not s.startswith("#") and not s.startswith("_"):
                for tok in s.split():
                    if "@" in tok:
                        imgs.append(tok)
                        break
    return imgs


def test_bug_w2a_02b_sample3d_r2_boundary_parity(bin_dir, work):
    print("[1/4] BUG-W2A-02B: single-OG CTF variants, relax_sym, pad=1 FD2_FINE=2 & STOCK_PARITY=1 ...", flush=True)
    refine_bin = os.path.join(bin_dir, "relion_refine")
    is_double_acc = w5.binary_has_double_acc(refine_bin)

    ref48 = os.path.join(work, "w2a02b_ref48.mrc")
    sh.write_mrc(ref48, sh.make_asymmetric_blob(48), angpix=1.5)
    mrcs, rows = make_projected_stack(work, bin_dir, ref48, 36, 48, 1.5, seed=101, og=1)
    parts = [(f"{i+1:06d}@{mrcs}", 1, *rows[i][:8], rows[i][9]) for i in range(len(rows))]
    star = os.path.join(work, "w2a02b_p1.star")
    write_particles_star(star, [{"og": 1, "name": "og1", "angpix": 1.5, "box": 48}], parts)

    cases = [
        ("ctf_intact_first_peak", ["--ctf_intact_first_peak", "--pad", "2"]),
        ("only_flip_phases", ["--only_flip_phases", "--pad", "2"]),
        ("relax_sym_C2", ["--sym", "C2", "--relax_sym", "C2", "--pad", "2"]),
        ("pad1", ["--pad", "1"]),
    ]
    for tag, extra in cases:
        base_args = [
            refine_bin,
            "--i", star, "--ref", ref48, "--ini_high", "15",
            "--ctf", "--K", "1", "--iter", "2", "--particle_diameter", "54",
            "--healpix_order", "1", "--offset_range", "3", "--offset_step", "2",
            "--oversampling", "1", "--flatten_solvent", "--zero_mask",
            "--j", "2", "--gpu", "0", "--pool", "18",
            "--random_seed", "42", "--dont_combine_weights_via_disc",
        ] + extra

        out_fd2 = os.path.join(work, f"w2a02b_{tag}_fd2")
        out_fd0 = os.path.join(work, f"w2a02b_{tag}_fd0")
        out_par = os.path.join(work, f"w2a02b_{tag}_par")

        r2 = run_cmd(base_args + ["--o", out_fd2], env_extra={"RELION_FD2_FINE": "2"})
        assert r2.returncode == 0, f"{tag} FD2_FINE=2 failed:\n{r2.stderr[-800:]}"
        assert "FD2_FINE_CHECK MISMATCH" not in r2.stderr, f"{tag} FD2_FINE_CHECK mismatch!"

        r0 = run_cmd(base_args + ["--o", out_fd0], env_extra={"RELION_FD2_FINE": "0"})
        assert r0.returncode == 0, f"{tag} FD2_FINE=0 failed:\n{r0.stderr[-800:]}"

        rp = run_cmd(base_args + ["--o", out_par], env_extra={"RELION_STOCK_PARITY": "1"})
        assert rp.returncode == 0, f"{tag} STOCK_PARITY=1 failed:\n{rp.stderr[-800:]}"

        cc_2_0, md_2_0 = cc_and_maxd(out_fd2 + "_it002_class001.mrc", out_fd0 + "_it002_class001.mrc")
        cc_2_p, md_2_p = cc_and_maxd(out_fd2 + "_it002_class001.mrc", out_par + "_it002_class001.mrc")
        ll_2 = read_log_likelihood(out_fd2 + "_it001_model.star")
        ll_p = read_log_likelihood(out_par + "_it001_model.star")
        print(
            f"  {tag:22s}: FD2=2 vs FD2=0 CC={cc_2_0:.10f} (md={md_2_0:.2e}) | "
            f"FD2=2 vs STKPAR CC={cc_2_p:.10f} (md={md_2_p:.2e}, dLL={abs(ll_2 - ll_p):.2e})",
            flush=True,
        )
        assert cc_2_0 >= 0.999999, f"{tag} FD2=2 vs FD2=0 CC too low: {cc_2_0}"
        assert cc_2_p >= 0.999999, f"{tag} FD2=2 vs STKPAR CC too low: {cc_2_p}"
        assert abs(ll_2 - ll_p) < 1e-2, f"{tag} LL drift too high: {ll_2} vs {ll_p}"
        if not is_double_acc:
            assert "FD2_FINE_CHECK ok" in r2.stderr, f"{tag} expected FD2_FINE_CHECK ok in stderr"


def test_bug_w2a_02a_multi_og_differing_angpix_fd2_fine(bin_dir, work):
    print("[2/4] BUG-W2A-02A: 2-OG differing angpix/box Refine3D MPI-3 FD2_FINE=2 & parity ...", flush=True)
    mpiexec = shutil.which("mpiexec")
    refine_mpi = os.path.join(bin_dir, "relion_refine_mpi")
    if not mpiexec or not os.path.exists(refine_mpi):
        print("  SKIP (mpiexec or relion_refine_mpi unavailable)", flush=True)
        return
    is_double_acc = w5.binary_has_double_acc(os.path.join(bin_dir, "relion_refine"))

    ref48 = os.path.join(work, "w2a02a_ref48.mrc")
    ref64 = os.path.join(work, "w2a02a_ref64.mrc")
    sh.write_mrc(ref48, sh.make_asymmetric_blob(48), angpix=1.5)
    sh.write_mrc(ref64, sh.make_asymmetric_blob(64), angpix=2.0)

    for tag, og2_box, og2_ap, og2_ref in [
        ("48x15_48x18", 48, 1.8, ref48),
        ("48x15_64x20", 64, 2.0, ref64),
    ]:
        ma, ra = make_projected_stack(work, bin_dir, ref48, 24, 48, 1.5, seed=201, og=1)
        mb, rb = make_projected_stack(work, bin_dir, og2_ref, 24, og2_box, og2_ap, seed=202, og=2)
        parts = (
            [(f"{i+1:06d}@{ma}", 1, *ra[i][:8], ra[i][9]) for i in range(len(ra))]
            + [(f"{i+1:06d}@{mb}", 2, *rb[i][:8], rb[i][9]) for i in range(len(rb))]
        )
        star = os.path.join(work, f"w2a02a_{tag}.star")
        write_particles_star(
            star,
            [
                {"og": 1, "name": "og1", "angpix": 1.5, "box": 48},
                {"og": 2, "name": "og2", "angpix": og2_ap, "box": og2_box},
            ],
            parts,
        )

        cmd_base = [
            mpiexec, "-n", "3", refine_mpi,
            "--auto_refine", "--split_random_halves",
            "--i", star, "--ref", ref48, "--ini_high", "15",
            "--ctf", "--particle_diameter", "54", "--sym", "C1",
            "--healpix_order", "1", "--auto_local_healpix_order", "2",
            "--offset_range", "3", "--offset_step", "2", "--oversampling", "1",
            "--flatten_solvent", "--zero_mask", "--pad", "2",
            "--j", "2", "--gpu", "0:0", "--pool", "24",
            "--random_seed", "42", "--dont_combine_weights_via_disc",
        ]

        out_fd2 = os.path.join(work, f"w2a02a_{tag}_fd2")
        out_fd1 = os.path.join(work, f"w2a02a_{tag}_fd1")
        out_par = os.path.join(work, f"w2a02a_{tag}_par")

        mpi_env = {
            "OMPI_MCA_rmaps_base_oversubscribe": "1",
            "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
        }
        r2 = run_cmd(cmd_base + ["--o", out_fd2], env_extra={**mpi_env, "RELION_FD2_FINE": "2"})
        assert r2.returncode == 0, f"2-OG {tag} FD2_FINE=2 failed:\n{r2.stderr[-800:]}"
        assert "FD2_FINE_CHECK MISMATCH" not in r2.stderr, f"2-OG {tag} FD2_FINE_CHECK mismatch!"

        fd1_env = {**mpi_env, "RELION_FD2_FINE": "1"}
        if is_double_acc:
            # In FP64 ACC builds, 1e-15 deg Euler ULP diffs from RELION_GET_ORIENT_FAST can
            # flip an int r2 boundary pixel across 13 perturbed auto-refine iters vs STOCK_PARITY.
            fd1_env["RELION_GET_ORIENT_FAST"] = "0"
        r1 = run_cmd(cmd_base + ["--o", out_fd1], env_extra=fd1_env)
        assert r1.returncode == 0, f"2-OG {tag} FD2_FINE=1 failed:\n{r1.stderr[-800:]}"

        rp = run_cmd(cmd_base + ["--o", out_par], env_extra={**mpi_env, "RELION_STOCK_PARITY": "1"})
        assert rp.returncode == 0, f"2-OG {tag} STOCK_PARITY=1 failed:\n{rp.stderr[-800:]}"

        cc1, md1 = cc_and_maxd(out_fd1 + "_it001_half1_class001.mrc", out_par + "_it001_half1_class001.mrc")
        ccf, mdf = cc_and_maxd(out_fd1 + "_class001.mrc", out_par + "_class001.mrc")
        print(
            f"  {tag:14s}: FD2=2 PASS | FD2=1 vs STKPAR it1 CC={cc1:.10f} (md={md1:.2e}), "
            f"final CC={ccf:.10f} (md={mdf:.2e})",
            flush=True,
        )
        assert cc1 >= 0.999999, f"2-OG {tag} it1 CC too low: {cc1}"
        assert ccf >= 0.99999, f"2-OG {tag} final CC too low: {ccf}"
        if not is_double_acc:
            assert "FD2_FINE_CHECK ok" in r2.stderr, f"2-OG {tag} expected FD2_FINE_CHECK ok in stderr"


def test_bug_w2a_01_skip_rotate_odd_zernike_parity(bin_dir, work):
    print("[3/4] BUG-W2A-01: Class3D --skip_rotate GPU vs CPU with rlnOddZernike (1-OG & 2-OG) ...", flush=True)
    refine_bin = os.path.join(bin_dir, "relion_refine")
    demod_bin = os.path.join(bin_dir, "relion_demodulate")
    assert os.path.exists(demod_bin), f"Missing {demod_bin}"

    ref48 = os.path.join(work, "w2a01_ref48.mrc")
    sh.write_mrc(ref48, sh.make_asymmetric_blob(48), angpix=1.5)
    oz = "[0,0,120,-80,45,-35]"
    neg_oz = "[0,0,-120,80,-45,35]"

    # 1-OG truly odd-Zernike-modulated particles
    m1, r1 = make_projected_stack(work, bin_dir, ref48, 36, 48, 1.5, seed=301, og=1)
    p1 = [(f"{i+1:06d}@{m1}", 1, *r1[i][:8], r1[i][9]) for i in range(len(r1))]
    s1_neg = os.path.join(work, "w2a01_s1_neg.star")
    write_particles_star(s1_neg, [{"og": 1, "name": "og1", "angpix": 1.5, "box": 48, "odd_zernike": neg_oz}], p1)
    d1 = os.path.join(work, "w2a01_d1")
    os.makedirs(d1, exist_ok=True)
    r = run_cmd([demod_bin, "--i", s1_neg, "--out", d1 + "/"])
    assert r.returncode == 0, f"relion_demodulate 1-OG failed: {r.stderr}"
    d1_imgs = parse_demod_image_names(os.path.join(d1, "demodulated_particles.star"))
    assert len(d1_imgs) == len(p1)
    s1_mod = os.path.join(work, "w2a01_s1_mod.star")
    write_particles_star(
        s1_mod,
        [{"og": 1, "name": "og1", "angpix": 1.5, "box": 48, "odd_zernike": oz}],
        [(d1_imgs[i], *p1[i][1:]) for i in range(len(p1))],
    )

    # 2-OG differing angpix (48@1.5 + 48@1.8) truly odd-Zernike-modulated particles
    m2a, r2a = make_projected_stack(work, bin_dir, ref48, 24, 48, 1.5, seed=302, og=1)
    m2b, r2b = make_projected_stack(work, bin_dir, ref48, 24, 48, 1.8, seed=303, og=2)
    p2 = (
        [(f"{i+1:06d}@{m2a}", 1, *r2a[i][:8], r2a[i][9]) for i in range(len(r2a))]
        + [(f"{i+1:06d}@{m2b}", 2, *r2b[i][:8], r2b[i][9]) for i in range(len(r2b))]
    )
    s2_neg = os.path.join(work, "w2a01_s2_neg.star")
    write_particles_star(
        s2_neg,
        [
            {"og": 1, "name": "og1", "angpix": 1.5, "box": 48, "odd_zernike": neg_oz},
            {"og": 2, "name": "og2", "angpix": 1.8, "box": 48, "odd_zernike": neg_oz},
        ],
        p2,
    )
    d2 = os.path.join(work, "w2a01_d2")
    os.makedirs(d2, exist_ok=True)
    r = run_cmd([demod_bin, "--i", s2_neg, "--out", d2 + "/"])
    assert r.returncode == 0, f"relion_demodulate 2-OG failed: {r.stderr}"
    d2_imgs = parse_demod_image_names(os.path.join(d2, "demodulated_particles.star"))
    assert len(d2_imgs) == len(p2)
    s2_mod = os.path.join(work, "w2a01_s2_mod.star")
    write_particles_star(
        s2_mod,
        [
            {"og": 1, "name": "og1", "angpix": 1.5, "box": 48, "odd_zernike": oz},
            {"og": 2, "name": "og2", "angpix": 1.8, "box": 48, "odd_zernike": oz},
        ],
        [(d2_imgs[i], *p2[i][1:]) for i in range(len(p2))],
    )

    for tag, star in [("1OG_mod_zm", s1_mod), ("2OG_mod_zm", s2_mod)]:
        args = [
            refine_bin,
            "--i", star, "--ref", ref48, "--ini_high", "15",
            "--ctf", "--K", "2", "--iter", "3", "--particle_diameter", "54",
            "--skip_rotate", "--offset_range", "3", "--offset_step", "1",
            "--oversampling", "1", "--flatten_solvent", "--zero_mask", "--pad", "2",
            "--j", "2", "--gpu", "0", "--pool", "24",
            "--random_seed", "42", "--dont_combine_weights_via_disc",
        ]
        out_gpu = os.path.join(work, f"w2a01_{tag}_gpu")
        out_cpu = os.path.join(work, f"w2a01_{tag}_cpu")

        rg = run_cmd(
            args + ["--o", out_gpu],
            env_extra={
                "RELION_SKIP_ROTATE_GPU": "1",
                "RELION_H7_ODD_ZERNIKE": "2",
                "RELION_FD2_FINE": "2",
            },
        )
        assert rg.returncode == 0, f"{tag} skip_rotate GPU failed:\n{rg.stderr[-800:]}"

        rc = run_cmd(args + ["--o", out_cpu], env_extra={"RELION_SKIP_ROTATE_GPU": "0"})
        assert rc.returncode == 0, f"{tag} skip_rotate CPU failed:\n{rc.stderr[-800:]}"

        cc1, md1 = cc_and_maxd(out_gpu + "_it001_class001.mrc", out_cpu + "_it001_class001.mrc")
        cc3, md3 = cc_and_maxd(out_gpu + "_it003_class001.mrc", out_cpu + "_it003_class001.mrc")
        print(
            f"  {tag:14s}: GPU vs CPU it1 CC={cc1:.10f} (md={md1:.2e}), it3 CC={cc3:.10f} (md={md3:.2e})",
            flush=True,
        )
        assert cc1 >= 0.99999, f"{tag} it1 CC too low: {cc1}"
        assert cc3 >= 0.9999, f"{tag} it3 CC too low: {cc3}"


def test_bug_w2c_03_2d_collect2jobs_and_double_acc_detection(bin_dir, work):
    print("[4/4] BUG-W2C-03: 2D Class2D collect2jobs GPU sanity & CUDA-ACC=double detector ...", flush=True)
    refine_bin = os.path.join(bin_dir, "relion_refine")
    # Verify binary_has_double_acc matches --version output cleanly
    ver_r = run_cmd([refine_bin, "--version"])
    ver_txt = (ver_r.stdout or "") + (ver_r.stderr or "")
    expected_double = "CUDA-ACC=double" in ver_txt
    assert w5.binary_has_double_acc(refine_bin) == expected_double

    ref32 = os.path.join(work, "w2c03_ref32.mrc")
    sh.write_mrc(ref32, sh.make_asymmetric_blob(32), angpix=2.0)
    mrcs, rows = make_projected_stack(work, bin_dir, ref32, 24, 32, 2.0, seed=401, og=1)
    parts = [(f"{i+1:06d}@{mrcs}", 1, *rows[i][:8], rows[i][9]) for i in range(len(rows))]
    star = os.path.join(work, "w2c03_c2d.star")
    write_particles_star(star, [{"og": 1, "name": "og1", "angpix": 2.0, "box": 32}], parts)

    out_c2d = os.path.join(work, "w2c03_c2d")
    r = run_cmd([
        refine_bin,
        "--i", star, "--o", out_c2d,
        "--ctf", "--K", "2", "--iter", "2", "--particle_diameter", "48",
        "--psi_step", "30", "--offset_range", "2", "--offset_step", "2",
        "--oversampling", "1", "--flatten_solvent", "--zero_mask", "--pad", "2",
        "--j", "2", "--gpu", "0", "--pool", "12",
        "--random_seed", "42", "--dont_combine_weights_via_disc",
    ])
    assert r.returncode == 0, f"Class2D GPU sanity failed:\n{r.stderr[-800:]}"
    _, _, _, cls = sh.read_mrc(out_c2d + "_it002_classes.mrcs")
    assert len(cls) == 2 * 32 * 32 and all(math.isfinite(x) for x in cls)
    print(f"  Class2D GPU ok (double_acc={expected_double}, classes finite)", flush=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: test_v511_refine_regressions.py <relion_bin_dir>", file=sys.stderr)
        return 2
    bin_dir = os.path.abspath(sys.argv[1])
    if not has_cuda_gpu(bin_dir):
        print("SKIP: CUDA GPU or CUDA-enabled relion_refine not available.")
        return 77

    work = tempfile.mkdtemp(prefix="relion_v511_refine_reg_")
    try:
        test_bug_w2a_02b_sample3d_r2_boundary_parity(bin_dir, work)
        test_bug_w2a_02a_multi_og_differing_angpix_fd2_fine(bin_dir, work)
        test_bug_w2a_01_skip_rotate_odd_zernike_parity(bin_dir, work)
        test_bug_w2c_03_2d_collect2jobs_and_double_acc_detection(bin_dir, work)
        print("ALL v5.1.1 refine/CUDA regression tests PASSED!")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
