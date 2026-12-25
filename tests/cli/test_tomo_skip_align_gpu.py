#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""CLI CUDA parity & regression test for Cryo-ET / STA Mode A GPU --skip_align (v5.0.13 Wave 3).

Tests heterogeneous tilt counts (T_p = 0, 15, 25, 41 — including a T_p == 0 particle at p = 0
exercising both CPU P1-03 and GPU NEON-S1-04), non-zero 3D offsets (METADATA_ZOFF &
exact -1/ori_size tilt-projected shifts), K=3 classes, --pad 1/2, --zero_mask / no --zero_mask,
--strict_highres_exp, RELION_TOMO_SKIP_ALIGN_GPU=2 per-iteration self-check, and
RELION_TOMO_SKIP_ALIGN_GPU=0 zero-idle-context CPU fallback.
"""

import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import (
    parse_star_table,
    pearson_cc,
    read_mrc,
    write_mrc,
)


def has_nvidia_smi():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def run_cmd(cmd, env_extra=None, timeout=180):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
    if res.returncode != 0:
        raise AssertionError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-3000:]}")
    return res.stdout


def poll_process_gpu_pids(cmd, env_extra=None, timeout=180):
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
                raise AssertionError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{out[-3000:]}")
            return out, saw_gpu
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def write_mrcs_stack(path, slices_2d, angpix=2.0):
    """Write a 3D float32 MRC/MRCS stack of shape (nz, ny, nx)."""
    nz = len(slices_2d)
    ny = len(slices_2d[0])
    nx = len(slices_2d[0][0])
    flat = []
    for s in slices_2d:
        for row in s:
            flat.extend(row)
    amin = min(flat)
    amax = max(flat)
    amean = sum(flat) / len(flat)
    header = bytearray(1024)
    struct.pack_into("<10i", header, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    struct.pack_into("<6f", header, 40, nx * angpix, ny * angpix, nz * angpix, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", header, 64, 1, 2, 3)
    struct.pack_into("<3f", header, 76, amin, amax, amean)
    header[208:212] = b"MAP "
    struct.pack_into("<I", header, 212, 0x00004144)
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack(f"<{len(flat)}f", *flat))


def parse_model_general(star_path):
    """Parse key-value pairs from data_model_general in a RELION model.star."""
    vals = {}
    in_gen = False
    with open(star_path, "r") as f:
        for raw in f:
            line = raw.strip()
            if line == "data_model_general":
                in_gen = True
                continue
            if in_gen:
                if line.startswith("data_"):
                    break
                if line.startswith("_rln"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vals[parts[0]] = parts[1]
    return vals


def build_synthetic_sta_mode_a(work_dir, box=24, angpix=2.0, n_particles=18):
    """Build a valid RELION-5 STA Mode A (--ios --stack2d) dataset with variable tilt counts."""
    os.makedirs(work_dir, exist_ok=True)
    stacks_dir = os.path.join(work_dir, "Subtomograms")
    ts_dir = os.path.join(work_dir, "tilt_series")
    os.makedirs(stacks_dir, exist_ok=True)
    os.makedirs(ts_dir, exist_ok=True)

    # Create asymmetric 3D reference map (sum of off-center Gaussians)
    c = box / 2.0
    blobs_ref = [
        (c - 3.0, c - 2.0, c - 1.5, 2.2, 1.0),
        (c + 3.5, c + 1.5, c + 2.0, 2.0, 0.8),
        (c - 1.0, c + 3.0, c - 2.5, 1.8, 0.7),
    ]
    ref_vol = [[[0.0] * box for _ in range(box)] for _ in range(box)]
    for z in range(box):
        for y in range(box):
            for x in range(box):
                v = 0.0
                for bx, by, bz, sig, amp in blobs_ref:
                    r2 = (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2
                    v += amp * math.exp(-r2 / (2.0 * sig * sig))
                ref_vol[z][y][x] = v
    ref_mrc = os.path.join(work_dir, "ref.mrc")
    write_mrc(ref_mrc, ref_vol, angpix=angpix)

    # Two 41-tilt tomograms (TS_01, TS_02; nr_groups = 2) covering [-60, +60] deg in 3-deg increments
    # so --scale (rlnGroupScaleCorrection) is genuinely active and validated in CTest.
    n_frames = 41
    tilts_deg = [-60.0 + 3.0 * f for f in range(n_frames)]
    tomo_names = ["TS_01", "TS_02"]
    tomo_scales = {"TS_01": 1.0, "TS_02": 1.5}
    tomo_entries = []
    for ti, tname in enumerate(tomo_names, start=1):
        ts_star = os.path.join(ts_dir, f"{tname}.star")
        with open(ts_star, "w") as f:
            f.write(f"\n# version 50001\n\ndata_{tname}\n\nloop_\n")
            f.write("_rlnMicrographName #1\n")
            f.write("_rlnTomoXTilt #2\n")
            f.write("_rlnTomoYTilt #3\n")
            f.write("_rlnTomoZRot #4\n")
            f.write("_rlnTomoXShiftAngst #5\n")
            f.write("_rlnTomoYShiftAngst #6\n")
            f.write("_rlnDefocusU #7\n")
            f.write("_rlnDefocusV #8\n")
            f.write("_rlnDefocusAngle #9\n")
            f.write("_rlnMicrographPreExposure #10\n")
            for idx, yt in enumerate(tilts_deg):
                df_u = 18000.0 + 200.0 * (idx % 5) + 400.0 * (ti - 1)
                df_v = df_u - 400.0
                dose = 2.5 * (idx + 1)
                f.write(
                    f"dummy_{tname}_{idx:03d}.mrc 0.0 {yt:.3f} 12.5 0.0 0.0 "
                    f"{df_u:.1f} {df_v:.1f} 30.0 {dose:.2f}\n"
                )

        # Write a tiny dummy tilt-series MRC header (only read for dimensions by loadTomogram)
        dummy_ts_mrc = os.path.join(ts_dir, f"{tname}.mrc")
        write_mrcs_stack(dummy_ts_mrc, [[[0.0] * 16 for _ in range(16)] for _ in range(n_frames)], angpix=angpix)
        tomo_entries.append((tname, dummy_ts_mrc, ts_star))

    tomos_star = os.path.join(work_dir, "tomograms.star")
    with open(tomos_star, "w") as f:
        f.write("\n# version 50001\n\ndata_global\n\nloop_\n")
        f.write("_rlnTomoName #1\n")
        f.write("_rlnTomoTiltSeriesName #2\n")
        f.write("_rlnTomoTiltSeriesStarFile #3\n")
        f.write("_rlnVoltage #4\n")
        f.write("_rlnSphericalAberration #5\n")
        f.write("_rlnAmplitudeContrast #6\n")
        f.write("_rlnTomoHand #7\n")
        f.write("_rlnOpticsGroupName #8\n")
        f.write("_rlnTomoTiltSeriesPixelSize #9\n")
        f.write("_rlnTomoSizeX #10\n")
        f.write("_rlnTomoSizeY #11\n")
        f.write("_rlnTomoSizeZ #12\n")
        f.write("_rlnTomoFrameCount #13\n")
        for tname, dummy_ts_mrc, ts_star in tomo_entries:
            f.write(
                f"{tname} {dummy_ts_mrc} {ts_star} 300.0 2.7 0.07 -1.0 opticsGroup1 "
                f"{angpix:.4f} 1024 1024 512 {n_frames}\n"
            )

    # Generate n_particles with heterogeneous visible tilt counts (15, 25, 41) & non-zero 3D offsets
    rng = random.Random(5013)
    tilt_patterns = [15, 25, 41]
    particles_star = os.path.join(work_dir, "particles.star")
    with open(particles_star, "w") as f:
        f.write("\n# version 50001\n\ndata_general\n\n")
        f.write("_rlnTomoSubTomosAre2DStacks 1\n")
        f.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        f.write("_rlnOpticsGroup #1\n")
        f.write("_rlnOpticsGroupName #2\n")
        f.write("_rlnSphericalAberration #3\n")
        f.write("_rlnVoltage #4\n")
        f.write("_rlnTomoTiltSeriesPixelSize #5\n")
        f.write("_rlnCtfDataAreCtfPremultiplied #6\n")
        f.write("_rlnImageDimensionality #7\n")
        f.write("_rlnTomoSubtomogramBinning #8\n")
        f.write("_rlnImagePixelSize #9\n")
        f.write("_rlnImageSize #10\n")
        f.write("_rlnAmplitudeContrast #11\n")
        f.write(f"1 opticsGroup1 2.7 300.0 {angpix:.4f} 0 2 1.0 {angpix:.4f} {box} 0.07\n")

        f.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        f.write("_rlnTomoName #1\n")
        f.write("_rlnTomoParticleId #2\n")
        f.write("_rlnTomoParticleName #3\n")
        f.write("_rlnCoordinateX #4\n")
        f.write("_rlnCoordinateY #5\n")
        f.write("_rlnCoordinateZ #6\n")
        f.write("_rlnOriginXAngst #7\n")
        f.write("_rlnOriginYAngst #8\n")
        f.write("_rlnOriginZAngst #9\n")
        f.write("_rlnAngleRot #10\n")
        f.write("_rlnAngleTilt #11\n")
        f.write("_rlnAnglePsi #12\n")
        f.write("_rlnTomoVisibleFrames #13\n")
        f.write("_rlnOpticsGroup #14\n")
        f.write("_rlnImageName #15\n")
        f.write("_rlnRandomSubset #16\n")

        for p in range(n_particles):
            if p == 0:
                # Place T_p == 0 particle at p == 0 to exercise both CPU P1-03 and GPU NEON-S1-04
                tname = tomo_names[0]
                gscale = tomo_scales[tname]
                tp = 0
                vis = [0] * n_frames
                cls_shift = 0.0
            else:
                q = p - 1
                tname = tomo_names[q % len(tomo_names)]
                gscale = tomo_scales[tname]
                tp = tilt_patterns[q % len(tilt_patterns)]
                # Keep central tp tilts visible so variable T_p = 15, 25, 41
                start_f = (n_frames - tp) // 2
                vis = [1 if (start_f <= k < start_f + tp) else 0 for k in range(n_frames)]
                cls_shift = (q % 3 - 1) * 1.2
            vis_str = "[" + ",".join(str(v) for v in vis) + "]"

            # Create 2D tilt stack with realistic projections + slight class-dependent shift & noise
            slices = []
            for k in range(n_frames):
                if not vis[k]:
                    continue
                ang = math.radians(tilts_deg[k])
                ca, sa = math.cos(ang), math.sin(ang)
                sl = [[0.0] * box for _ in range(box)]
                for y in range(box):
                    dy = y - c
                    for x in range(box):
                        dx = x - c
                        # Simple analytic projection of rotated Gaussian blobs + deterministic noise
                        val = 0.0
                        for bx, by, bz, sig, amp in blobs_ref:
                            rx = (bx - c) * ca + (bz - c) * sa + cls_shift
                            ry = (by - c)
                            r2 = (dx - rx) ** 2 + (dy - ry) ** 2
                            val += amp * math.exp(-r2 / (2.0 * sig * sig))
                        sl[y][x] = gscale * (val + rng.gauss(0.0, 0.4))
                slices.append(sl)

            if not slices:
                slices = [[[0.0] * box for _ in range(box)]]

            stk_path = os.path.join(stacks_dir, f"part_{p + 1:04d}.mrcs")
            write_mrcs_stack(stk_path, slices, angpix=angpix)

            if p == 0:
                ox, oy, oz = 0.0, 0.0, 0.0
                rot, tilt, psi = 0.0, 45.0, 0.0
                cx, cy, cz = 170.0, 170.0, 256.0
                subset = 1
            else:
                q = p - 1
                ox = rng.uniform(-2.5, 2.5)
                oy = rng.uniform(-2.5, 2.5)
                oz = rng.uniform(-2.5, 2.5)
                rot = rng.uniform(-180.0, 180.0)
                tilt = rng.uniform(10.0, 170.0)
                psi = rng.uniform(-180.0, 180.0)
                cx = 200.0 + 30.0 * (q % 6)
                cy = 200.0 + 30.0 * (q // 6)
                cz = 256.0
                subset = (q % 2) + 1
            f.write(
                f"{tname} {p + 1} {tname}/{p + 1} {cx:.2f} {cy:.2f} {cz:.2f} "
                f"{ox:.4f} {oy:.4f} {oz:.4f} {rot:.3f} {tilt:.3f} {psi:.3f} "
                f"{vis_str} 1 {stk_path} {subset}\n"
            )

    ios_star = os.path.join(work_dir, "optimisation_set.star")
    with open(ios_star, "w") as f:
        f.write("\n# version 50001\n\ndata_\n\n")
        f.write(f"_rlnTomoParticlesFile {particles_star}\n")
        f.write(f"_rlnTomoTomogramsFile {tomos_star}\n")
    return ios_star, ref_mrc


def verify_gpu_vs_cpu(cpu_prefix, gpu_prefix, n_iter, K, label, min_cc=0.9999, rel_tol=2e-3):
    for k in range(1, K + 1):
        c_mrc = f"{cpu_prefix}_it{n_iter:03d}_class{k:03d}.mrc"
        g_mrc = f"{gpu_prefix}_it{n_iter:03d}_class{k:03d}.mrc"
        assert os.path.isfile(c_mrc) and os.path.isfile(g_mrc), f"Missing class map {k}"
        _, _, _, cv = read_mrc(c_mrc)
        _, _, _, gv = read_mrc(g_mrc)
        assert all(math.isfinite(x) for x in gv), f"[{label}] Non-finite voxel in {g_mrc}"
        cc = pearson_cc(cv, gv)
        print(f"[{label}] class{k:03d} GPU vs CPU CC = {cc:.7f}")
        assert cc >= min_cc, f"[{label}] Low CC on class {k}: {cc:.7f} < {min_cc}"

    _, cpu_rows = parse_star_table(f"{cpu_prefix}_it{n_iter:03d}_data.star", "data_particles")
    _, gpu_rows = parse_star_table(f"{gpu_prefix}_it{n_iter:03d}_data.star", "data_particles")
    assert len(cpu_rows) == len(gpu_rows) and len(cpu_rows) > 0

    max_dz = 0.0
    max_dp = 0.0
    max_dll_rel = 0.0
    max_norm_rel = 0.0
    for idx, (cr, gr) in enumerate(zip(cpu_rows, gpu_rows)):
        c_cls = int(cr["_rlnClassNumber"])
        g_cls = int(gr["_rlnClassNumber"])
        assert 1 <= c_cls <= K and 1 <= g_cls <= K, (
            f"[{label}] Invalid 1-based class at particle {idx}: cpu={c_cls} gpu={g_cls}"
        )
        assert c_cls == g_cls, (
            f"[{label}] Class mismatch at particle {idx}: cpu={c_cls} gpu={g_cls}"
        )
        for col in ("_rlnOriginXAngst", "_rlnOriginYAngst", "_rlnOriginZAngst"):
            d = abs(float(cr[col]) - float(gr[col]))
            if col == "_rlnOriginZAngst":
                max_dz = max(max_dz, d)
            assert d < 1e-4, f"[{label}] {col} mismatch: cpu={cr[col]} gpu={gr[col]}"
        c_p = float(cr["_rlnMaxValueProbDistribution"])
        g_p = float(gr["_rlnMaxValueProbDistribution"])
        c_dll = float(cr["_rlnLogLikeliContribution"])
        g_dll = float(gr["_rlnLogLikeliContribution"])
        c_n = float(cr["_rlnNormCorrection"])
        g_n = float(gr["_rlnNormCorrection"])
        for val in (c_p, g_p, c_dll, g_dll, c_n, g_n):
            assert math.isfinite(val), f"[{label}] Non-finite metadata at particle {idx}"
        if idx == 0:
            # Particle 0 has T_p == 0 (all-zero rlnTomoVisibleFrames): must match CPU tightly
            assert abs(c_p - g_p) < 1e-6, f"[{label}] T_p==0 p=0 Pmax mismatch: cpu={c_p} gpu={g_p}"
            assert abs(c_dll - g_dll) < 1e-5, f"[{label}] T_p==0 p=0 dLL mismatch: cpu={c_dll} gpu={g_dll}"
        max_dp = max(max_dp, abs(c_p - g_p))
        max_dll_rel = max(max_dll_rel, abs(c_dll - g_dll) / max(1.0, abs(c_dll)))
        max_norm_rel = max(max_norm_rel, abs(c_n - g_n) / max(1.0, abs(c_n)))

    cm = parse_model_general(f"{cpu_prefix}_it{n_iter:03d}_model.star")
    gm = parse_model_general(f"{gpu_prefix}_it{n_iter:03d}_model.star")
    c_pmax = float(cm["_rlnAveragePmax"])
    g_pmax = float(gm["_rlnAveragePmax"])
    c_ll = float(cm["_rlnLogLikelihood"])
    g_ll = float(gm["_rlnLogLikelihood"])
    rel_pmax = abs(c_pmax - g_pmax) / max(1e-6, abs(c_pmax))
    rel_ll = abs(c_ll - g_ll) / max(1.0, abs(c_ll))
    _, c_grps = parse_star_table(f"{cpu_prefix}_it{n_iter:03d}_model.star", "data_model_groups")
    _, g_grps = parse_star_table(f"{gpu_prefix}_it{n_iter:03d}_model.star", "data_model_groups")
    assert len(c_grps) == len(g_grps) and len(c_grps) >= 2, (
        f"[{label}] Expected >= 2 tomogram groups so --scale is active, got {len(c_grps)}"
    )
    max_scale_rel = max(
        abs(float(cg["_rlnGroupScaleCorrection"]) - float(gg["_rlnGroupScaleCorrection"]))
        / max(1e-6, abs(float(cg["_rlnGroupScaleCorrection"])))
        for cg, gg in zip(c_grps, g_grps)
    )
    print(
        f"[{label}] max_dz={max_dz:.2e} max_dp={max_dp:.2e} max_dll_rel={max_dll_rel:.2e} "
        f"max_norm_rel={max_norm_rel:.2e} max_scale_rel={max_scale_rel:.2e} "
        f"ave_Pmax(cpu={c_pmax:.6f},gpu={g_pmax:.6f},rel={rel_pmax:.2e}) LL_rel={rel_ll:.2e}"
    )
    assert max_dp < max(rel_tol, 5e-3), f"[{label}] Pmax diff too large: {max_dp}"
    assert max_dll_rel < rel_tol, f"[{label}] dLL rel diff too large: {max_dll_rel}"
    assert max_norm_rel < rel_tol, f"[{label}] NormCorrection rel diff too large: {max_norm_rel}"
    assert max_scale_rel < rel_tol, f"[{label}] GroupScaleCorrection rel diff too large: {max_scale_rel}"
    assert rel_pmax < rel_tol, f"[{label}] _rlnAveragePmax mismatch: cpu={c_pmax} gpu={g_pmax}"
    assert rel_ll < rel_tol, f"[{label}] _rlnLogLikelihood mismatch: cpu={c_ll} gpu={g_ll}"


def main():
    if not has_nvidia_smi():
        print("[tomo_skip_align_gpu] No GPU visible; skipping (rc=77)")
        sys.exit(77)

    bin_dir = sys.argv[1]
    refine_bin = os.path.join(bin_dir, "relion_refine")
    tmp = tempfile.mkdtemp(prefix="relion_cli_tomo_sa_gpu_")
    try:
        ios_star, ref_mrc = build_synthetic_sta_mode_a(tmp, box=24, angpix=2.0, n_particles=19)

        # Case 1: Standard --pad 2 --zero_mask --norm --scale, K=3, 2 iters, RELION_TOMO_SKIP_ALIGN_GPU=2
        base_args = [
            refine_bin,
            "--ios", ios_star, "--ref", ref_mrc,
            "--K", "3", "--sym", "C1", "--iter", "2", "--skip_align",
            "--particle_diameter", "40", "--ctf", "--pad", "2", "--zero_mask",
            "--norm", "--scale", "--dont_check_norm",
            "--j", "2", "--pool", "19", "--dont_combine_weights_via_disc",
            "--random_seed", "42",
        ]
        cpu1 = os.path.join(tmp, "cpu1")
        gpu1 = os.path.join(tmp, "gpu1")
        run_cmd(base_args + ["--o", cpu1], env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "0"})
        out_g1 = run_cmd(base_args + ["--o", gpu1, "--gpu", "0"], env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "2"})
        assert "Mode A 2D tilt stacks" in out_g1, f"Did not enter STA Mode A GPU --skip_align:\n{out_g1[-2000:]}"
        pass_cnt = out_g1.count("[RELION_TOMO_SKIP_ALIGN_GPU=2] PASS")
        assert pass_cnt >= 4, f"Expected >=4 self-check PASS lines across 2 iters, got {pass_cnt}:\n{out_g1[-2000:]}"
        verify_gpu_vs_cpu(cpu1, gpu1, 2, 3, "pad2_zeromask")

        # Case 2: --pad 2 --strict_highres_exp 8.0, NO --zero_mask, RELION_TOMO_SKIP_ALIGN_GPU=2
        strict2_args = [
            refine_bin,
            "--ios", ios_star, "--ref", ref_mrc,
            "--K", "3", "--sym", "C1", "--iter", "2", "--skip_align",
            "--particle_diameter", "40", "--ctf", "--pad", "2", "--dont_check_norm",
            "--strict_highres_exp", "8.0",
            "--j", "2", "--pool", "19", "--dont_combine_weights_via_disc",
            "--random_seed", "42",
        ]
        cpu2 = os.path.join(tmp, "cpu2")
        gpu2 = os.path.join(tmp, "gpu2")
        run_cmd(strict2_args + ["--o", cpu2], env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "0"})
        out_g2 = run_cmd(strict2_args + ["--o", gpu2, "--gpu", "0"], env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "2"})
        assert out_g2.count("[RELION_TOMO_SKIP_ALIGN_GPU=2] PASS") >= 4, f"Missing self-check PASS:\n{out_g2[-2000:]}"
        verify_gpu_vs_cpu(cpu2, gpu2, 2, 3, "pad2_strict_nozeromask", min_cc=0.9999, rel_tol=2e-3)

        # Case 3: --pad 1 --strict_highres_exp 8.0, NO --zero_mask, RELION_TOMO_SKIP_ALIGN_GPU=2
        # (FP32 CUDA tex3D has 9-bit/1/256 fractional coordinate quantization on unpadded --pad 1 grids)
        strict1_args = [
            refine_bin,
            "--ios", ios_star, "--ref", ref_mrc,
            "--K", "3", "--sym", "C1", "--iter", "2", "--skip_align",
            "--particle_diameter", "40", "--ctf", "--pad", "1", "--dont_check_norm",
            "--strict_highres_exp", "8.0",
            "--j", "2", "--pool", "19", "--dont_combine_weights_via_disc",
            "--random_seed", "42",
        ]
        cpu3 = os.path.join(tmp, "cpu3")
        gpu3 = os.path.join(tmp, "gpu3")
        run_cmd(strict1_args + ["--o", cpu3], env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "0"})
        out_g3 = run_cmd(strict1_args + ["--o", gpu3, "--gpu", "0"], env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "2"})
        assert out_g3.count("[RELION_TOMO_SKIP_ALIGN_GPU=2] PASS") >= 4, f"Missing self-check PASS:\n{out_g3[-2000:]}"
        verify_gpu_vs_cpu(cpu3, gpu3, 2, 3, "pad1_strict_nozeromask", min_cc=0.995, rel_tol=1e-2)

        # Case 4: RELION_TOMO_SKIP_ALIGN_GPU=0 --gpu 0 -> 0 MiB GPU context & explicit fallback reason
        fb_prefix = os.path.join(tmp, "fb0")
        out_fb, saw_gpu = poll_process_gpu_pids(
            base_args + ["--o", fb_prefix, "--gpu", "0"],
            env_extra={"RELION_TOMO_SKIP_ALIGN_GPU": "0"},
        )
        assert not saw_gpu, "RELION_TOMO_SKIP_ALIGN_GPU=0 --gpu 0 created an idle CUDA context!"
        assert "RELION_TOMO_SKIP_ALIGN_GPU=0" in out_fb and "no GPU context allocated" in out_fb, (
            f"Missing explicit fallback reason:\n{out_fb[-2000:]}"
        )
        print("[tomo_skip_align_gpu] RELION_TOMO_SKIP_ALIGN_GPU=0 zero-idle-context fallback PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
