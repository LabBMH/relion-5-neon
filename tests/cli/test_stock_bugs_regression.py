#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""Fast (<5 s) end-to-end CLI regression suite for Wave 3 upstream Stock 5.1.1 bug fixes:
  a) STOCK-S0-03: relion_particle_symmetry_expand --sym D2 with ./D2 subdir -> 4x expansion
  b) STOCK-S1-10: relion_star_handler --add_column/--copy_column_from string & --center subtomo degrees
  c) STOCK-S1-18: relion_preprocess --reextract_data_star --recenter 3D OriginZAngst update (no legacy OriginZ)
  d) STOCK-S1-20: relion_schemer numeric literal --i2 (5.0 > 10 -> False, 5 + 1 -> 6)
  e) STOCK-S1-06: relion_reconstruct --reconstruct_noise on 1-OG 2-particle dataset (no SIGSEGV)
  f) STOCK-S1-15: relion_align_symmetry --nr_uniform 0 & relion_particle_symmetry_expand --helix --asu 0 error cleanly
  g) STOCK-S1-23: relion_tomo_reconstruct_tomogram --help with HOME unset -> zero SIGABRT
  h) STOCK-S1-37: relion_pseudotomo_expansion on 3-tilt stack -> 1-based stack indices (never 0@)
  i) STOCK-S1-33: relion_tomo_import_coordinates with 2-file wildcard *.txt -> fast exit (no infinite loop)
  j) STOCK-S0-02: relion_run_motioncorr --use_own with Falcon EER .gain + --gain_rot 2 preserves orientation & exact amplitude
"""

import array
import glob
import math
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_helper import parse_star_table, read_mrc, write_mrc


def run_cmd(cmd, cwd, env=None, timeout=30, expect_ok=True):
    res = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    if expect_ok and res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stdout[-3000:]}"
        )
    return res


def test_s0_03_sym_expand_dir_collision(bin_dir, root):
    """a) STOCK-S0-03: ./D2 directory in CWD must not shadow D2 symmetry."""
    work = os.path.join(root, "s0_03")
    os.makedirs(os.path.join(work, "D2"), exist_ok=True)
    in_star = os.path.join(work, "in.star")
    out_star = os.path.join(work, "out.star")
    with open(in_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("_rlnImageSize #4\n_rlnImageDimensionality #5\n_rlnVoltage #6\n")
        fh.write("_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n")
        fh.write("opticsGroup1 1 1.0 16 2 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnImageName #1\n_rlnOpticsGroup #2\n_rlnAngleRot #3\n")
        fh.write("_rlnAngleTilt #4\n_rlnAnglePsi #5\n_rlnOriginXAngst #6\n_rlnOriginYAngst #7\n")
        fh.write("000001@dummy.mrcs 1 10.0 20.0 30.0 0.5 -0.5\n")
        fh.write("000002@dummy.mrcs 1 40.0 50.0 60.0 -1.0 1.5\n")

    run_cmd(
        [
            os.path.join(bin_dir, "relion_particle_symmetry_expand"),
            "--i", in_star,
            "--o", out_star,
            "--sym", "D2",
        ],
        cwd=work,
    )
    _, rows = parse_star_table(out_star, "data_particles")
    assert len(rows) == 8, f"Expected 4x D2 expansion (8 rows), got {len(rows)}"
    print("[stock_bugs] PASS: STOCK-S0-03 (sym expand D2 with ./D2 subdir -> 8 rows)")


def test_s1_10_star_handler_copy_and_center(bin_dir, root):
    """b) STOCK-S1-10: --copy_column_from preserves strings & --center uses degrees for subtomo angles."""
    work = os.path.join(root, "s1_10")
    os.makedirs(work, exist_ok=True)
    sh_bin = os.path.join(bin_dir, "relion_star_handler")

    # Part 1: --add_column rlnOpticsGroupName --copy_column_from rlnMicrographName
    in_copy = os.path.join(work, "in_copy.star")
    out_copy = os.path.join(work, "out_copy.star")
    with open(in_copy, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("_rlnVoltage #4\n_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("opticsGroup1 1 1.0 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnImageName #1\n_rlnMicrographName #2\n_rlnOpticsGroup #3\n")
        fh.write("000001@p.mrcs Micrographs/mic_001.mrc 1\n")
        fh.write("000002@p.mrcs Micrographs/mic_002.mrc 1\n")

    run_cmd(
        [
            sh_bin,
            "--i", in_copy,
            "--o", out_copy,
            "--add_column", "rlnOpticsGroupName",
            "--copy_column_from", "rlnMicrographName",
        ],
        cwd=work,
    )
    cols, rows = parse_star_table(out_copy, "data_particles")
    assert "_rlnOpticsGroupName" in cols, f"Missing _rlnOpticsGroupName in {cols}"
    assert len(rows) == 2
    assert rows[0]["_rlnOpticsGroupName"] == "Micrographs/mic_001.mrc", (
        f"String column copy corrupted: {rows[0]}"
    )
    assert rows[1]["_rlnOpticsGroupName"] == "Micrographs/mic_002.mrc", (
        f"String column copy corrupted: {rows[1]}"
    )

    # Part 2: --center on a rotated subtomogram (subtomo rot = 90 deg, center = (10, 0, 0))
    # Euler_angles2matrix(90, 0, 0) * (10, 0, 0)^T = (0, -10, 0)^T => new origin = (0, +10, 0)
    in_center = os.path.join(work, "in_center.star")
    out_center = os.path.join(work, "out_center.star")
    with open(in_center, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("_rlnImageSize #4\n_rlnImageDimensionality #5\n_rlnVoltage #6\n")
        fh.write("_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n")
        fh.write("opticsGroup1 1 1.0 16 3 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnImageName #1\n_rlnOpticsGroup #2\n")
        fh.write("_rlnOriginXAngst #3\n_rlnOriginYAngst #4\n_rlnOriginZAngst #5\n")
        fh.write("_rlnAngleRot #6\n_rlnAngleTilt #7\n_rlnAnglePsi #8\n")
        fh.write("_rlnTomoSubtomogramRot #9\n_rlnTomoSubtomogramTilt #10\n_rlnTomoSubtomogramPsi #11\n")
        fh.write("sub001.mrc 1 0.0 0.0 0.0 0.0 0.0 0.0 90.0 0.0 0.0\n")

    run_cmd(
        [
            sh_bin,
            "--i", in_center,
            "--o", out_center,
            "--center",
            "--center_X", "10.0",
            "--center_Y", "0.0",
            "--center_Z", "0.0",
        ],
        cwd=work,
    )
    _, crows = parse_star_table(out_center, "data_particles")
    assert len(crows) == 1
    ox = float(crows[0]["_rlnOriginXAngst"])
    oy = float(crows[0]["_rlnOriginYAngst"])
    oz = float(crows[0]["_rlnOriginZAngst"])
    assert abs(ox - 0.0) < 1e-3 and abs(oy - 10.0) < 1e-3 and abs(oz - 0.0) < 1e-3, (
        f"Subtomo --center double-DEG2RAD error: got ({ox}, {oy}, {oz}), expected (0.0, 10.0, 0.0)"
    )
    print("[stock_bugs] PASS: STOCK-S1-10 (star_handler string copy + subtomo --center degrees)")


def test_s1_18_preprocess_3d_recenter_origin_z(bin_dir, root):
    """c) STOCK-S1-18: 3D subtomo --reextract_data_star --recenter updates OriginZAngst without legacy OriginZ."""
    work = os.path.join(root, "s1_18")
    mic_dir = os.path.join(work, "Micrographs")
    os.makedirs(mic_dir, exist_ok=True)

    # Synthetic 24x24x24 3D volume (zdim > 1 triggers 3D subtomo extraction path)
    vol = [
        [[math.sin(0.2 * x + 0.3 * y + 0.4 * z) for x in range(24)] for y in range(24)]
        for z in range(24)
    ]
    mic_rel = "Micrographs/tomo_001.mrc"
    write_mrc(os.path.join(work, mic_rel), vol, angpix=1.0, is_stack=False)

    mics_star = os.path.join(work, "micrographs.star")
    with open(mics_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnMicrographPixelSize #3\n")
        fh.write("_rlnVoltage #4\n_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("opticsGroup1 1 1.0000 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_micrographs\n\nloop_\n")
        fh.write("_rlnMicrographName #1\n_rlnOpticsGroup #2\n")
        fh.write(f"{mic_rel} 1\n")

    part_in = os.path.join(work, "particles_in.star")
    with open(part_in, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("_rlnImageSize #4\n_rlnImageDimensionality #5\n_rlnVoltage #6\n")
        fh.write("_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n")
        fh.write("opticsGroup1 1 1.0000 8 3 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnMicrographName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnCoordinateZ #4\n")
        fh.write("_rlnOriginXAngst #5\n_rlnOriginYAngst #6\n_rlnOriginZAngst #7\n")
        fh.write("_rlnAngleRot #8\n_rlnAngleTilt #9\n_rlnAnglePsi #10\n")
        fh.write("_rlnOpticsGroup #11\n_rlnImageName #12\n")
        fh.write(f"{mic_rel} 12.0 12.0 12.0 1.2 2.3 3.4 0.0 0.0 0.0 1 000001@old.mrcs\n")

    part_out = os.path.join(work, "particles_out.star")
    run_cmd(
        [
            os.path.join(bin_dir, "relion_preprocess"),
            "--i", mics_star,
            "--reextract_data_star", part_in,
            "--recenter",
            "--extract",
            "--extract_size", "8",
            "--part_dir", "Extract/",
            "--part_star", part_out,
            "--j", "1",
        ],
        cwd=work,
    )
    cols, rows = parse_star_table(part_out, "data_particles")
    assert len(rows) == 1, f"Expected 1 extracted 3D particle, got {len(rows)}"
    assert "_rlnOriginZ" not in cols, f"Legacy _rlnOriginZ injected into output columns: {cols}"
    cz = float(rows[0]["_rlnCoordinateZ"])
    oz = float(rows[0]["_rlnOriginZAngst"])
    assert abs(cz - 9.0) < 1e-4, f"Expected _rlnCoordinateZ == 9.0 (12 - 3), got {cz}"
    assert abs(oz - 0.4) < 1e-4, f"Expected _rlnOriginZAngst == 0.4 (not stale 3.4), got {oz}"
    print("[stock_bugs] PASS: STOCK-S1-18 (3D recenter CoordinateZ=9.0, OriginZAngst=0.4, no legacy OriginZ)")


def test_s1_20_schemer_numeric_literal_i2(bin_dir, root):
    """d) STOCK-S1-20: relion_schemer numeric literal --i2 evaluates 5.0 > 10 == False and 5 + 1 == 6."""
    work = os.path.join(root, "s1_20")
    os.makedirs(work, exist_ok=True)
    sch = os.path.join(bin_dir, "relion_schemer")
    sname = "num_i2_test"

    steps = [
        [sch, "--scheme", sname, "--add", "variable", "--name", "iter", "--value", "5"],
        [sch, "--scheme", sname, "--add", "variable", "--name", "is_gt", "--value", "True"],
        [sch, "--scheme", sname, "--add", "operator", "--name", "OP_GT", "--type", "bool=gt", "--i", "iter", "--i2", "10", "--o", "is_gt"],
        [sch, "--scheme", sname, "--add", "operator", "--name", "OP_ADD", "--type", "float=plus", "--i", "iter", "--i2", "1", "--o", "iter"],
        [sch, "--scheme", sname, "--add", "operator", "--name", "OP_EXIT", "--type", "exit"],
        [sch, "--scheme", sname, "--add", "edge", "--i", "OP_GT", "--o", "OP_ADD"],
        [sch, "--scheme", sname, "--add", "edge", "--i", "OP_ADD", "--o", "OP_EXIT"],
        [sch, "--scheme", sname, "--set_current_node", "OP_GT"],
        [sch, "--scheme", sname, "--run", "--verb", "0"],
    ]
    for cmd in steps:
        run_cmd(cmd, cwd=work)

    scheme_star = os.path.join(work, "Schemes", sname, "scheme.star")
    _, float_rows = parse_star_table(scheme_star, "data_scheme_floats")
    _, bool_rows = parse_star_table(scheme_star, "data_scheme_bools")

    floats = {r["_rlnSchemeFloatVariableName"]: float(r["_rlnSchemeFloatVariableValue"]) for r in float_rows}
    bools = {r["_rlnSchemeBooleanVariableName"]: r["_rlnSchemeBooleanVariableValue"] for r in bool_rows}

    assert bools.get("is_gt") in ("0", "False", "false"), (
        f"Expected 5.0 > 10 to evaluate False (0), got {bools}"
    )
    assert abs(floats.get("iter", -999.0) - 6.0) < 1e-4, (
        f"Expected 5 + 1 == 6.0 (not 5 + 0 == 5.0), got {floats}"
    )
    print("[stock_bugs] PASS: STOCK-S1-20 (relion_schemer numeric literal --i2: 5>10=False, 5+1=6)")


def test_s1_06_reconstruct_noise_1og(bin_dir, root):
    """e) STOCK-S1-06: relion_reconstruct --reconstruct_noise on 1-OG 2-particle dataset exits 0."""
    work = os.path.join(root, "s1_06")
    os.makedirs(work, exist_ok=True)
    box = 16
    angpix = 2.0

    # Tiny 2-image 2D stack and 3D reference map for model.star
    stack = [[[0.0] * box for _ in range(box)] for _ in range(2)]
    mrcs_path = os.path.join(work, "parts.mrcs")
    write_mrc(mrcs_path, stack, angpix=angpix, is_stack=True)

    ref_vol = [[[0.0] * box for _ in range(box)] for _ in range(box)]
    ref_path = os.path.join(work, "ref_class001.mrc")
    write_mrc(ref_path, ref_vol, angpix=angpix, is_stack=False)

    part_star = os.path.join(work, "particles.star")
    with open(part_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("_rlnImageSize #4\n_rlnImageDimensionality #5\n_rlnVoltage #6\n")
        fh.write("_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n")
        fh.write(f"opticsGroup1 1 {angpix:.4f} {box} 2 300.0 2.7 0.1\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnImageName #1\n_rlnOpticsGroup #2\n_rlnAngleRot #3\n")
        fh.write("_rlnAngleTilt #4\n_rlnAnglePsi #5\n_rlnOriginXAngst #6\n_rlnOriginYAngst #7\n")
        fh.write(f"000001@{mrcs_path} 1 0.0 0.0 0.0 0.0 0.0\n")
        fh.write(f"000002@{mrcs_path} 1 45.0 60.0 30.0 0.0 0.0\n")

    model_star = os.path.join(work, "model.star")
    with open(model_star, "w") as fh:
        fh.write("\ndata_model_general\n")
        fh.write("_rlnReferenceDimensionality 3\n")
        fh.write("_rlnDataDimensionality 2\n")
        fh.write(f"_rlnOriginalImageSize {box}\n")
        fh.write("_rlnCurrentResolution 10.0\n")
        fh.write(f"_rlnCurrentImageSize {box}\n")
        fh.write("_rlnPaddingFactor 2.0\n")
        fh.write("_rlnFourierSpaceInterpolator 1\n")
        fh.write("_rlnMinRadiusNnInterpolation 10\n")
        fh.write(f"_rlnPixelSize {angpix:.4f}\n")
        fh.write("_rlnNrClasses 1\n")
        fh.write("_rlnNrBodies 1\n")
        fh.write("_rlnNrGroups 1\n")
        fh.write("_rlnNrOpticsGroups 1\n")
        fh.write("_rlnTau2FudgeFactor 1.0\n")
        fh.write("_rlnNormCorrectionAverage 1.0\n")
        fh.write("_rlnSigmaOffsetsAngst 1.0\n")
        fh.write("_rlnOrientationalPriorMode 0\n")
        fh.write("_rlnSigmaPriorRotAngle 0.0\n")
        fh.write("_rlnSigmaPriorTiltAngle 0.0\n")
        fh.write("_rlnSigmaPriorPsiAngle 0.0\n")
        fh.write("_rlnLogLikelihood 0.0\n")
        fh.write("_rlnAveragePmax 1.0\n")
        fh.write("\ndata_model_classes\nloop_\n")
        fh.write("_rlnReferenceImage #1\n_rlnClassDistribution #2\n_rlnAccuracyRotations #3\n")
        fh.write("_rlnAccuracyTranslationsAngst #4\n_rlnEstimatedResolution #5\n_rlnOverallFourierCompleteness #6\n")
        fh.write(f"{ref_path} 1.0 1.0 1.0 10.0 1.0\n")
        fh.write("\ndata_model_class_1\nloop_\n")
        fh.write("_rlnSpectralIndex #1\n_rlnSsnrMap #2\n_rlnReferenceTau2 #3\n")
        fh.write("_rlnGoldStandardFsc #4\n_rlnReferenceSigma2 #5\n")
        for idx in range(box // 2 + 1):
            fh.write(f"{idx} 1.0 1.0 1.0 1.0\n")
        fh.write("\ndata_model_groups\nloop_\n")
        fh.write("_rlnGroupNumber #1\n_rlnGroupName #2\n_rlnGroupNrParticles #3\n_rlnGroupScaleCorrection #4\n")
        fh.write("1 group_1 2 1.0\n")
        fh.write("\ndata_model_optics_group_1\nloop_\n")
        fh.write("_rlnSpectralIndex #1\n_rlnSigma2Noise #2\n")
        for idx in range(box // 2 + 1):
            fh.write(f"{idx} 0.25\n")
        fh.write("\ndata_model_pdf_orient_class_1\nloop_\n")
        fh.write("_rlnOrientationDistribution #1\n")
        fh.write("1.0\n")

    out_mrc = os.path.join(work, "noise_recon.mrc")
    run_cmd(
        [
            os.path.join(bin_dir, "relion_reconstruct"),
            "--i", part_star,
            "--o", out_mrc,
            "--reconstruct_noise", model_star,
            "--sym", "C1",
            "--j", "1",
            "--verb", "0",
        ],
        cwd=work,
    )
    nx, ny, nz, vals = read_mrc(out_mrc)
    assert (nx, ny, nz) == (box, box, box)
    assert all(math.isfinite(v) for v in vals), "Non-finite voxel in noise reconstruction"
    print("[stock_bugs] PASS: STOCK-S1-06 (relion_reconstruct --reconstruct_noise 1-OG rc=0)")


def test_s1_15_zero_arg_guards(bin_dir, root):
    """f) STOCK-S1-15: --nr_uniform 0 and --helix --asu 0 exit cleanly with non-zero error (not crash/hang)."""
    work = os.path.join(root, "s1_15")
    os.makedirs(work, exist_ok=True)

    vol = [[[0.0] * 16 for _ in range(16)] for _ in range(16)]
    vol[8][8][8] = 1.0
    vol_path = os.path.join(work, "vol.mrc")
    write_mrc(vol_path, vol, angpix=2.0, is_stack=False)

    res1 = run_cmd(
        [
            os.path.join(bin_dir, "relion_align_symmetry"),
            "--i", vol_path,
            "--o", os.path.join(work, "aligned.mrc"),
            "--sym", "C2",
            "--nr_uniform", "0",
            "--box_size", "16",
            "--angpix", "2.0",
            "--j", "1",
        ],
        cwd=work,
        expect_ok=False,
    )
    assert 0 < res1.returncode < 128, (
        f"Expected clean non-zero error from align_symmetry --nr_uniform 0, got rc={res1.returncode}\n{res1.stdout[-1000:]}"
    )

    in_star = os.path.join(work, "helix_in.star")
    with open(in_star, "w") as fh:
        fh.write("\ndata_optics\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
        fh.write("opticsGroup1 1 1.0\n")
        fh.write("\ndata_particles\nloop_\n")
        fh.write("_rlnImageName #1\n_rlnOpticsGroup #2\n_rlnAngleRot #3\n")
        fh.write("_rlnAngleTilt #4\n_rlnAnglePsi #5\n_rlnOriginXAngst #6\n_rlnOriginYAngst #7\n")
        fh.write("000001@p.mrcs 1 0.0 90.0 0.0 0.0 0.0\n")

    res2 = run_cmd(
        [
            os.path.join(bin_dir, "relion_particle_symmetry_expand"),
            "--i", in_star,
            "--o", os.path.join(work, "helix_out.star"),
            "--helix",
            "--asu", "0",
            "--twist", "10.0",
            "--rise", "5.0",
        ],
        cwd=work,
        expect_ok=False,
    )
    assert 0 < res2.returncode < 128, (
        f"Expected clean non-zero error from particle_symmetry_expand --helix --asu 0, got rc={res2.returncode}\n{res2.stdout[-1000:]}"
    )
    print("[stock_bugs] PASS: STOCK-S1-15 (align_symmetry --nr_uniform 0 & sym_expand --helix --asu 0 clean errors)")


def test_s1_23_tomo_help_unset_home(bin_dir, root):
    """g) STOCK-S1-23: relion_tomo_reconstruct_tomogram --help with HOME unset must not SIGABRT."""
    env = os.environ.copy()
    env.pop("HOME", None)
    res = run_cmd(
        [os.path.join(bin_dir, "relion_tomo_reconstruct_tomogram"), "--help"],
        cwd=root,
        env=env,
        expect_ok=False,
    )
    assert res.returncode == 0 and res.returncode not in (-6, 134), (
        f"Unexpected exit with HOME unset (rc={res.returncode}):\n{res.stdout[-1000:]}"
    )
    print("[stock_bugs] PASS: STOCK-S1-23 (relion_tomo_reconstruct_tomogram --help with HOME unset rc=0)")


def test_s1_37_pseudotomo_expansion_1based(bin_dir, root):
    """h) STOCK-S1-37: relion_pseudotomo_expansion emits 1-based stack indices (never 0@)."""
    work = os.path.join(root, "s1_37")
    ts_dir = os.path.join(work, "tilt_series")
    st_dir = os.path.join(work, "Subtomograms")
    os.makedirs(ts_dir, exist_ok=True)
    os.makedirs(st_dir, exist_ok=True)

    angpix = 2.0
    box = 16
    tilts = [-30.0, 0.0, 30.0]
    n_frames = len(tilts)

    ts_star = os.path.join(ts_dir, "TS_01.star")
    with open(ts_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_TS_01\n\nloop_\n")
        fh.write("_rlnMicrographName #1\n_rlnTomoXTilt #2\n_rlnTomoYTilt #3\n")
        fh.write("_rlnTomoZRot #4\n_rlnTomoXShiftAngst #5\n_rlnTomoYShiftAngst #6\n")
        fh.write("_rlnDefocusU #7\n_rlnDefocusV #8\n_rlnDefocusAngle #9\n_rlnMicrographPreExposure #10\n")
        for idx, yt in enumerate(tilts):
            fh.write(f"dummy_{idx:03d}.mrc 0.0 {yt:.2f} 0.0 0.0 0.0 15000.0 15000.0 0.0 {2.0 * (idx + 1):.1f}\n")

    dummy_ts_mrc = os.path.join(ts_dir, "TS_01.mrc")
    write_mrc(dummy_ts_mrc, [[[0.0] * box for _ in range(box)] for _ in range(n_frames)], angpix=angpix, is_stack=True)

    tomos_star = os.path.join(work, "tomograms.star")
    with open(tomos_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_global\n\nloop_\n")
        fh.write("_rlnTomoName #1\n_rlnTomoTiltSeriesName #2\n_rlnTomoTiltSeriesStarFile #3\n")
        fh.write("_rlnVoltage #4\n_rlnSphericalAberration #5\n_rlnAmplitudeContrast #6\n")
        fh.write("_rlnTomoHand #7\n_rlnOpticsGroupName #8\n_rlnTomoTiltSeriesPixelSize #9\n")
        fh.write("_rlnTomoSizeX #10\n_rlnTomoSizeY #11\n_rlnTomoSizeZ #12\n_rlnTomoFrameCount #13\n")
        fh.write(f"TS_01 {dummy_ts_mrc} {ts_star} 300.0 2.7 0.07 -1.0 opticsGroup1 {angpix:.4f} 256 256 128 {n_frames}\n")

    stk_path = os.path.join(st_dir, "part_0001.mrcs")
    write_mrc(stk_path, [[[0.0] * box for _ in range(box)] for _ in range(n_frames)], angpix=angpix, is_stack=True)

    part_star = os.path.join(work, "particles.star")
    with open(part_star, "w") as fh:
        fh.write("\n# version 50001\n\ndata_general\n\n_rlnTomoSubTomosAre2DStacks 1\n")
        fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n_rlnSphericalAberration #3\n")
        fh.write("_rlnVoltage #4\n_rlnTomoTiltSeriesPixelSize #5\n_rlnCtfDataAreCtfPremultiplied #6\n")
        fh.write("_rlnImageDimensionality #7\n_rlnTomoSubtomogramBinning #8\n_rlnImagePixelSize #9\n")
        fh.write("_rlnImageSize #10\n_rlnAmplitudeContrast #11\n")
        fh.write(f"1 opticsGroup1 2.7 300.0 {angpix:.4f} 0 2 1.0 {angpix:.4f} {box} 0.07\n")
        fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
        fh.write("_rlnTomoName #1\n_rlnTomoParticleId #2\n_rlnTomoParticleName #3\n")
        fh.write("_rlnCoordinateX #4\n_rlnCoordinateY #5\n_rlnCoordinateZ #6\n")
        fh.write("_rlnOriginXAngst #7\n_rlnOriginYAngst #8\n_rlnOriginZAngst #9\n")
        fh.write("_rlnAngleRot #10\n_rlnAngleTilt #11\n_rlnAnglePsi #12\n")
        fh.write("_rlnTomoVisibleFrames #13\n_rlnOpticsGroup #14\n_rlnImageName #15\n_rlnRandomSubset #16\n")
        fh.write(f"TS_01 1 TS_01/1 128.0 128.0 64.0 0.0 0.0 0.0 0.0 0.0 0.0 [1,1,1] 1 {stk_path} 1\n")

    out_star = os.path.join(work, "expanded_2d.star")
    run_cmd(
        [
            os.path.join(bin_dir, "relion_pseudotomo_expansion"),
            "--particles", part_star,
            "--tomograms", tomos_star,
            "--motion", "",
            "--o", out_star,
        ],
        cwd=work,
    )
    _, rows = parse_star_table(out_star, "data_particles")
    assert len(rows) == 3, f"Expected 3 expanded tilt rows, got {len(rows)}"
    indices = []
    for row in rows:
        img = row["_rlnImageName"]
        assert "@" in img, f"Missing '@' stack separator in {img}"
        prefix, tail = img.split("@", 1)
        assert prefix.isdigit(), f"Non-numeric stack index prefix in {img}"
        idx_val = int(prefix)
        assert idx_val >= 1, f"0-based stack index detected: {img}"
        assert tail == stk_path, f"Unexpected stack path in {img}"
        indices.append(idx_val)
    assert indices == [1, 2, 3], f"Expected 1-based stack indices [1, 2, 3], got {indices}"
    print("[stock_bugs] PASS: STOCK-S1-37 (pseudotomo_expansion 1-based indices [1, 2, 3], never 0@)")


def test_s1_33_tomo_import_coordinates_wildcard(bin_dir, root):
    """i) STOCK-S1-33: relion_tomo_import_coordinates with 2-file *.txt wildcard exits cleanly without hanging."""
    work = os.path.join(root, "s1_33")
    cdir = os.path.join(work, "coords")
    odir = os.path.join(work, "imported")
    os.makedirs(cdir, exist_ok=True)

    with open(os.path.join(cdir, "TS_01.txt"), "w") as fh:
        fh.write("10.0 20.0 30.0\n")
    with open(os.path.join(cdir, "TS_02.txt"), "w") as fh:
        fh.write("40.0 50.0 60.0\n")

    run_cmd(
        [
            os.path.join(bin_dir, "relion_tomo_import_coordinates"),
            "--i", os.path.join(cdir, "*.txt"),
            "--o", odir,
        ],
        cwd=work,
        timeout=15,
    )
    out_star = os.path.join(odir, "particles.star")
    assert os.path.exists(out_star), f"Expected output {out_star}"
    _, rows = parse_star_table(out_star, "data_particles")
    assert len(rows) == 2, f"Expected 2 imported coordinates, got {len(rows)}"
    tomos = sorted(r["_rlnTomoName"] for r in rows)
    assert tomos == ["TS_01", "TS_02"], f"Unexpected imported tomogram names: {tomos}"
    print("[stock_bugs] PASS: STOCK-S1-33 (tomo_import_coordinates *.txt wildcard exited fast with 2 rows)")


def test_s0_02_eer_gain_rot2_amplitude(bin_dir, root):
    """j) STOCK-S0-02: Falcon EER .gain + --gain_rot 2 preserves orientation and exact amplitude (6.0 / 3.0)."""
    work = os.path.join(root, "s0_02")
    eer_dir = os.path.join(work, "eer")
    out_rot2 = os.path.join(work, "rot2") + os.sep
    os.makedirs(eer_dir, exist_ok=True)

    dim = 2048  # EER_2K: 4x faster than 4K on CPU with identical EER/gain math
    half_rows = dim // 2
    n_fr = 3

    # Each 3-byte chunk_4 covers 4 pixels and places 2 electrons (0.5 e-/pixel/frame -> 1.5 e-/pixel over 3 frames)
    chunk_4 = bytes([1, (0x0A & 0x0F) | ((1 & 0x0F) << 4), (1 >> 4) | (0x0A << 4)])
    strip = chunk_4 * ((dim * dim) // 4)

    def make_ifd(next_ifd_off, data_off, data_len):
        entries = [
            (256, 4, 1, dim),
            (257, 4, 1, dim),
            (259, 3, 1, 65000),
            (273, 4, 1, data_off),
            (278, 4, 1, dim),
            (279, 4, 1, data_len),
        ]
        buf = bytearray(struct.pack("<H", len(entries)))
        for t, ty, c, v in entries:
            buf += struct.pack("<HHII", t, ty, c, v)
        buf += struct.pack("<I", next_ifd_off)
        return bytes(buf)

    ifd_size = 2 + 6 * 12 + 4
    hdr_size = 8 + n_fr * ifd_size
    eer_path = os.path.join(eer_dir, "synth.eer")
    with open(eer_path, "wb") as fh:
        fh.write(struct.pack("<2sHI", b"II", 42, 8))
        for f in range(n_fr):
            nxt = (8 + (f + 1) * ifd_size) if (f + 1) < n_fr else 0
            fh.write(make_ifd(nxt, hdr_size + f * len(strip), len(strip)))
        for _ in range(n_fr):
            fh.write(strip)
        fh.write(b"\x00" * 64)

    # Float32 Falcon .gain TIFF: top half (y < 1024) = 2.0, bottom half (y >= 1024) = 4.0
    half_pixels = half_rows * dim
    gb = struct.pack("<f", 2.0) * half_pixels + struct.pack("<f", 4.0) * half_pixels
    g_entries = [
        (256, 4, 1, dim),
        (257, 4, 1, dim),
        (258, 3, 1, 32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, 8 + 2 + 9 * 12 + 4),
        (278, 4, 1, dim),
        (279, 4, 1, len(gb)),
        (339, 3, 1, 3),
    ]
    gain_path = os.path.join(eer_dir, "test.gain")
    with open(gain_path, "wb") as fh:
        fh.write(struct.pack("<2sHIH", b"II", 42, 8, len(g_entries)))
        for t, ty, c, v in g_entries:
            fh.write(struct.pack("<HHII", t, ty, c, v))
        fh.write(struct.pack("<I", 0))
        fh.write(gb)

    mov_star = os.path.join(eer_dir, "eer_mov.star")
    with open(mov_star, "w") as fh:
        fh.write("\ndata_optics\n\nloop_\n")
        fh.write("_rlnOpticsGroup #1\n_rlnMicrographOriginalPixelSize #2\n")
        fh.write("_rlnVoltage #3\n_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n")
        fh.write("1 1.0 300.0 2.7 0.1\n")
        fh.write("\ndata_movies\n\nloop_\n")
        fh.write("_rlnMicrographMovieName #1\n_rlnOpticsGroup #2\n")
        fh.write(f"{eer_path} 1\n")

    run_cmd(
        [
            os.path.join(bin_dir, "relion_run_motioncorr"),
            "--i", mov_star,
            "--o", out_rot2,
            "--use_own",
            "--j", "2",
            "--eer_grouping", "1",
            "--eer_upsampling", "1",
            "--gainref", gain_path,
            "--gain_rot", "2",
            "--patch_x", "1",
            "--patch_y", "1",
        ],
        cwd=work,
        timeout=60,
    )

    mrcs = glob.glob(os.path.join(out_rot2, "**", "synth.mrc"), recursive=True)
    assert mrcs, f"Expected motion-corrected synth.mrc under {out_rot2}"
    with open(mrcs[0], "rb") as fh:
        hdr = fh.read(1024)
        nx, ny, nz = struct.unpack("<iii", hdr[:12])
        assert (nx, ny, nz) == (dim, dim, 1), f"Unexpected MRC dims {(nx, ny, nz)}"
        vals = array.array("f")
        vals.frombytes(fh.read(dim * dim * 4))

    top_mean = sum(vals[:half_pixels]) / half_pixels
    bot_mean = sum(vals[half_pixels:]) / half_pixels
    ratio = top_mean / bot_mean if bot_mean != 0.0 else 0.0

    # 3 frames * 0.5 e-/pix = 1.5 e-/pix; after --gain_rot 2: top=4.0 -> 6.00, bot=2.0 -> 3.00
    assert abs(top_mean - 6.0) < 0.15 and abs(bot_mean - 3.0) < 0.15 and abs(ratio - 2.0) < 0.05, (
        f"STOCK-S0-02 Falcon .gain --gain_rot 2 mismatch: "
        f"top_mean={top_mean:.4f} (expected ~6.00), bot_mean={bot_mean:.4f} (expected ~3.00), "
        f"ratio={ratio:.4f} (expected ~2.00)"
    )
    print(
        f"[stock_bugs] PASS: STOCK-S0-02 (EER .gain --gain_rot 2: "
        f"top_mean={top_mean:.4f}, bot_mean={bot_mean:.4f}, ratio={ratio:.4f})"
    )


def main():
    bin_dir = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="relion_cli_stock_w3_") as tmp:
        test_s0_03_sym_expand_dir_collision(bin_dir, tmp)
        test_s1_10_star_handler_copy_and_center(bin_dir, tmp)
        test_s1_18_preprocess_3d_recenter_origin_z(bin_dir, tmp)
        test_s1_20_schemer_numeric_literal_i2(bin_dir, tmp)
        test_s1_06_reconstruct_noise_1og(bin_dir, tmp)
        test_s1_15_zero_arg_guards(bin_dir, tmp)
        test_s1_23_tomo_help_unset_home(bin_dir, tmp)
        test_s1_37_pseudotomo_expansion_1based(bin_dir, tmp)
        test_s1_33_tomo_import_coordinates_wildcard(bin_dir, tmp)
        test_s0_02_eer_gain_rot2_amplitude(bin_dir, tmp)
    print("[stock_bugs] ALL 10 WAVE-3 STOCK REGRESSION CLI CHECKS PASSED")


if __name__ == "__main__":
    main()
