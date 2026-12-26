# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Unit tests for v5.1.0 Wave 2B Warp fixes: NEON-S1-07, NEON-S1-08, NEON-S2-15, PERF-12, NEON-S3-04."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from warp.__main__ import build_parser
from warp.env_probe import GpuDeviceInfo, WarpCapabilities, _sanitized_env
from warp.extract import _stage_per_micrograph_coord_stars, run_extract
from warp.import_polish import run_import_polish
from warp.motion_ctf import run_ctf, run_motion_ctf
from warp.perf_io import _query_max_gpu_used_mib
from warp.star_io import (
    StarBlock,
    _tokenize_star_line,
    make_default_optics_block,
    read_star_blocks,
    write_star_blocks,
)
from warp.xml_bridge import write_minimal_warp_movie_xml


def _write_dummy_mrcs(path: Path, n_particles: int, box: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0], hdr[1], hdr[2], hdr[3] = box, box, n_particles, 2  # float32
    path.write_bytes(hdr.tobytes() + np.zeros((n_particles, box, box), dtype=np.float32).tobytes())


def _write_dummy_mrc_2d(path: Path, nx: int = 32, ny: int = 32, nz: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0], hdr[1], hdr[2], hdr[3] = nx, ny, nz, 2  # float32
    path.write_bytes(hdr.tobytes() + np.zeros((nz, ny, nx), dtype=np.float32).tobytes())


class TestWarpAuditFixes(unittest.TestCase):
    def test_perf12_tokenize_star_line_fast_path_equivalence(self) -> None:
        cases = [
            "000001@Extract/job005/Particles/mic01.mrcs 1024.5 2048.25 2 15000.0 14800.0 35.0",
            "   padded   tabs\t\tand   spaces  ",
            'opticsGroup1 1 300.0 "my group name" [0.0, 0.1, -0.2] 2.7',
            "single_tok 'quoted with spaces' [1.0 2.0 3.0]",
            "_rlnCoordinateX #1",
            "",
            "   ",
        ]
        # Reference slow loop matching original implementation
        def _ref_tokenize(line: str) -> list[str]:
            tokens: list[str] = []
            i = 0
            n = len(line)
            while i < n:
                while i < n and line[i].isspace():
                    i += 1
                if i >= n:
                    break
                ch = line[i]
                if ch in ('"', "'"):
                    quote = ch
                    j = i + 1
                    while j < n and line[j] != quote:
                        j += 1
                    tokens.append(line[i + 1 : j])
                    i = j + 1 if j < n else n
                elif ch == "[":
                    j = i + 1
                    while j < n and line[j] != "]":
                        j += 1
                    tokens.append(line[i : min(j + 1, n)])
                    i = j + 1 if j < n else n
                else:
                    j = i
                    while j < n and not line[j].isspace():
                        j += 1
                    tokens.append(line[i:j])
                    i = j
            return tokens

        for line in cases:
            self.assertEqual(_tokenize_star_line(line), _ref_tokenize(line), msg=f"Mismatch for {line!r}")

    def test_neon_s3_04_dotnet_diagnostics_disabled_and_nvidia_smi_respects_cvd(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DOTNET_EnableDiagnostics", None)
            env = _sanitized_env()
            self.assertEqual(env.get("DOTNET_EnableDiagnostics"), "0")

        # Empty / NoDevFiles CUDA_VISIBLE_DEVICES must short-circuit to 0.0 without calling nvidia-smi
        for empty_val in ("", "NoDevFiles", "none", "-1"):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": empty_val}):
                with mock.patch("warp.perf_io.subprocess.run") as mock_run:
                    self.assertEqual(_query_max_gpu_used_mib(), 0.0)
                    mock_run.assert_not_called()

        # Explicit CUDA_VISIBLE_DEVICES must pass -i <devs> to nvidia-smi
        fake_proc = subprocess.CompletedProcess(["nvidia-smi"], 0, stdout="1234\n567\n", stderr="")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1, 3"}):
            with mock.patch("warp.perf_io.shutil.which", return_value="/usr/bin/nvidia-smi"):
                with mock.patch("warp.perf_io.subprocess.run", return_value=fake_proc) as mock_run:
                    val = _query_max_gpu_used_mib()
                    self.assertAlmostEqual(val, 1234.0)
                    cmd = mock_run.call_args[0][0]
                    self.assertIn("-i", cmd)
                    self.assertEqual(cmd[cmd.index("-i") + 1], "1,3")

    def test_neon_s1_07_and_s1_08_extract_multi_optics_and_reextract_recentering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            warp_meta = root / "MotionCorr" / "job002" / "warp_meta"
            warp_meta.mkdir(parents=True)
            (warp_meta / "warp_frameseries.settings").write_text("<Settings/>", encoding="utf-8")
            write_minimal_warp_movie_xml(warp_meta / "mic_og1.xml", pixel_size=1.5)
            write_minimal_warp_movie_xml(warp_meta / "mic_og2.xml", pixel_size=1.5)

            # Multi-optics micrographs.star (AFIS OG1 & OG2, uniform pixel size 1.5 A/px)
            opt_blk = StarBlock(
                name="optics",
                columns=[
                    "_rlnOpticsGroupName",
                    "_rlnOpticsGroup",
                    "_rlnMicrographOriginalPixelSize",
                    "_rlnMicrographPixelSize",
                    "_rlnVoltage",
                    "_rlnSphericalAberration",
                    "_rlnAmplitudeContrast",
                    "_rlnBeamTiltX",
                    "_rlnBeamTiltY",
                ],
                rows=[
                    {
                        "_rlnOpticsGroupName": "opticsGroup1",
                        "_rlnOpticsGroup": "1",
                        "_rlnMicrographOriginalPixelSize": "1.500000",
                        "_rlnMicrographPixelSize": "1.500000",
                        "_rlnVoltage": "300.000000",
                        "_rlnSphericalAberration": "2.700000",
                        "_rlnAmplitudeContrast": "0.100000",
                        "_rlnBeamTiltX": "0.10",
                        "_rlnBeamTiltY": "-0.05",
                    },
                    {
                        "_rlnOpticsGroupName": "opticsGroup2",
                        "_rlnOpticsGroup": "2",
                        "_rlnMicrographOriginalPixelSize": "1.500000",
                        "_rlnMicrographPixelSize": "1.500000",
                        "_rlnVoltage": "300.000000",
                        "_rlnSphericalAberration": "2.700000",
                        "_rlnAmplitudeContrast": "0.100000",
                        "_rlnBeamTiltX": "-0.42",
                        "_rlnBeamTiltY": "0.33",
                    },
                ],
            )
            mics_star = root / "MotionCorr" / "job002" / "corrected_micrographs.star"
            write_star_blocks(
                mics_star,
                [
                    opt_blk,
                    StarBlock(
                        name="micrographs",
                        columns=["_rlnMicrographName", "_rlnOpticsGroup"],
                        rows=[
                            {"_rlnMicrographName": "MotionCorr/job002/Movies/mic_og1.mrc", "_rlnOpticsGroup": "1"},
                            {"_rlnMicrographName": "MotionCorr/job002/Movies/mic_og2.mrc", "_rlnOpticsGroup": "2"},
                        ],
                    ),
                ],
            )

            # Input particles.star with non-zero origins:
            # mic_px = 1.5 A/px: ox=4.0 A -> dx = round(4.0/1.5) = 3 px, x_new = 100 - 3 = 97, ox_res = 4.0 - 4.5 = -0.5 A
            #                    oy=-2.0 A -> dy = round(-2.0/1.5) = -1 px, y_new = 200 - (-1) = 201, oy_res = -2.0 - (-1.5) = -0.5 A
            in_parts = root / "in_particles.star"
            write_star_blocks(
                in_parts,
                [
                    opt_blk,
                    StarBlock(
                        name="particles",
                        columns=[
                            "_rlnCoordinateX",
                            "_rlnCoordinateY",
                            "_rlnOriginXAngst",
                            "_rlnOriginYAngst",
                            "_rlnMicrographName",
                            "_rlnOpticsGroup",
                        ],
                        rows=[
                            {
                                "_rlnCoordinateX": "100.0",
                                "_rlnCoordinateY": "200.0",
                                "_rlnOriginXAngst": "4.0",
                                "_rlnOriginYAngst": "-2.0",
                                "_rlnMicrographName": "MotionCorr/job002/Movies/mic_og1.mrc",
                                "_rlnOpticsGroup": "1",
                            },
                            {
                                "_rlnCoordinateX": "300.0",
                                "_rlnCoordinateY": "400.0",
                                "_rlnOriginXAngst": "-3.5",
                                "_rlnOriginYAngst": "2.2",
                                "_rlnMicrographName": "MotionCorr/job002/Movies/mic_og2.mrc",
                                "_rlnOpticsGroup": "2",
                            },
                        ],
                    ),
                ],
            )

            # Mock WarpTools fs_export_particles faithfully:
            # - Subtracts _rlnOriginXAngst/_rlnOriginYAngst / mic_px whenever --dont_center is NOT in cmd
            # - Rounds emitted _rlnCoordinateX/Y to F3 (matching WarpTools C# output)
            # - Strips _rlnOrigin* and hardcodes _rlnOpticsGroup="1"
            observed_cmds: list[list[str]] = []
            observed_staged_cols: list[list[str]] = []

            def fake_run_subproc(cmd, env=None, **_kwargs):
                observed_cmds.append(list(cmd))
                coord_dir = Path(cmd[cmd.index("--input") + 1])
                star_out = Path(cmd[cmd.index("--output") + 1])
                box = int(cmd[cmd.index("--box") + 1])
                mic_px_cmd = float(cmd[cmd.index("--angpix_coords") + 1])
                dont_center_cmd = "--dont_center" in cmd
                rows_out = []
                for sf in sorted(coord_dir.glob("*_coords.star")):
                    st = sf.name[: -len("_coords.star")]
                    cblks = read_star_blocks(sf)
                    ctbl = next(iter(cblks.values()))
                    observed_staged_cols.append(list(ctbl.columns))
                    _write_dummy_mrcs(warp_meta / "particles" / f"{st}.mrcs", len(ctbl.rows), box=box)
                    for idx, r in enumerate(ctbl.rows, start=1):
                        cx = float(r["_rlnCoordinateX"])
                        cy = float(r["_rlnCoordinateY"])
                        if not dont_center_cmd and (
                            "_rlnOriginXAngst" in ctbl.columns or "_rlnOriginYAngst" in ctbl.columns
                        ):
                            cx -= float(r.get("_rlnOriginXAngst", "0") or 0.0) / mic_px_cmd
                            cy -= float(r.get("_rlnOriginYAngst", "0") or 0.0) / mic_px_cmd
                        rows_out.append(
                            {
                                "_rlnCoordinateX": f"{cx:.3f}",
                                "_rlnCoordinateY": f"{cy:.3f}",
                                "_rlnImageName": f"{idx:06d}@particles/{st}.mrcs",
                                "_rlnMicrographName": f"{st}.mrc",
                                "_rlnOpticsGroup": "1",  # WarpTools always hardcodes "1"!
                                "_rlnDefocusU": "15000.0",
                                "_rlnDefocusV": "14800.0",
                                "_rlnDefocusAngle": "30.0",
                                "_rlnCtfMaxResolution": "3.5",
                            }
                        )
                write_star_blocks(
                    star_out,
                    [
                        StarBlock(
                            name="particles",
                            columns=list(rows_out[0].keys()),
                            rows=rows_out,
                        )
                    ],
                )
                return subprocess.CompletedProcess(cmd, 0)

            fake_caps = WarpCapabilities(
                warp_tools="/fake/WarpTools",
                has_task_dir=False,
                has_gain_fix=True,
                gpus=[GpuDeviceInfo(0, 0, "FakeGPU", 24000, 23000)],
            )

            # 1) Normal --coords extraction on multi-optics AFIS micrographs (NEON-S1-07)
            coords_star = root / "coords_only.star"
            write_star_blocks(
                coords_star,
                [
                    StarBlock(
                        name="particles",
                        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnMicrographName"],
                        rows=[
                            {"_rlnCoordinateX": "50.0", "_rlnCoordinateY": "60.0", "_rlnMicrographName": "MotionCorr/job002/Movies/mic_og1.mrc"},
                            {"_rlnCoordinateX": "70.0", "_rlnCoordinateY": "80.0", "_rlnMicrographName": "MotionCorr/job002/Movies/mic_og2.mrc"},
                        ],
                    )
                ],
            )
            out_coords = root / "Extract_coords"
            with mock.patch("warp.extract.probe_warp_environment", return_value=fake_caps), \
                 mock.patch("warp.extract.ensure_warp_runtime_ready"), \
                 mock.patch("warp.extract.run_subprocess_checked", side_effect=fake_run_subproc):
                rc = run_extract(
                    argparse.Namespace(
                        in_mics=str(mics_star),
                        in_coords=str(coords_star),
                        in_particles=None,
                        out_dir=str(out_coords),
                        source="movie",
                        warp_meta_dir=str(warp_meta),
                        box_size=16,
                        diameter=100.0,
                        angpix_out=None,
                        rescale=-1,
                        flip_phases=False,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=False,
                        keep_ctf=False,
                        skip_first=0,
                        skip_last=0,
                        gain_safe_stage="auto",
                        scratch_max_gb=None,
                        scratch_min_free_gb=None,
                        nr_threads=1,
                        warp_bin=None,
                        gpu="0",
                        perdevice=1,
                        scratch_dir=None,
                        pipeline_control=None,
                        only_do_unfinished=False,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                )
            self.assertEqual(rc, 0)
            out_blks = read_star_blocks(out_coords / "particles.star")
            og_map = {Path(r["_rlnMicrographName"]).stem: r["_rlnOpticsGroup"] for r in out_blks["particles"].rows}
            self.assertEqual(og_map["mic_og1"], "1")
            self.assertEqual(og_map["mic_og2"], "2")

            # 2) --reextract WITH recentering (NEON-S1-07 + NEON-S1-08)
            observed_cmds.clear()
            observed_staged_cols.clear()
            out_rec = root / "Extract_recenter"
            with mock.patch("warp.extract.probe_warp_environment", return_value=fake_caps), \
                 mock.patch("warp.extract.ensure_warp_runtime_ready"), \
                 mock.patch("warp.extract.run_subprocess_checked", side_effect=fake_run_subproc):
                rc = run_extract(
                    argparse.Namespace(
                        in_mics=str(mics_star),
                        in_coords=None,
                        in_particles=str(in_parts),
                        out_dir=str(out_rec),
                        source="movie",
                        warp_meta_dir=str(warp_meta),
                        box_size=16,
                        diameter=100.0,
                        angpix_out=None,
                        rescale=-1,
                        flip_phases=False,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=False,
                        keep_ctf=False,
                        skip_first=0,
                        skip_last=0,
                        gain_safe_stage="auto",
                        scratch_max_gb=None,
                        scratch_min_free_gb=None,
                        nr_threads=1,
                        warp_bin=None,
                        gpu="0",
                        perdevice=1,
                        scratch_dir=None,
                        pipeline_control=None,
                        only_do_unfinished=False,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                )
            self.assertEqual(rc, 0)
            self.assertTrue(observed_cmds)
            self.assertIn("--dont_center", observed_cmds[-1])
            for scols in observed_staged_cols:
                for forbidden in ("_rlnOriginXAngst", "_rlnOriginYAngst", "_rlnOriginX", "_rlnOriginY"):
                    self.assertNotIn(forbidden, scols)
            rec_rows = {Path(r["_rlnMicrographName"]).stem: r for r in read_star_blocks(out_rec / "particles.star")["particles"].rows}
            self.assertEqual(rec_rows["mic_og1"]["_rlnOpticsGroup"], "1")
            self.assertEqual(rec_rows["mic_og2"]["_rlnOpticsGroup"], "2")
            self.assertAlmostEqual(float(rec_rows["mic_og1"]["_rlnCoordinateX"]), 97.0, places=4)
            self.assertAlmostEqual(float(rec_rows["mic_og1"]["_rlnCoordinateY"]), 201.0, places=4)
            self.assertAlmostEqual(float(rec_rows["mic_og1"]["_rlnOriginXAngst"]), -0.5, places=4)
            self.assertAlmostEqual(float(rec_rows["mic_og1"]["_rlnOriginYAngst"]), -0.5, places=4)
            # mic_og2: ox=-3.5/1.5=-2.333 -> dx=-2 -> x_new=302, ox_new=-0.5; oy=2.2/1.5=1.466 -> dy=1 -> y_new=399, oy_new=0.7
            self.assertAlmostEqual(float(rec_rows["mic_og2"]["_rlnCoordinateX"]), 302.0, places=4)
            self.assertAlmostEqual(float(rec_rows["mic_og2"]["_rlnCoordinateY"]), 399.0, places=4)
            self.assertAlmostEqual(float(rec_rows["mic_og2"]["_rlnOriginXAngst"]), -0.5, places=4)
            self.assertAlmostEqual(float(rec_rows["mic_og2"]["_rlnOriginYAngst"]), 0.7, places=4)

            # 3) --reextract WITH --dont_center preserves coords AND original origins
            observed_cmds.clear()
            observed_staged_cols.clear()
            out_nocenter = root / "Extract_dont_center"
            with mock.patch("warp.extract.probe_warp_environment", return_value=fake_caps), \
                 mock.patch("warp.extract.ensure_warp_runtime_ready"), \
                 mock.patch("warp.extract.run_subprocess_checked", side_effect=fake_run_subproc):
                rc = run_extract(
                    argparse.Namespace(
                        in_mics=str(mics_star),
                        in_coords=None,
                        in_particles=str(in_parts),
                        out_dir=str(out_nocenter),
                        source="movie",
                        warp_meta_dir=str(warp_meta),
                        box_size=16,
                        diameter=100.0,
                        angpix_out=None,
                        rescale=-1,
                        flip_phases=False,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=True,
                        keep_ctf=False,
                        skip_first=0,
                        skip_last=0,
                        gain_safe_stage="auto",
                        scratch_max_gb=None,
                        scratch_min_free_gb=None,
                        nr_threads=1,
                        warp_bin=None,
                        gpu="0",
                        perdevice=1,
                        scratch_dir=None,
                        pipeline_control=None,
                        only_do_unfinished=False,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                )
            self.assertEqual(rc, 0)
            self.assertTrue(observed_cmds)
            self.assertIn("--dont_center", observed_cmds[-1])
            for scols in observed_staged_cols:
                for forbidden in ("_rlnOriginXAngst", "_rlnOriginYAngst", "_rlnOriginX", "_rlnOriginY"):
                    self.assertNotIn(forbidden, scols)
            nc_rows = {Path(r["_rlnMicrographName"]).stem: r for r in read_star_blocks(out_nocenter / "particles.star")["particles"].rows}
            self.assertAlmostEqual(float(nc_rows["mic_og1"]["_rlnCoordinateX"]), 100.0, places=4)
            self.assertAlmostEqual(float(nc_rows["mic_og1"]["_rlnCoordinateY"]), 200.0, places=4)
            self.assertAlmostEqual(float(nc_rows["mic_og1"]["_rlnOriginXAngst"]), 4.0, places=4)
            self.assertAlmostEqual(float(nc_rows["mic_og1"]["_rlnOriginYAngst"]), -2.0, places=4)

            # 4) --only_do_unfinished skips WarpTools when stacks & particles.star are already complete (NEON-S2-15)
            with mock.patch("warp.extract.probe_warp_environment", return_value=fake_caps), \
                 mock.patch("warp.extract.ensure_warp_runtime_ready"), \
                 mock.patch("warp.extract.run_subprocess_checked") as mock_sub:
                rc = run_extract(
                    argparse.Namespace(
                        in_mics=str(mics_star),
                        in_coords=None,
                        in_particles=str(in_parts),
                        out_dir=str(out_rec),
                        source="movie",
                        warp_meta_dir=str(warp_meta),
                        box_size=16,
                        diameter=100.0,
                        angpix_out=None,
                        rescale=-1,
                        flip_phases=False,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=False,
                        keep_ctf=False,
                        skip_first=0,
                        skip_last=0,
                        gain_safe_stage="auto",
                        scratch_max_gb=None,
                        scratch_min_free_gb=None,
                        nr_threads=1,
                        warp_bin=None,
                        gpu="0",
                        perdevice=1,
                        scratch_dir=None,
                        pipeline_control=None,
                        only_do_unfinished=True,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                )
            self.assertEqual(rc, 0)
            mock_sub.assert_not_called()

    def test_neon_p1_02_extract_edge_particle_drop_coordinate_matching(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            warp_meta = root / "MotionCorr" / "job002" / "warp_meta"
            warp_meta.mkdir(parents=True)
            (warp_meta / "warp_frameseries.settings").write_text("<Settings/>", encoding="utf-8")
            write_minimal_warp_movie_xml(warp_meta / "mic_edge.xml", pixel_size=1.5)

            opt_blk = StarBlock(
                name="optics",
                columns=[
                    "_rlnOpticsGroupName",
                    "_rlnOpticsGroup",
                    "_rlnMicrographOriginalPixelSize",
                    "_rlnMicrographPixelSize",
                    "_rlnVoltage",
                    "_rlnSphericalAberration",
                    "_rlnAmplitudeContrast",
                ],
                rows=[
                    {
                        "_rlnOpticsGroupName": "opticsGroup1",
                        "_rlnOpticsGroup": "1",
                        "_rlnMicrographOriginalPixelSize": "1.500000",
                        "_rlnMicrographPixelSize": "1.500000",
                        "_rlnVoltage": "300.000000",
                        "_rlnSphericalAberration": "2.700000",
                        "_rlnAmplitudeContrast": "0.100000",
                    },
                    {
                        "_rlnOpticsGroupName": "opticsGroup2",
                        "_rlnOpticsGroup": "2",
                        "_rlnMicrographOriginalPixelSize": "1.500000",
                        "_rlnMicrographPixelSize": "1.500000",
                        "_rlnVoltage": "300.000000",
                        "_rlnSphericalAberration": "2.700000",
                        "_rlnAmplitudeContrast": "0.100000",
                    },
                ],
            )
            mics_star = root / "MotionCorr" / "job002" / "corrected_micrographs.star"
            write_star_blocks(
                mics_star,
                [
                    opt_blk,
                    StarBlock(
                        name="micrographs",
                        columns=["_rlnMicrographName", "_rlnOpticsGroup"],
                        rows=[
                            {"_rlnMicrographName": "MotionCorr/job002/Movies/mic_edge.mrc", "_rlnOpticsGroup": "1"},
                        ],
                    ),
                ],
            )

            # N = 3 staged particles on one micrograph; particle 0 is near the edge and will be dropped by WarpTools.
            # Include fractional coordinates to also verify exact staged coordinate restoration (no F3 rounding loss).
            in_parts = root / "in_particles_edge.star"
            write_star_blocks(
                in_parts,
                [
                    opt_blk,
                    StarBlock(
                        name="particles",
                        columns=[
                            "_rlnCoordinateX",
                            "_rlnCoordinateY",
                            "_rlnOriginXAngst",
                            "_rlnOriginYAngst",
                            "_rlnMicrographName",
                            "_rlnOpticsGroup",
                        ],
                        rows=[
                            {
                                "_rlnCoordinateX": "4.000000",
                                "_rlnCoordinateY": "6.000000",
                                "_rlnOriginXAngst": "1.200000",
                                "_rlnOriginYAngst": "-0.900000",
                                "_rlnMicrographName": "MotionCorr/job002/Movies/mic_edge.mrc",
                                "_rlnOpticsGroup": "1",
                            },
                            {
                                "_rlnCoordinateX": "100.123456",
                                "_rlnCoordinateY": "200.654321",
                                "_rlnOriginXAngst": "4.000000",
                                "_rlnOriginYAngst": "-2.000000",
                                "_rlnMicrographName": "MotionCorr/job002/Movies/mic_edge.mrc",
                                "_rlnOpticsGroup": "2",
                            },
                            {
                                "_rlnCoordinateX": "300.250000",
                                "_rlnCoordinateY": "400.750000",
                                "_rlnOriginXAngst": "-3.500000",
                                "_rlnOriginYAngst": "2.200000",
                                "_rlnMicrographName": "MotionCorr/job002/Movies/mic_edge.mrc",
                                "_rlnOpticsGroup": "2",
                            },
                        ],
                    ),
                ],
            )

            observed_cmds: list[list[str]] = []
            observed_staged_cols: list[list[str]] = []

            def fake_run_drop_first(cmd, env=None, **_kwargs):
                observed_cmds.append(list(cmd))
                coord_dir = Path(cmd[cmd.index("--input") + 1])
                star_out = Path(cmd[cmd.index("--output") + 1])
                box = int(cmd[cmd.index("--box") + 1])
                mic_px_cmd = float(cmd[cmd.index("--angpix_coords") + 1])
                dont_center_cmd = "--dont_center" in cmd
                rows_out = []
                for sf in sorted(coord_dir.glob("*_coords.star")):
                    st = sf.name[: -len("_coords.star")]
                    cblks = read_star_blocks(sf)
                    ctbl = next(iter(cblks.values()))
                    observed_staged_cols.append(list(ctbl.columns))
                    # Simulate WarpTools dropping the FIRST edge particle (K = N - 1 exported rows)
                    surviving = ctbl.rows[1:]
                    _write_dummy_mrcs(warp_meta / "particles" / f"{st}.mrcs", len(surviving), box=box)
                    for idx, r in enumerate(surviving, start=1):
                        cx = float(r["_rlnCoordinateX"])
                        cy = float(r["_rlnCoordinateY"])
                        if not dont_center_cmd and (
                            "_rlnOriginXAngst" in ctbl.columns or "_rlnOriginYAngst" in ctbl.columns
                        ):
                            cx -= float(r.get("_rlnOriginXAngst", "0") or 0.0) / mic_px_cmd
                            cy -= float(r.get("_rlnOriginYAngst", "0") or 0.0) / mic_px_cmd
                        rows_out.append(
                            {
                                "_rlnCoordinateX": f"{cx:.3f}",
                                "_rlnCoordinateY": f"{cy:.3f}",
                                "_rlnImageName": f"{idx:06d}@particles/{st}.mrcs",
                                "_rlnMicrographName": f"{st}.mrc",
                                "_rlnOpticsGroup": "1",
                                "_rlnDefocusU": "15000.0",
                                "_rlnDefocusV": "14800.0",
                                "_rlnDefocusAngle": "30.0",
                                "_rlnCtfMaxResolution": "3.5",
                            }
                        )
                write_star_blocks(
                    star_out,
                    [StarBlock(name="particles", columns=list(rows_out[0].keys()), rows=rows_out)],
                )
                return subprocess.CompletedProcess(cmd, 0)

            fake_caps = WarpCapabilities(
                warp_tools="/fake/WarpTools",
                has_task_dir=False,
                has_gain_fix=True,
                gpus=[GpuDeviceInfo(0, 0, "FakeGPU", 24000, 23000)],
            )
            out_edge = root / "Extract_edge"
            with mock.patch("warp.extract.probe_warp_environment", return_value=fake_caps), \
                 mock.patch("warp.extract.ensure_warp_runtime_ready"), \
                 mock.patch("warp.extract.run_subprocess_checked", side_effect=fake_run_drop_first):
                rc = run_extract(
                    argparse.Namespace(
                        in_mics=str(mics_star),
                        in_coords=None,
                        in_particles=str(in_parts),
                        out_dir=str(out_edge),
                        source="movie",
                        warp_meta_dir=str(warp_meta),
                        box_size=16,
                        diameter=100.0,
                        angpix_out=None,
                        rescale=-1,
                        flip_phases=False,
                        dont_invert=False,
                        dont_normalize=False,
                        dont_center=False,
                        keep_ctf=False,
                        skip_first=0,
                        skip_last=0,
                        gain_safe_stage="auto",
                        scratch_max_gb=None,
                        scratch_min_free_gb=None,
                        nr_threads=1,
                        warp_bin=None,
                        gpu="0",
                        perdevice=1,
                        scratch_dir=None,
                        pipeline_control=None,
                        only_do_unfinished=False,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                )
            self.assertEqual(rc, 0)
            self.assertIn("--dont_center", observed_cmds[-1])
            for scols in observed_staged_cols:
                for forbidden in ("_rlnOriginXAngst", "_rlnOriginYAngst", "_rlnOriginX", "_rlnOriginY"):
                    self.assertNotIn(forbidden, scols)

            out_rows = read_star_blocks(out_edge / "particles.star")["particles"].rows
            self.assertEqual(len(out_rows), 2)
            # Surviving particle 1 (staged idx 1): x=100.123456-3=97.123456, y=200.654321+1=201.654321, ox=-0.5, oy=-0.5, og=2
            self.assertEqual(out_rows[0]["_rlnOpticsGroup"], "2")
            self.assertAlmostEqual(float(out_rows[0]["_rlnCoordinateX"]), 97.123456, places=6)
            self.assertAlmostEqual(float(out_rows[0]["_rlnCoordinateY"]), 201.654321, places=6)
            self.assertAlmostEqual(float(out_rows[0]["_rlnOriginXAngst"]), -0.5, places=6)
            self.assertAlmostEqual(float(out_rows[0]["_rlnOriginYAngst"]), -0.5, places=6)
            # Surviving particle 2 (staged idx 2): x=300.25+2=302.25, y=400.75-1=399.75, ox=-0.5, oy=0.7, og=2
            self.assertEqual(out_rows[1]["_rlnOpticsGroup"], "2")
            self.assertAlmostEqual(float(out_rows[1]["_rlnCoordinateX"]), 302.25, places=6)
            self.assertAlmostEqual(float(out_rows[1]["_rlnCoordinateY"]), 399.75, places=6)
            self.assertAlmostEqual(float(out_rows[1]["_rlnOriginXAngst"]), -0.5, places=6)
            self.assertAlmostEqual(float(out_rows[1]["_rlnOriginYAngst"]), 0.7, places=6)

    def test_neon_s2_15_import_polish_multi_optics_and_eer_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            warp_dir = root / "warp_ext"
            avg_dir = warp_dir / "average"
            movies_dir = root / "raw_movies"
            avg_dir.mkdir(parents=True)
            movies_dir.mkdir(parents=True)

            # Two EER movies belonging to opticsGroup 1 and opticsGroup 2
            import tifffile  # type: ignore

            eer_frames = np.zeros((80, 16, 16), dtype=np.uint8)
            for stem in ("mic_a", "mic_b"):
                tifffile.imwrite(str(movies_dir / f"{stem}.eer"), eer_frames)
                _write_dummy_mrc_2d(avg_dir / f"{stem}.mrc", nx=16, ny=16, nz=1)
                write_minimal_warp_movie_xml(warp_dir / f"{stem}.xml", pixel_size=0.83)

            opt_blk = StarBlock(
                name="optics",
                columns=[
                    "_rlnOpticsGroupName",
                    "_rlnOpticsGroup",
                    "_rlnMicrographOriginalPixelSize",
                    "_rlnVoltage",
                    "_rlnSphericalAberration",
                    "_rlnAmplitudeContrast",
                    "_rlnBeamTiltX",
                ],
                rows=[
                    {
                        "_rlnOpticsGroupName": "opticsGroup1",
                        "_rlnOpticsGroup": "1",
                        "_rlnMicrographOriginalPixelSize": "0.830000",
                        "_rlnVoltage": "300.000000",
                        "_rlnSphericalAberration": "2.700000",
                        "_rlnAmplitudeContrast": "0.100000",
                        "_rlnBeamTiltX": "0.15",
                    },
                    {
                        "_rlnOpticsGroupName": "opticsGroup2",
                        "_rlnOpticsGroup": "2",
                        "_rlnMicrographOriginalPixelSize": "0.830000",
                        "_rlnVoltage": "300.000000",
                        "_rlnSphericalAberration": "2.700000",
                        "_rlnAmplitudeContrast": "0.100000",
                        "_rlnBeamTiltX": "-0.25",
                    },
                ],
            )
            in_movies = root / "movies.star"
            write_star_blocks(
                in_movies,
                [
                    opt_blk,
                    StarBlock(
                        name="movies",
                        columns=["_rlnMicrographMovieName", "_rlnOpticsGroup"],
                        rows=[
                            {"_rlnMicrographMovieName": str(movies_dir / "mic_a.eer"), "_rlnOpticsGroup": "1"},
                            {"_rlnMicrographMovieName": str(movies_dir / "mic_b.eer"), "_rlnOpticsGroup": "2"},
                        ],
                    ),
                ],
            )

            out_dir = root / "PolishImport"
            rc = run_import_polish(
                argparse.Namespace(
                    warp_dir=str(warp_dir),
                    movies_dir=str(movies_dir),
                    out_dir=str(out_dir),
                    in_particles=None,
                    in_movies=str(in_movies),
                    gainref="",
                    defect_file="",
                    angpix=0.83,
                    bin_factor=1.0,
                    dose_per_frame=1.2,
                    pre_exposure=0.0,
                    eer_grouping=20,
                    eer_upsampling=2,
                    voltage=None,
                    cs=None,
                    amplitude_contrast=None,
                    n_frames=0,
                    pipeline_control=None,
                    neon_dry_run=False,
                )
            )
            self.assertEqual(rc, 0)
            corr = read_star_blocks(out_dir / "corrected_micrographs.star")
            self.assertEqual(len(corr["optics"].rows), 2)
            self.assertEqual(corr["optics"].rows[1]["_rlnBeamTiltX"], "-0.25")
            og_by_mic = {Path(r["_rlnMicrographName"]).stem: r["_rlnOpticsGroup"] for r in corr["micrographs"].rows}
            self.assertEqual(og_by_mic, {"mic_a": "1", "mic_b": "2"})

            # Check per-micrograph polishing STAR has EER grouping=20, upsampling=2, n_frames=80/20=4,
            # and upsampled _rlnImageSizeX/Y (16 << (2 - 1) = 32) matching RELION C++.
            meta_a = read_star_blocks(out_dir / "Movies" / "mic_a.star")["general"].kv
            self.assertEqual(meta_a["_rlnMicrographEERGrouping"], "20")
            self.assertEqual(meta_a["_rlnMicrographEERUpsampling"], "2")
            self.assertEqual(meta_a["_rlnImageSizeX"], "32")
            self.assertEqual(meta_a["_rlnImageSizeY"], "32")
            self.assertEqual(meta_a["_rlnImageSizeZ"], "4")

            # Also verify --in-movies (multi-optics) + raw Warp 1-OG --in-particles keeps particle optics in sync
            parts_dir = warp_dir / "particles"
            _write_dummy_mrcs(parts_dir / "mic_a.mrcs", n_particles=1, box=16)
            _write_dummy_mrcs(parts_dir / "mic_b.mrcs", n_particles=1, box=16)
            raw_warp_parts = warp_dir / "raw_warp_particles.star"
            write_star_blocks(
                raw_warp_parts,
                [
                    StarBlock(
                        name="optics",
                        columns=[
                            "_rlnOpticsGroupName",
                            "_rlnOpticsGroup",
                            "_rlnVoltage",
                            "_rlnSphericalAberration",
                            "_rlnAmplitudeContrast",
                            "_rlnImagePixelSize",
                            "_rlnImageSize",
                            "_rlnImageDimensionality",
                            "_rlnCtfDataAreCtfPremultiplied",
                        ],
                        rows=[
                            {
                                "_rlnOpticsGroupName": "opticsGroup1",
                                "_rlnOpticsGroup": "1",
                                "_rlnVoltage": "300.000000",
                                "_rlnSphericalAberration": "2.700000",
                                "_rlnAmplitudeContrast": "0.100000",
                                "_rlnImagePixelSize": "1.660000",
                                "_rlnImageSize": "16",
                                "_rlnImageDimensionality": "2",
                                "_rlnCtfDataAreCtfPremultiplied": "0",
                            }
                        ],
                    ),
                    StarBlock(
                        name="particles",
                        columns=["_rlnImageName", "_rlnMicrographName", "_rlnCoordinateX", "_rlnCoordinateY", "_rlnOpticsGroup"],
                        rows=[
                            {
                                "_rlnImageName": "000001@particles/mic_a.mrcs",
                                "_rlnMicrographName": "mic_a.mrc",
                                "_rlnCoordinateX": "5.0",
                                "_rlnCoordinateY": "6.0",
                                "_rlnOpticsGroup": "1",
                            },
                            {
                                "_rlnImageName": "000001@particles/mic_b.mrcs",
                                "_rlnMicrographName": "mic_b.mrc",
                                "_rlnCoordinateX": "7.0",
                                "_rlnCoordinateY": "8.0",
                                "_rlnOpticsGroup": "1",
                            },
                        ],
                    ),
                ],
            )
            out_dir_parts = root / "PolishImportWithParticles"
            rc2 = run_import_polish(
                argparse.Namespace(
                    warp_dir=str(warp_dir),
                    movies_dir=str(movies_dir),
                    out_dir=str(out_dir_parts),
                    in_particles=str(raw_warp_parts),
                    in_movies=str(in_movies),
                    gainref="",
                    defect_file="",
                    angpix=0.83,
                    bin_factor=1.0,
                    dose_per_frame=1.2,
                    pre_exposure=0.0,
                    eer_grouping=20,
                    eer_upsampling=2,
                    voltage=None,
                    cs=None,
                    amplitude_contrast=None,
                    n_frames=0,
                    pipeline_control=None,
                    neon_dry_run=False,
                )
            )
            self.assertEqual(rc2, 0)
            p_out_blks = read_star_blocks(out_dir_parts / "particles.star")
            self.assertEqual(len(p_out_blks["optics"].rows), 2)
            self.assertEqual(p_out_blks["optics"].rows[1]["_rlnBeamTiltX"], "-0.25")
            for orow in p_out_blks["optics"].rows:
                self.assertEqual(orow["_rlnImagePixelSize"], "1.660000")
                self.assertEqual(orow["_rlnImageSize"], "16")
                self.assertEqual(orow["_rlnImageDimensionality"], "2")
                self.assertEqual(orow["_rlnCtfDataAreCtfPremultiplied"], "0")
            og_by_part_mic = {Path(r["_rlnMicrographName"]).stem: r["_rlnOpticsGroup"] for r in p_out_blks["particles"].rows}
            self.assertEqual(og_by_part_mic, {"mic_a": "1", "mic_b": "2"})

    def test_neon_s2_15_only_do_unfinished_cli_and_motion_ctf_skip(self) -> None:
        parser = build_parser()
        for sub_argv in (
            ["motion-ctf", "--i", "m.star", "--o", "out", "--only_do_unfinished"],
            ["preprocess", "--i", "m.star", "--o", "out", "--only_do_unfinished"],
            ["ctf", "--i", "m.star", "--o", "out", "--only_do_unfinished"],
            ["boxnet", "--i", "m.star", "--o", "out", "--only_do_unfinished"],
            ["extract", "--i", "m.star", "--o", "out", "--box-size", "64", "--only_do_unfinished"],
        ):
            ns = parser.parse_args(sub_argv)
            self.assertTrue(ns.only_do_unfinished, msg=f"Failed for {sub_argv}")

        # Verify run_motion_ctf skips WarpTools completely when all XMLs + averages already exist
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mov = root / "Movies" / "m1.mrc"
            _write_dummy_mrc_2d(mov, nx=16, ny=16, nz=4)
            in_movies = root / "movies.star"
            write_star_blocks(
                in_movies,
                [
                    make_default_optics_block(pixel_size=1.0, original_pixel_size=1.0),
                    StarBlock(
                        name="movies",
                        columns=["_rlnMicrographMovieName", "_rlnOpticsGroup"],
                        rows=[{"_rlnMicrographMovieName": str(mov), "_rlnOpticsGroup": "1"}],
                    ),
                ],
            )
            out_dir = root / "MotionCorr_job"
            wmeta = out_dir / "warp_meta"
            (wmeta / "average").mkdir(parents=True)
            _write_dummy_mrc_2d(wmeta / "average" / "m1.mrc", nx=16, ny=16, nz=1)
            write_minimal_warp_movie_xml(wmeta / "m1.xml", pixel_size=1.0)

            fake_caps = WarpCapabilities(
                warp_tools="/fake/WarpTools",
                has_task_dir=False,
                has_gain_fix=True,
                gpus=[GpuDeviceInfo(0, 0, "FakeGPU", 24000, 23000)],
            )
            with mock.patch("warp.motion_ctf.probe_warp_environment", return_value=fake_caps), \
                 mock.patch("warp.motion_ctf.ensure_warp_runtime_ready"), \
                 mock.patch("warp.motion_ctf.run_subprocess_checked") as mock_sub:
                rc = run_motion_ctf(
                    argparse.Namespace(
                        in_movies=str(in_movies),
                        out_dir=str(out_dir),
                        dose_per_frame=1.0,
                        pre_exposure=0.0,
                        bin_factor=1.0,
                        gainref="",
                        gain_rot=0,
                        gain_flip=0,
                        defect_file="",
                        eer_grouping=40,
                        m_grid="5x5x40",
                        c_grid="2x2",
                        c_range_min=30.0,
                        c_range_max=4.0,
                        c_defocus_min=0.5,
                        c_defocus_max=5.0,
                        c_window=512,
                        c_fit_phase=False,
                        out_halves=False,
                        skip_first=0,
                        skip_last=0,
                        mask_ctf=False,
                        boxnet3_model=None,
                        boxnet2_model=None,
                        warp_bin=None,
                        gpu="0",
                        perdevice=1,
                        scratch_dir=None,
                        pipeline_control=None,
                        only_do_unfinished=True,
                        neon_dry_run=False,
                        telemetry_json=None,
                    )
                )
            self.assertEqual(rc, 0)
            mock_sub.assert_not_called()
            self.assertTrue((out_dir / "corrected_micrographs.star").is_file())


if __name__ == "__main__":
    unittest.main()
