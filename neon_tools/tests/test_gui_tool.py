# SPDX-License-Identifier: GPL-2.0-or-later
# Unit tests for neon_tools/gui_tool.py (extracted from scripts/neon_gui_tool.in).
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_NEON_TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if _NEON_TOOLS_DIR not in sys.path:
    sys.path.insert(0, _NEON_TOOLS_DIR)

import gui_tool


class TestGuiToolHelpers(unittest.TestCase):
    def test_resolve_cuda_env_without_existing_cvd(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            env, logical = gui_tool.resolve_cuda_env("0")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(logical, "0")

            env, logical = gui_tool.resolve_cuda_env("1:3")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,3")
            self.assertEqual(logical, "0,1")

            env, logical = gui_tool.resolve_cuda_env("2, 2 0")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,0")
            self.assertEqual(logical, "0,1")

            env, logical = gui_tool.resolve_cuda_env("")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
            self.assertEqual(logical, "0")

    def test_resolve_cuda_env_respects_scheduler_cvd(self) -> None:
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,5,7"}, clear=True):
            env, logical = gui_tool.resolve_cuda_env("0:2")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,7")
            self.assertEqual(logical, "0,1")

            env, logical = gui_tool.resolve_cuda_env("1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5")
            self.assertEqual(logical, "0")

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-aaaa,GPU-bbbb"}, clear=True):
            env, logical = gui_tool.resolve_cuda_env("1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-bbbb")
            self.assertEqual(logical, "0")

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}, clear=True):
            env, logical = gui_tool.resolve_cuda_env("2")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(logical, "0")

    def test_write_output_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            gui_tool.write_output_nodes(out_dir, [])
            self.assertFalse((out_dir / "RELION_OUTPUT_NODES.star").exists())

            nodes = [
                ("External/job001/particles_rebalanced.star", "ParticleGroupMetadata.star.relion"),
                ("External/job001/extra.mrc", "DensityMap.mrc.relion"),
            ]
            gui_tool.write_output_nodes(out_dir, nodes)
            text = (out_dir / "RELION_OUTPUT_NODES.star").read_text()
            self.assertIn("# version 50001", text)
            self.assertIn("data_output_nodes", text)
            self.assertIn("_rlnPipeLineNodeName #1", text)
            self.assertIn("External/job001/particles_rebalanced.star ParticleGroupMetadata.star.relion", text)
            self.assertIn("External/job001/extra.mrc DensityMap.mrc.relion", text)

    def test_derive_half2_and_parsers(self) -> None:
        self.assertEqual(
            gui_tool.derive_half2("Refine3D/job001/run_half1_class001_unfil.mrc"),
            "Refine3D/job001/run_half2_class001_unfil.mrc",
        )
        self.assertEqual(
            gui_tool.derive_half2("Refine3D/job001/run_half2_class001_unfil.mrc"),
            "Refine3D/job001/run_half1_class001_unfil.mrc",
        )
        self.assertEqual(gui_tool.derive_half2("map.mrc"), "")
        self.assertEqual(gui_tool.parse_positive_float("1.06", "--angpix"), 1.06)
        self.assertIsNone(gui_tool.parse_positive_float("-1", "--angpix"))
        self.assertIsNone(gui_tool.parse_positive_float("", "--angpix"))
        with self.assertRaises(ValueError):
            gui_tool.parse_positive_float("nan", "--angpix")
        self.assertEqual(gui_tool.parse_int_or_default("", 15, "--min_particles_per_mic"), 15)
        self.assertEqual(gui_tool.parse_int_or_default("8", 15, "--min_particles_per_mic"), 8)
        self.assertEqual(
            gui_tool.extract_raw_flag(["--o", "External/job001", "--tool=recovar"], ("--o", "--output")),
            "External/job001",
        )


class TestGuiToolDispatch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.fake_bin = self.tmp_path / "bin"
        self.fake_bin.mkdir()
        self._prev_abort = gui_tool._ABORT_CHECK_DIR

    def tearDown(self) -> None:
        gui_tool._ABORT_CHECK_DIR = self._prev_abort
        os.environ.pop("RELION_ABORT_CHECK_DIR", None)
        self._tmp.cleanup()

    def test_recovar_clamps_zdim_2_to_4_and_writes_success(self) -> None:
        out_dir = self.tmp_path / "External" / "job001"
        calls = []

        def fake_run(cmd, env=None):
            calls.append(([str(c) for c in cmd], env))

        with mock.patch.object(gui_tool, "run_cmd", side_effect=fake_run):
            gui_tool.main(
                [
                    "--tool", "recovar",
                    "--o", str(out_dir),
                    "--in_parts", "Refine3D/job010/run_data.star",
                    "--zdim", "2",
                    "--gpu", "0",
                    "--external_job",
                ],
                bin_dir=self.fake_bin,
            )

        self.assertEqual(len(calls), 1)
        cmd, env = calls[0]
        self.assertEqual(cmd[0], str(self.fake_bin / "relion_recovar"))
        self.assertIn("--zdim", cmd)
        self.assertEqual(cmd[cmd.index("--zdim") + 1], "4")
        self.assertIn("--mask", cmd)
        self.assertEqual(cmd[cmd.index("--mask") + 1], "from_halfmaps")
        self.assertIsNotNone(env)
        self.assertTrue((out_dir / "RELION_JOB_EXIT_SUCCESS").exists())

    def test_rebalance_dispatch_and_output_nodes(self) -> None:
        out_dir = self.tmp_path / "External" / "job002"
        calls = []
        with mock.patch.object(gui_tool, "run_cmd", side_effect=lambda cmd, env=None: calls.append([str(c) for c in cmd])):
            gui_tool.main(
                [
                    "--tool", "rebalance",
                    "--o", str(out_dir),
                    "--in_parts", "run_data.star",
                    "--sym", "D2",
                    "--cap_multiplier", "1.25",
                    "--target_n", "50000",
                ],
                bin_dir=self.fake_bin,
            )
        self.assertEqual(len(calls), 1)
        cmd = calls[0]
        self.assertEqual(cmd[:2], [str(self.fake_bin / "relion_neon_diag"), "orient"])
        self.assertIn("--rebalance", cmd)
        self.assertEqual(cmd[cmd.index("--sym") + 1], "D2")
        self.assertEqual(cmd[cmd.index("--target-n") + 1], "50000")
        nodes = (out_dir / "RELION_OUTPUT_NODES.star").read_text()
        self.assertIn("particles_rebalanced.star ParticleGroupMetadata.star.relion", nodes)
        self.assertTrue((out_dir / "RELION_JOB_EXIT_SUCCESS").exists())

    def test_diag_tools_and_csparc2star_dispatch(self) -> None:
        # diag_orient
        calls = []
        with mock.patch.object(gui_tool, "run_cmd", side_effect=lambda cmd, env=None: calls.append([str(c) for c in cmd])):
            gui_tool.main(
                [
                    "--tool", "diag_orient",
                    "--o", str(self.tmp_path / "out_orient"),
                    "--in_3dref", "run_half1_class001_unfil.mrc",
                    "--in_mask", "mask.mrc",
                    "--angpix", "1.06",
                    "--j", "6",
                ],
                bin_dir=self.fake_bin,
            )
            gui_tool.main(
                [
                    "--tool", "diag_class3d",
                    "--o", str(self.tmp_path / "out_c3d"),
                    "--in_parts", "Class3D/job005/run_it025_data.star",
                ],
                bin_dir=self.fake_bin,
            )
            gui_tool.main(
                [
                    "--tool", "diag_scale",
                    "--o", str(self.tmp_path / "out_scale"),
                    "--in_parts", "run_data.star",
                ],
                bin_dir=self.fake_bin,
            )
            gui_tool.main(
                [
                    "--tool", "diag_ctf",
                    "--o", str(self.tmp_path / "out_ctf"),
                    "--in_parts", "run_data.star",
                    "--fit_planes", "Yes",
                    "--min_particles_per_mic", "1",
                    "--apix", "0.885",
                ],
                bin_dir=self.fake_bin,
            )
            gui_tool.main(
                [
                    "--tool", "csparc2star",
                    "--o", str(self.tmp_path / "External" / "job003"),
                    "--cs_file", "P1_J10_particles.cs",
                    "--passthrough", "P1_J10_passthrough.cs",
                    "--copy_alpha", "Yes",
                    "--copy_anisomag", "True",
                ],
                bin_dir=self.fake_bin,
            )

        self.assertEqual(len(calls), 5)
        self.assertIn("run_half2_class001_unfil.mrc", calls[0])
        self.assertEqual(calls[1][calls[1].index("--dir") + 1], "Class3D/job005")
        self.assertEqual(calls[2][1], "scale")
        self.assertEqual(calls[3][calls[3].index("--min-particles-per-mic") + 1], "3")
        self.assertIn("--copy-alpha", calls[4])
        self.assertIn("--copy-anisomag", calls[4])
        self.assertTrue((self.tmp_path / "External" / "job003" / "RELION_OUTPUT_NODES.star").exists())

    def test_posthoc_spisonet_dispatch(self) -> None:
        out_dir = self.tmp_path / "External" / "job004"
        calls = []

        def fake_run(cmd, env=None):
            cmd_str = [str(c) for c in cmd]
            calls.append(cmd_str)
            if len(cmd_str) > 1 and cmd_str[1] == "reconstruct":
                sp_out = Path(cmd_str[cmd_str.index("--output_dir") + 1])
                (sp_out / "corrected_run_half1_class001_unfil_filtered.mrc").write_bytes(b"h1")
                (sp_out / "corrected_run_half2_class001_unfil_filtered.mrc").write_bytes(b"h2")

        with mock.patch.object(gui_tool, "run_cmd", side_effect=fake_run):
            gui_tool.main(
                [
                    "--tool", "posthoc_spisonet",
                    "--o", str(out_dir),
                    "--in_3dref", "run_half1_class001_unfil.mrc",
                    "--in_mask", "mask.mrc",
                    "--angpix", "1.06",
                    "--epochs", "3",
                ],
                bin_dir=self.fake_bin,
            )

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][1], "fsc3d")
        self.assertEqual(calls[1][1], "reconstruct")
        self.assertEqual(calls[2][0], str(self.fake_bin / "relion_postprocess"))
        self.assertEqual((out_dir / "spisonet_half1_class001_unfil.mrc").read_bytes(), b"h1")
        self.assertEqual((out_dir / "spisonet_half2_class001_unfil.mrc").read_bytes(), b"h2")
        self.assertTrue((out_dir / "RELION_JOB_EXIT_SUCCESS").exists())

    def test_warp_subtools_dispatch(self) -> None:
        calls = []
        with mock.patch.object(gui_tool, "run_cmd", side_effect=lambda cmd, env=None: calls.append([str(c) for c in cmd])):
            gui_tool.main(
                [
                    "--tool", "warp_mask_micrographs",
                    "--o", str(self.tmp_path / "External" / "job005"),
                    "--in_mics", "corrected_micrographs.star",
                    "--masks_star", "masks_dir",
                ],
                bin_dir=self.fake_bin,
            )
            gui_tool.main(
                [
                    "--tool", "warp_import_polish",
                    "--o", str(self.tmp_path / "External" / "job006"),
                    "--warp_dir", "/data/warp",
                    "--movies_dir", "/data/movies",
                    "--angpix", "0.885",
                    "--dose_per_frame", "1.1",
                ],
                bin_dir=self.fake_bin,
            )
            gui_tool.main(
                [
                    "--tool", "warp_boxnet2_import",
                    "--o", str(self.tmp_path / "External" / "job007"),
                    "--import_dir", "/data/boxnet2models",
                    "--overwrite", "Yes",
                ],
                bin_dir=self.fake_bin,
            )

        self.assertEqual(len(calls), 3)
        self.assertIn("--mask_dir", calls[0])
        self.assertEqual(calls[1][1], "import-polish")
        self.assertEqual(calls[2][1], "boxnet2-import")
        self.assertIn("--overwrite", calls[2])

    def test_failure_and_abort_markers(self) -> None:
        fail_dir = self.tmp_path / "External" / "job008"
        with self.assertRaises(SystemExit) as cm:
            gui_tool.main(["--tool", "diag_scale", "--o", str(fail_dir)], bin_dir=self.fake_bin)
        self.assertEqual(cm.exception.code, 1)
        self.assertTrue((fail_dir / "RELION_JOB_EXIT_FAILURE").exists())

        os.environ.pop("RELION_ABORT_CHECK_DIR", None)
        abort_dir = self.tmp_path / "External" / "job009"
        abort_dir.mkdir(parents=True)
        (abort_dir / "RELION_JOB_ABORT_NOW").write_text("ABORT\n")
        (abort_dir / "RELION_JOB_EXIT_SUCCESS").write_text("STALE\n")
        with self.assertRaises(SystemExit) as cm:
            gui_tool.main(
                ["--tool", "diag_scale", "--o", str(abort_dir), "--in_parts", "run_data.star"],
                bin_dir=self.fake_bin,
            )
        self.assertEqual(cm.exception.code, 2)
        self.assertTrue((abort_dir / "RELION_JOB_EXIT_ABORTED").exists())
        self.assertFalse((abort_dir / "RELION_JOB_EXIT_SUCCESS").exists())


if __name__ == "__main__":
    unittest.main()
