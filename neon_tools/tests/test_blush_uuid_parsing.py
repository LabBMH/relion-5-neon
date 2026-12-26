# SPDX-License-Identifier: GPL-2.0-or-later
# Regression tests for Slurm/MIG GPU UUID parsing in neon_tools/blush/daemon.py.
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
DAEMON_PATH = REPO_ROOT / "neon_tools" / "blush" / "daemon.py"


def _load_blush_daemon_module(cuda_available: bool, device_count: int):
    """Import neon_tools/blush/daemon.py with lightweight stubs so tests run on CPU-only hosts."""
    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        device_count=lambda: device_count,
    )
    fake_torch.cuda = fake_cuda

    fake_loguru = types.ModuleType("loguru")
    fake_loguru.logger = types.SimpleNamespace()

    fake_blush = types.ModuleType("relion_blush")
    fake_cmd = types.ModuleType("relion_blush.command_line")
    fake_cmd.build_arg_parser = lambda: None
    fake_cmd.run_blush_job = lambda *a, **kw: None
    fake_util = types.ModuleType("relion_blush.util")
    for fn_name in (
        "configure_torch_precision",
        "install_and_load_model",
        "load_input_data",
        "load_shm_input_data",
        "prepare_model_for_inference",
    ):
        setattr(fake_util, fn_name, lambda *a, **kw: None)

    stubs = {
        "torch": fake_torch,
        "loguru": fake_loguru,
        "relion_blush": fake_blush,
        "relion_blush.command_line": fake_cmd,
        "relion_blush.util": fake_util,
    }
    spec = importlib.util.spec_from_file_location("_test_blush_daemon_mod", DAEMON_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod


class TestBlushUuidParsing(unittest.TestCase):
    def test_slurm_gpu_uuid_does_not_force_cpu(self) -> None:
        mod = _load_blush_daemon_module(cuda_available=True, device_count=1)
        self.assertEqual(mod._resolve_devices("GPU-3a9b12"), ["cuda:0"])
        self.assertEqual(
            mod._resolve_devices("GPU-3a9b12-4567-89ab-cdef-0123456789ab"),
            ["cuda:0"],
        )
        self.assertEqual(mod._resolve_devices("MIG-GPU-3a9b12-0001/0/0"), ["cuda:0"])
        self.assertEqual(mod._resolve_devices("MIG-3a9b12-0001"), ["cuda:0"])

    def test_multiple_slurm_uuids_map_visible_devices(self) -> None:
        mod = _load_blush_daemon_module(cuda_available=True, device_count=2)
        self.assertEqual(
            mod._resolve_devices("GPU-3a9b12,GPU-4c5d6e"),
            ["cuda:0", "cuda:1"],
        )
        self.assertEqual(
            mod._resolve_devices("GPU-3a9b12:GPU-3a9b12"),
            ["cuda:0"],
        )

    def test_negative_tokens_and_explicit_cpu_keywords(self) -> None:
        mod = _load_blush_daemon_module(cuda_available=True, device_count=2)
        for spec in ("-1", "-2", "0,-1", "0:-1", "cpu", "CPU", "none", "NoDevFiles", "off"):
            with self.subTest(spec=spec):
                self.assertEqual(mod._resolve_devices(spec), ["cpu"])

    def test_integer_and_empty_gpu_specs(self) -> None:
        mod = _load_blush_daemon_module(cuda_available=True, device_count=2)
        self.assertEqual(mod._resolve_devices("0,1"), ["cuda:0", "cuda:1"])
        self.assertEqual(mod._resolve_devices("0:1"), ["cuda:0", "cuda:1"])
        self.assertEqual(mod._resolve_devices("0,0:1,1"), ["cuda:0", "cuda:1"])
        self.assertEqual(mod._resolve_devices("cuda:1"), ["cuda:1"])
        self.assertEqual(mod._resolve_devices(""), ["cuda:0", "cuda:1"])
        self.assertEqual(mod._resolve_devices(None), ["cuda:0", "cuda:1"])

    def test_single_visible_gpu_oob_remap_and_cuda_unavailable(self) -> None:
        mod1 = _load_blush_daemon_module(cuda_available=True, device_count=1)
        self.assertEqual(mod1._resolve_devices("2"), ["cuda:0"])

        mod_no_cuda = _load_blush_daemon_module(cuda_available=False, device_count=0)
        self.assertEqual(mod_no_cuda._resolve_devices("GPU-3a9b12"), ["cpu"])
        self.assertEqual(mod_no_cuda._resolve_devices("0"), ["cpu"])


if __name__ == "__main__":
    unittest.main()
