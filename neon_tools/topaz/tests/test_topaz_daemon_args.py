# SPDX-License-Identifier: GPL-3.0-or-later
# Regression tests for P5-02: Topaz daemon --extra-args strict parsing & override wiring.
import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import types
import unittest

import numpy as np


def _load_daemon_module():
    """Load neon_tools/topaz/daemon.py with lightweight stubs if torch/topaz are absent."""
    stubs = {}

    def _ensure_stub(name, attrs=None):
        if name in sys.modules:
            return
        m = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(m, k, v)
        sys.modules[name] = m
        stubs[name] = m

    # Minimal stubs so unit tests run cleanly in minimal CI environments without PyTorch/Topaz
    if "torch" not in sys.modules:
        class _DummyTensor:
            def __init__(self, arr):
                self._arr = arr
            def unsqueeze(self, _axis):
                return self
        _ensure_stub("torch", {
            "from_numpy": lambda arr: _DummyTensor(arr),
            "cuda": types.SimpleNamespace(set_device=lambda _d: None),
        })

    _nms_calls = []
    _filament_calls = []

    def _fake_nms(score_map, radius, threshold=-6.0):
        _nms_calls.append({"radius": radius, "threshold": threshold})
        ys, xs = np.where(score_map >= threshold)
        if len(xs) == 0:
            return np.empty((0,), dtype=np.float32), np.empty((0, 2), dtype=np.int64)
        coords = np.stack([xs, ys], axis=1).astype(np.int64)
        scores = score_map[ys, xs].astype(np.float32)
        return scores, coords

    def _fake_pick_filaments(score_map, radius, threshold=-6.0, filaments_length=0, filaments_plot=False):
        _filament_calls.append({
            "radius": radius,
            "threshold": threshold,
            "filaments_length": filaments_length,
        })
        return np.array([1.5], dtype=np.float32), np.array([[2, 3]], dtype=np.int64)

    _ensure_stub("topaz")
    _ensure_stub("topaz.cuda", {"set_device": lambda _d: False})
    _ensure_stub("topaz.algorithms", {"non_maximum_suppression": _fake_nms})
    _ensure_stub("topaz.extract", {"pick_filaments": _fake_pick_filaments})
    _ensure_stub("topaz.model")
    _ensure_stub("topaz.model.factory", {"load_model": lambda _k: None})
    _ensure_stub("topaz.model.utils", {"predict_image": lambda *_a, **_kw: None})
    _ensure_stub("topaz.torch", {"set_num_threads": lambda _n: None})
    _ensure_stub("topaz.utils")
    _ensure_stub("topaz.utils.data")
    _ensure_stub("topaz.utils.data.loader", {"load_image": lambda *_a, **_kw: None})

    daemon_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "daemon.py")
    )
    spec = importlib.util.spec_from_file_location("neon_topaz_daemon_testmod", daemon_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._test_nms_calls = _nms_calls
    mod._test_filament_calls = _filament_calls
    return mod


class TestTopazDaemonArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daemon = _load_daemon_module()

    def setUp(self):
        self.daemon._test_nms_calls.clear()
        self.daemon._test_filament_calls.clear()

    def test_empty_and_whitespace_extra_args(self):
        self.assertEqual(self.daemon._parse_extra_extract_args(""), {})
        self.assertEqual(self.daemon._parse_extra_extract_args("   \t  "), {})

    def test_supported_flags_parsed(self):
        parsed = self.daemon._parse_extra_extract_args(
            "-t 0.5 -r 12 -x 4 -s 2 -p 512 --batch-size 8 -m resnet8 -j 6 -d -1 -f --filaments_length 30"
        )
        self.assertEqual(parsed["threshold"], 0.5)
        self.assertEqual(parsed["radius"], 12)
        self.assertEqual(parsed["up_scale"], 4.0)
        self.assertEqual(parsed["down_scale"], 2.0)
        self.assertEqual(parsed["patch_size"], 512)
        self.assertEqual(parsed["batch_size"], 8)
        self.assertEqual(parsed["model"], "resnet8")
        self.assertEqual(parsed["num_threads"], 6)
        self.assertEqual(parsed["device"], -1)
        self.assertTrue(parsed["do_filaments"])
        self.assertEqual(parsed["filaments_length"], 30)
        self.assertEqual(self.daemon._parse_extra_extract_args("-fl 24")["filaments_length"], 24)
        self.assertEqual(self.daemon._parse_extra_extract_args("-t -3.5")["threshold"], -3.5)

    def test_main_accepts_extra_args_starting_with_main_flags(self):
        # Verify --extra-args=-p 512 --unknown parses as value of --extra-args (not main()'s -p)
        # and returns 2 from strict _parse_extra_extract_args rather than SystemExit from argparse.
        with tempfile.TemporaryDirectory() as td:
            sock_path = os.path.join(td, "unused.sock")
            rc = self.daemon.main(["--socket", sock_path, "--extra-args=-p 512 --unknown 1"])
            self.assertEqual(rc, 2)

    def test_unknown_flag_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.daemon._parse_extra_extract_args("--unknown-flag 1")
        with self.assertRaises(ValueError):
            self.daemon._parse_extra_extract_args("-t 0 --per-micrograph-thresholds foo.txt")
        with self.assertRaises(ValueError):
            self.daemon._parse_extra_extract_args("positional_arg")

    def test_malformed_flag_value_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.daemon._parse_extra_extract_args("-t not_a_float")
        with self.assertRaises(ValueError):
            self.daemon._parse_extra_extract_args("--model 'unterminated")

    def test_main_exits_nonzero_on_unsupported_extra_args(self):
        with tempfile.TemporaryDirectory() as td:
            sock_path = os.path.join(td, "unused.sock")
            rc = self.daemon.main(["--socket", sock_path, "--extra-args", "--unsupported-opt 1"])
            self.assertNotEqual(rc, 0)

    def test_handle_extract_applies_extra_args_overrides(self):
        # model_name="none" bypasses PyTorch inference and uses input image directly as score map
        with tempfile.TemporaryDirectory() as td:
            sock_path = os.path.join(td, "unused.sock")
            srv = self.daemon.TopazDaemonServer(
                socket_path=sock_path,
                device=-1,
                model_name="none",
                override_threshold=0.0,
                override_radius=7,
                override_up_scale=8.0,
                override_down_scale=2.0,
            )
            arr = np.full((8, 8), -2.0, dtype=np.float32)
            arr[2, 3] = 1.5
            arr[5, 6] = -0.5  # above req threshold -6.0, below override threshold 0.0
            shm_path = os.path.join(td, "input.bin")
            arr.tofile(shm_path)
            packed = srv._handle_extract({
                "shm_path": shm_path,
                "height": 8,
                "width": 8,
                "unlink_input": True,
                "radius": 3,
                "threshold": -6.0,
                "up_scale": 1.0,
                "down_scale": 1.0,
            })

        # Override threshold=0.0 filters out the -0.5 pixel; scale = 8/2 = 4 scales (3, 2) -> (12, 8)
        self.assertEqual(packed.shape, (1, 3))
        self.assertEqual(packed[0, 0], 12.0)
        self.assertEqual(packed[0, 1], 8.0)
        self.assertAlmostEqual(packed[0, 2], 1.5, places=5)
        self.assertEqual(len(self.daemon._test_nms_calls), 1)
        self.assertEqual(self.daemon._test_nms_calls[0]["radius"], 7)
        self.assertEqual(self.daemon._test_nms_calls[0]["threshold"], 0.0)

    def test_ping_advertises_extra_args_v2(self):
        with tempfile.TemporaryDirectory() as td:
            sock_path = os.path.join(td, "unused.sock")
            srv = self.daemon.TopazDaemonServer(socket_path=sock_path, device=-1, model_name="none")
            s1, s2 = socket.socketpair()
            try:
                t = threading.Thread(target=srv._serve_connection, args=(s1,))
                t.start()
                s2.sendall(b'{"cmd":"ping"}\n')
                data = s2.recv(4096)
                t.join(timeout=5.0)
            finally:
                s2.close()
        resp = json.loads(data.decode("utf-8").strip())
        self.assertEqual(resp.get("status"), "ok")
        self.assertTrue(resp.get("extra_args_v2"))


if __name__ == "__main__":
    unittest.main()
