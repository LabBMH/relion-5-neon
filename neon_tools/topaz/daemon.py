#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2019-2026 Tristan Bepler et al. (upstream Topaz) & RELION-5 Neon contributors
# See neon_tools/topaz/LICENSE for full GNU GPL v3.0 license terms.
"""Persistent per-device Topaz extraction daemon communicating over a Unix domain socket.

Eliminates per-micrograph Python/PyTorch/CUDA cold-start overhead and NAS proc/ file I/O
while preserving strict FP32 math parity with `topaz extract`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shlex
import signal
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import topaz.cuda
from topaz.algorithms import non_maximum_suppression
from topaz.extract import pick_filaments
from topaz.model.factory import load_model
from topaz.model.utils import predict_image
from topaz.torch import set_num_threads
from topaz.utils.data.loader import load_image


def _set_pdeathsig():
    """Ask the Linux kernel to send SIGTERM if our parent RELION process dies."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception:
            pass


def _parse_extra_extract_args(extra_args_str: str):
    """Parse relevant Topaz extract flags from RELION's --topaz_args string."""
    out = {}
    if not extra_args_str:
        return out
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("-p", "--patch-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("-m", "--model", type=str, default=None)
    p.add_argument("-j", "--num-threads", type=int, default=None)
    p.add_argument("-s", "--down-scale", type=float, default=None)
    try:
        ns, _ = p.parse_known_args(shlex.split(extra_args_str))
        if ns.patch_size is not None:
            out["patch_size"] = ns.patch_size
        if ns.batch_size is not None:
            out["batch_size"] = ns.batch_size
        if ns.model is not None:
            out["model"] = ns.model
        if ns.num_threads is not None:
            out["num_threads"] = ns.num_threads
        if ns.down_scale is not None:
            out["down_scale"] = ns.down_scale
    except Exception:
        pass
    return out


class TopazDaemonServer:
    def __init__(
        self,
        socket_path: str,
        device: int = -1,
        model_name: str = "resnet16",
        num_threads: int = 0,
        patch_size: int = 0,
        batch_size: int = 1,
        ranks_on_gpu: int = 1,
        parent_pid: int | None = None,
    ):
        self.socket_path = socket_path
        self.device = int(device)
        self.default_model_name = model_name if model_name else "resnet16"
        self.num_threads = int(num_threads)
        self.default_patch_size = int(patch_size)
        self.default_batch_size = max(1, int(batch_size))
        self.default_ranks_on_gpu = max(1, int(ranks_on_gpu))
        self.parent_pid = parent_pid

        self.use_cuda = False
        self._models = {}
        self._model_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.server_sock = None

    def _init_device(self):
        if self.num_threads != 0:
            set_num_threads(self.num_threads)
        # Strictly respect device < 0 as CPU (zero silent GPU hijack!)
        if self.device >= 0:
            self.use_cuda = topaz.cuda.set_device(self.device)
        else:
            self.use_cuda = False

    def _get_model(self, model_name: str):
        key = model_name if model_name else self.default_model_name
        with self._model_lock:
            m = self._models.get(key)
            if m is not None:
                return m
            if key == "none":
                self._models[key] = None
                return None
            m = load_model(key)
            m.eval()
            m.fill()
            if self.use_cuda:
                m.cuda()
            self._models[key] = m
            return m

    def _warmup(self):
        self._init_device()
        # Preload default model before binding socket so ping() implies warm readiness
        try:
            self._get_model(self.default_model_name)
        except Exception as e:
            print(f"ERROR: Topaz daemon failed to load model '{self.default_model_name}': {e}", file=sys.stderr, flush=True)
            raise
        # Warm up Numba JIT NMS once on a tiny array so first micrograph has zero JIT lag
        try:
            dummy = np.zeros((8, 8), dtype=np.float32)
            dummy[4, 4] = 1.0
            non_maximum_suppression(dummy, 2, threshold=0.0)
        except Exception:
            pass

    def _load_input_array(self, req: dict) -> np.ndarray:
        shm_path = req.get("shm_path")
        if shm_path:
            unlink_input = bool(req.get("unlink_input", True))
            h = int(req["height"])
            w = int(req["width"])
            try:
                arr = np.fromfile(shm_path, dtype=np.float32)
                if arr.size != h * w:
                    raise ValueError(f"SHM float32 size mismatch: got {arr.size}, expected {h}*{w}={h*w}")
                return arr.reshape((h, w))
            finally:
                if unlink_input:
                    try:
                        os.unlink(shm_path)
                    except OSError:
                        pass

        image_path = req.get("image_path")
        if image_path:
            arr = load_image(image_path, make_image=False, return_header=False)
            return np.asarray(arr, dtype=np.float32)

        raise ValueError("Topaz daemon extract request missing both 'shm_path' and 'image_path'")

    def _handle_extract(self, req: dict):
        img = self._load_input_array(req)
        model_name = req.get("model") or self.default_model_name
        radius = int(req["radius"])
        threshold = float(req.get("threshold", -6.0))
        up_scale = float(req.get("up_scale", 1.0))
        down_scale = float(req.get("down_scale", 1.0))
        patch_size = int(req.get("patch_size", self.default_patch_size))
        batch_size = int(req.get("batch_size", self.default_batch_size))
        ranks_on_gpu = int(req.get("ranks_on_gpu", self.default_ranks_on_gpu))
        do_filaments = bool(req.get("do_filaments", False))
        filaments_length = int(req.get("filaments_length", -1))

        model = self._get_model(model_name)
        if model is not None:
            x_t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
            with self._gpu_lock:
                if self.use_cuda:
                    torch.cuda.set_device(self.device)
                score_map = predict_image(
                    model,
                    x_t,
                    patch_size=patch_size,
                    is_3d=False,
                    use_cuda=self.use_cuda,
                    batch_size=batch_size,
                    ranks_on_gpu=ranks_on_gpu,
                )[0, 0]
        else:
            score_map = img

        # Release input image before NMS
        del img

        # Run NMS / filament picking outside _gpu_lock so CPU NMS overlaps with next GPU inference
        if do_filaments:
            fl = filaments_length if filaments_length >= 0 else 2 * radius
            scores, coords = pick_filaments(
                score_map, radius, threshold=threshold, filaments_length=fl, filaments_plot=False
            )
        else:
            scores, coords = non_maximum_suppression(score_map, radius, threshold=threshold)

        scale = up_scale / down_scale if down_scale != 0.0 else up_scale
        n = int(len(scores))
        if n > 0 and scale != 1.0:
            coords = np.round(coords * scale).astype(np.int64)

        if n == 0:
            packed = np.empty((0, 3), dtype=np.float64)
        else:
            packed = np.empty((n, 3), dtype=np.float64)
            packed[:, 0] = coords[:, 0]
            packed[:, 1] = coords[:, 1]
            packed[:, 2] = scores
        return packed

    def _serve_connection(self, conn: socket.socket):
        try:
            buf = bytearray()
            conn.settimeout(60.0)
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
            conn.settimeout(None)
            line = buf.decode("utf-8").strip()
            if not line:
                return
            req = json.loads(line)
            cmd = req.get("cmd", "extract")
            if cmd == "ping":
                conn.sendall(b'{"status":"ok"}\n')
            elif cmd == "shutdown":
                conn.sendall(b'{"status":"ok"}\n')
                self.request_stop()
            elif cmd == "extract":
                packed = self._handle_extract(req)
                n = int(packed.shape[0])
                if req.get("binary", True):
                    raw = np.ascontiguousarray(packed, dtype="<f8").tobytes()
                    hdr = (json.dumps({"status": "ok", "n": n, "bin_bytes": len(raw)}) + "\n").encode("utf-8")
                    conn.sendall(hdr)
                    if raw:
                        conn.sendall(raw)
                else:
                    resp = {"status": "ok", "n": n, "picks": packed.tolist()}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            else:
                err = {"status": "error", "message": f"Unknown cmd: {cmd}"}
                conn.sendall((json.dumps(err) + "\n").encode("utf-8"))
        except Exception as e:
            try:
                err = {"status": "error", "message": f"{e}\n{traceback.format_exc()}"}
                conn.sendall((json.dumps(err) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _watchdog_loop(self):
        while not self.stop_event.is_set():
            time.sleep(2.0)
            if self.parent_pid is not None and self.parent_pid > 1:
                if os.getppid() == 1:
                    self.request_stop()
                    return
                try:
                    os.kill(self.parent_pid, 0)
                except ProcessLookupError:
                    self.request_stop()
                    return
                except PermissionError:
                    pass

    def request_stop(self):
        self.stop_event.set()
        if self.server_sock is not None:
            try:
                self.server_sock.close()
            except Exception:
                pass

    def serve(self):
        if self.parent_pid is not None and self.parent_pid > 1:
            wt = threading.Thread(target=self._watchdog_loop, daemon=True)
            wt.start()

        self._warmup()
        if self.stop_event.is_set():
            return

        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        sock_dir = os.path.dirname(self.socket_path)
        if sock_dir:
            os.makedirs(sock_dir, exist_ok=True)

        self.server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            self.server_sock.bind(self.socket_path)
        finally:
            os.umask(old_umask)
        os.chmod(self.socket_path, 0o600)
        self.server_sock.listen(64)
        self.server_sock.settimeout(0.5)

        # 2 worker threads allow overlapping GPU inference of mic k+1 with nogil Numba NMS of mic k
        executor = ThreadPoolExecutor(max_workers=2)
        try:
            while not self.stop_event.is_set():
                try:
                    conn, _ = self.server_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                executor.submit(self._serve_connection, conn)
        finally:
            self.stop_event.set()
            executor.shutdown(wait=True)
            if self.server_sock is not None:
                try:
                    self.server_sock.close()
                except Exception:
                    pass
            if os.path.exists(self.socket_path):
                try:
                    os.unlink(self.socket_path)
                except OSError:
                    pass


def main(argv=None):
    _set_pdeathsig()

    parser = argparse.ArgumentParser("Persistent RELION Topaz extraction daemon")
    parser.add_argument("--socket", required=True, help="Unix domain socket path")
    parser.add_argument("--parent-pid", type=int, default=None, help="Parent RELION PID for watchdog")
    parser.add_argument("-d", "--device", type=int, default=-1, help="Logical CUDA device index (<0 for CPU)")
    parser.add_argument("-m", "--model", type=str, default="resnet16", help="Topaz model name or path")
    parser.add_argument("-j", "--num-threads", type=int, default=0, help="PyTorch CPU threads")
    parser.add_argument("-p", "--patch-size", type=int, default=0, help="Optional patch size for tiled inference")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for tiled inference")
    parser.add_argument("--ranks-on-gpu", type=int, default=1, help="Number of processes sharing this GPU")
    parser.add_argument("--extra-args", type=str, default="", help="Optional Topaz additional args string")
    args, _ = parser.parse_known_args(argv)

    extra = _parse_extra_extract_args(args.extra_args)
    model_name = extra.get("model", args.model)
    patch_size = extra.get("patch_size", args.patch_size)
    batch_size = extra.get("batch_size", args.batch_size)
    num_threads = extra.get("num_threads", args.num_threads)

    server = TopazDaemonServer(
        socket_path=args.socket,
        device=args.device,
        model_name=model_name,
        num_threads=num_threads,
        patch_size=patch_size,
        batch_size=batch_size,
        ranks_on_gpu=args.ranks_on_gpu,
        parent_pid=args.parent_pid,
    )

    def _sig_handler(_signum, _frame):
        server.request_stop()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    server.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
