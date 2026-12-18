# -*- coding: utf-8 -*-
"""Device resolution, safe CUDA->CPU fallback, and JSON/plot helpers.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ComputeContext:
    """Resolved execution target for numerical kernels."""

    backend: str  # "torch-cuda", "torch-cpu", or "numpy"
    device: str  # "cuda:<id>" or "cpu"
    gpu_id: int
    threads: int
    has_torch: bool
    cuda_available: bool


def resolve_device(
    requested: str = "auto",
    gpu_id: int = 0,
    threads: int = 0,
) -> ComputeContext:
    """Resolve compute backend without failing on CPU-only or non-torch nodes."""
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported --device '{requested}'; expected auto, cuda, or cpu.")

    torch_mod = None
    try:
        import torch as _torch  # type: ignore

        torch_mod = _torch
    except Exception:
        torch_mod = None

    if torch_mod is not None and threads and threads > 0:
        try:
            torch_mod.set_num_threads(int(threads))
        except Exception:
            pass

    if torch_mod is None:
        if req == "cuda":
            print(
                "[neon_diag] WARNING: --device cuda requested but PyTorch is not installed; "
                "falling back to NumPy CPU.",
                file=sys.stderr,
            )
        return ComputeContext(
            backend="numpy",
            device="cpu",
            gpu_id=gpu_id,
            threads=threads,
            has_torch=False,
            cuda_available=False,
        )

    cuda_ok = False
    try:
        cuda_ok = bool(torch_mod.cuda.is_available() and torch_mod.cuda.device_count() > 0)
    except Exception:
        cuda_ok = False

    if req == "cpu":
        return ComputeContext(
            backend="torch-cpu",
            device="cpu",
            gpu_id=gpu_id,
            threads=threads,
            has_torch=True,
            cuda_available=cuda_ok,
        )

    if cuda_ok:
        n_dev = int(torch_mod.cuda.device_count())
        if gpu_id < 0 or gpu_id >= n_dev:
            if req == "cuda":
                raise ValueError(
                    f"Requested --gpu-id {gpu_id} is out of range (visible CUDA devices: {n_dev})."
                )
            print(
                f"[neon_diag] WARNING: --gpu-id {gpu_id} out of range (count={n_dev}); using GPU 0.",
                file=sys.stderr,
            )
            gpu_id = 0
        return ComputeContext(
            backend="torch-cuda",
            device=f"cuda:{gpu_id}",
            gpu_id=gpu_id,
            threads=threads,
            has_torch=True,
            cuda_available=True,
        )

    if req == "cuda":
        print(
            "[neon_diag] WARNING: --device cuda requested but no CUDA device is available; "
            "falling back to CPU.",
            file=sys.stderr,
        )
    return ComputeContext(
        backend="torch-cpu",
        device="cpu",
        gpu_id=gpu_id,
        threads=threads,
        has_torch=True,
        cuda_available=False,
    )


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if an exception indicates a CUDA/cuFFT/cuBLAS out-of-memory error."""
    try:
        import torch  # type: ignore

        for oom_cls in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        ):
            if oom_cls is not None and isinstance(exc, oom_cls):
                return True
    except Exception:
        pass
    msg = str(exc).lower()
    if "cufft_alloc_failed" in msg or "cublas_status_alloc_failed" in msg:
        return True
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "cufft" in msg)


def clear_cuda_cache(gpu_id: Optional[int] = None) -> None:
    """Best-effort CUDA cache release (safe when PyTorch/CUDA is absent)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            if gpu_id is not None:
                with torch.cuda.device(gpu_id):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()
    except Exception:
        pass


def run_with_cuda_fallback(
    ctx: ComputeContext,
    fn: Callable[[ComputeContext], T],
    label: str = "kernel",
) -> T:
    """Execute ``fn(ctx)`` and automatically retry on CPU if CUDA raises OOM."""
    if ctx.backend != "torch-cuda":
        return fn(ctx)
    oom_hit = False
    try:
        return fn(ctx)
    except RuntimeError as exc:
        if not is_cuda_oom(exc):
            raise
        oom_hit = True
    if oom_hit:
        import gc

        print(
            f"[neon_diag] WARNING: CUDA OOM during {label} on {ctx.device}; "
            "freeing GPU cache and retrying on CPU.",
            file=sys.stderr,
        )
        gc.collect()
        clear_cuda_cache(ctx.gpu_id)
        cpu_ctx = ComputeContext(
            backend="torch-cpu" if ctx.has_torch else "numpy",
            device="cpu",
            gpu_id=ctx.gpu_id,
            threads=ctx.threads,
            has_torch=ctx.has_torch,
            cuda_available=ctx.cuda_available,
        )
        return fn(cpu_ctx)
    raise AssertionError("unreachable")


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and non-finite floats to strict JSON."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    # Handle NumPy types lazily without requiring top-level numpy import
    type_mod = type(obj).__module__
    if type_mod == "numpy" or type_mod.startswith("numpy."):
        if hasattr(obj, "tolist"):
            return sanitize_json(obj.tolist())
        if hasattr(obj, "item"):
            return sanitize_json(obj.item())
    return str(obj)


def write_json_report(path: str, payload: dict) -> None:
    """Write a formatted, strict JSON report (no NaN/Infinity tokens)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    clean = sanitize_json(payload)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, sort_keys=False, allow_nan=False)
        fh.write("\n")


def init_headless_pyplot():
    """Import matplotlib lazily with Agg backend and clean publication defaults."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib  # type: ignore

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # type: ignore

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.85,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    return plt
