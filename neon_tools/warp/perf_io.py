# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Result-identical performance, local-NVMe scratch, RAM/VRAM bounds, and I/O telemetry helpers."""

from __future__ import annotations

import atexit
import errno
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, TypeVar

import numpy as np

_T = TypeVar("_T")

DEFAULT_SCRATCH_MAX_GB = 64.0
DEFAULT_SCRATCH_MIN_FREE_GB = 50.0
_STAGE_OVERHEAD_BYTES = 4 * 1024 * 1024


class JobAbortedError(RuntimeError):
    """Raised when RELION_JOB_ABORT_NOW is detected in the active pipeline control directory."""


_ACTIVE_ABORT_DIR: Path | None = None


def set_abort_check_dir(path: str | Path | None) -> None:
    """Register the active RELION job directory watched for RELION_JOB_ABORT_NOW."""
    global _ACTIVE_ABORT_DIR
    _ACTIVE_ABORT_DIR = Path(path) if path else None


def get_abort_check_dir() -> Path | None:
    """Return the active RELION abort-check directory (explicit or RELION_ABORT_CHECK_DIR)."""
    if _ACTIVE_ABORT_DIR is not None:
        return _ACTIVE_ABORT_DIR
    env_dir = os.environ.get("RELION_ABORT_CHECK_DIR", "").strip()
    return Path(env_dir) if env_dir else None


def is_job_aborted(abort_dir: str | Path | None = None) -> bool:
    """Return True if RELION_JOB_ABORT_NOW exists in the active job directory."""
    d = Path(abort_dir) if abort_dir else get_abort_check_dir()
    return bool(d and (d / "RELION_JOB_ABORT_NOW").exists())


def check_job_aborted(abort_dir: str | Path | None = None) -> None:
    """Raise JobAbortedError immediately if RELION_JOB_ABORT_NOW is present."""
    if is_job_aborted(abort_dir):
        raise JobAbortedError("Job aborted by user (RELION_JOB_ABORT_NOW detected).")


def run_subprocess_checked(
    cmd: Sequence[str | Path],
    *,
    env: dict[str, str] | None = None,
    abort_dir: str | Path | None = None,
    poll_interval_s: float = 0.5,
) -> subprocess.CompletedProcess[Any]:
    """Run a child command in its own process group, polling RELION_JOB_ABORT_NOW for clean termination.

    Using start_new_session=True ensures that killing the child process group terminates
    grandchild GPU workers (e.g. WarpWorker2 spawned by WarpTools) with zero orphaned VRAM.
    """
    check_job_aborted(abort_dir)
    argv = [str(c) for c in cmd]
    proc = subprocess.Popen(argv, env=env, start_new_session=True)
    poll_s = max(0.05, float(poll_interval_s))
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                return subprocess.CompletedProcess(argv, rc)
            if is_job_aborted(abort_dir):
                print(
                    "[relion_warp] Abort requested (RELION_JOB_ABORT_NOW); terminating child process group...",
                    flush=True,
                )
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 5.0
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.15)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
                raise JobAbortedError("Job aborted by user (RELION_JOB_ABORT_NOW detected).")
            time.sleep(poll_s)
    except KeyboardInterrupt:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        raise


class ProgressReporter:
    """Throttled, flushed, abort-aware live progress emitter for GUI run.out visibility."""

    def __init__(self, stage: str, total: int, *, interval_s: float = 1.5, min_pct_step: float = 5.0) -> None:
        self.stage = stage
        self.total = max(0, int(total))
        self.interval_s = max(0.2, float(interval_s))
        self.min_pct_step = max(1.0, float(min_pct_step))
        self._last_t = 0.0
        self._last_pct = -100.0
        self._done = 0

    def update(self, done: int, detail: str = "") -> None:
        check_job_aborted()
        self._done = int(done)
        if self.total <= 0:
            return
        pct = min(100.0, 100.0 * self._done / self.total)
        now = time.monotonic()
        is_edge = (self._done <= 1) or (self._done >= self.total)
        if is_edge or (now - self._last_t >= self.interval_s) or (pct - self._last_pct >= self.min_pct_step):
            self._last_t = now
            self._last_pct = pct
            extra = f" ({detail})" if detail else ""
            print(f"[relion_warp {self.stage}] {self._done}/{self.total} ({pct:.0f}%){extra}", flush=True)


@dataclass
class ResourceTelemetry:
    """Wall time, host RAM, GPU VRAM, and disk/NAS I/O bytes for a stage."""

    stage: str
    wall_seconds: float = 0.0
    peak_rss_gib: float = 0.0
    peak_vram_gib: float = 0.0
    io_read_bytes: int = 0
    io_write_bytes: int = 0
    task_dir_local: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_proc_io() -> tuple[int, int]:
    """Read (read_bytes, write_bytes) from /proc/self/io (includes child reads when aggregated)."""
    try:
        r_bytes = 0
        w_bytes = 0
        with open("/proc/self/io", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("read_bytes:"):
                    r_bytes = int(line.split(":")[1].strip())
                elif line.startswith("write_bytes:"):
                    w_bytes = int(line.split(":")[1].strip())
        return r_bytes, w_bytes
    except Exception:
        return 0, 0


def _query_max_gpu_used_mib() -> float:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip().lower() in ("", "nodevfiles", "-1", "none"):
        return 0.0
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return 0.0
    try:
        cmd = [nvidia_smi]
        if cvd is not None and cvd.strip():
            devs = ",".join(tok.strip() for tok in cvd.split(",") if tok.strip())
            if devs:
                cmd.extend(["-i", devs])
        cmd.extend(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0:
            return 0.0
        vals = [float(x.strip()) for x in proc.stdout.splitlines() if x.strip()]
        return max(vals) if vals else 0.0
    except Exception:
        return 0.0


class TelemetryTracker:
    """Context manager sampling wall time, peak RSS (self+children), peak VRAM, and I/O."""

    def __init__(self, stage: str, poll_interval_s: float = 1.0, task_dir_local: bool = True) -> None:
        self.telemetry = ResourceTelemetry(stage=stage, task_dir_local=task_dir_local)
        self._poll_interval = max(0.25, poll_interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._io0 = (0, 0)
        self._peak_vram_mib = 0.0

    def _poll_loop(self) -> None:
        while not self._stop.wait(self._poll_interval):
            v = _query_max_gpu_used_mib()
            if v > self._peak_vram_mib:
                self._peak_vram_mib = v

    def __enter__(self) -> ResourceTelemetry:
        self._t0 = time.monotonic()
        self._io0 = _read_proc_io()
        self._peak_vram_mib = _query_max_gpu_used_mib()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self.telemetry

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.telemetry.wall_seconds = round(time.monotonic() - self._t0, 3)
        ru_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ru_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        # Linux ru_maxrss is in KiB
        self.telemetry.peak_rss_gib = round(max(ru_self, ru_child) / (1024.0 * 1024.0), 4)
        self.telemetry.peak_vram_gib = round(self._peak_vram_mib / 1024.0, 4)
        io1 = _read_proc_io()
        self.telemetry.io_read_bytes = max(0, io1[0] - self._io0[0])
        self.telemetry.io_write_bytes = max(0, io1[1] - self._io0[1])


def resolve_local_scratch_root(explicit_scratch: str | None = None) -> Path:
    """Pick fast local NVMe scratch for Warp's --task_dir queue (never NFS)."""
    candidates: list[Path] = []
    if explicit_scratch:
        candidates.append(Path(explicit_scratch).expanduser())
    for var in ("RELION_WARP_SCRATCH_DIR", "RELION_SCRATCH_DIR", "TMPDIR"):
        val = os.environ.get(var)
        if val:
            candidates.append(Path(val).expanduser())
    candidates.append(Path("/tmp"))

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.access(cand, os.W_OK | os.X_OK):
                return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def has_explicit_local_scratch(explicit_scratch: str | None) -> bool:
    """Return True only when an explicit local NVMe scratch path is configured AND writable.

    Never auto-stage multi-GB raw movies into a fallback /tmp partition if --scratch_dir
    or RELION_WARP_SCRATCH_DIR is unset, unmounted, or unwritable.
    """
    cand_raw = (str(explicit_scratch).strip() if explicit_scratch else "") or os.environ.get(
        "RELION_WARP_SCRATCH_DIR", ""
    ).strip()
    if not cand_raw:
        return False
    cand = Path(cand_raw).expanduser()
    try:
        cand.mkdir(parents=True, exist_ok=True)
        if os.access(cand, os.W_OK | os.X_OK):
            return True
    except OSError:
        pass
    print(
        f"[relion_warp] WARNING: Explicit scratch path '{cand}' is unavailable or unwritable; "
        "disabling NVMe movie staging (falling back to zero-copy NAS streaming).",
        flush=True,
    )
    return False


def parse_stage_movie_limits(args: Any) -> tuple[bool, float, float, int]:
    """Resolve (stage_enabled, max_stage_gb, min_free_gb, max_batch_count) from CLI + env."""
    env_enable = os.environ.get("RELION_WARP_STAGE_MOVIES", "1").strip().lower()
    stage_enabled = (not bool(getattr(args, "no_stage_movies", False))) and (
        env_enable not in ("0", "false", "no", "off")
    )

    raw_max = getattr(args, "scratch_max_gb", None)
    if raw_max is None:
        env_max = os.environ.get("RELION_WARP_SCRATCH_MAX_GB", "").strip()
        try:
            max_stage_gb = float(env_max) if env_max else DEFAULT_SCRATCH_MAX_GB
        except ValueError:
            max_stage_gb = DEFAULT_SCRATCH_MAX_GB
    else:
        max_stage_gb = float(raw_max)
    if not math.isfinite(max_stage_gb):
        max_stage_gb = DEFAULT_SCRATCH_MAX_GB
    max_stage_gb = max(0.0, max_stage_gb)

    raw_min = getattr(args, "scratch_min_free_gb", None)
    if raw_min is None:
        env_min = os.environ.get("RELION_WARP_SCRATCH_MIN_FREE_GB", "").strip()
        try:
            min_free_gb = float(env_min) if env_min else DEFAULT_SCRATCH_MIN_FREE_GB
        except ValueError:
            min_free_gb = DEFAULT_SCRATCH_MIN_FREE_GB
    else:
        min_free_gb = float(raw_min)
    if not math.isfinite(min_free_gb):
        min_free_gb = DEFAULT_SCRATCH_MIN_FREE_GB
    min_free_gb = max(0.0, min_free_gb)

    max_batch_count = max(0, int(getattr(args, "batch_size", 0) or 0))
    return stage_enabled, max_stage_gb, min_free_gb, max_batch_count


def select_next_staging_batch(
    remaining_items: Sequence[_T],
    size_fn: Callable[[_T], int],
    scratch_dir: Path,
    *,
    max_count: int = 0,
    max_stage_gb: float = DEFAULT_SCRATCH_MAX_GB,
    min_free_gb: float = DEFAULT_SCRATCH_MIN_FREE_GB,
    overhead_factor: float = 1.05,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> tuple[list[_T], int, int, int]:
    """Select the largest consecutive prefix of remaining_items that fits safely in local NVMe scratch.

    Checks live filesystem free space immediately before each rolling batch so concurrent jobs
    sharing a node NVMe volume never trigger ENOSPC. Invariant: staged <= min(max_stage_gb, free - min_free_gb).

    Returns (batch_items, raw_bytes_selected, budget_bytes, free_bytes).
    An empty batch_items list signals that even the next single item exceeds safe headroom
    (or max_stage_gb <= 0) and the caller should fall back to zero-copy NAS streaming.
    """
    usage = disk_usage_fn(scratch_dir)
    free_bytes = int(usage.free)
    eff_min_gb = min_free_gb if math.isfinite(min_free_gb) and min_free_gb >= 0.0 else DEFAULT_SCRATCH_MIN_FREE_GB
    eff_max_gb = max_stage_gb if math.isfinite(max_stage_gb) else DEFAULT_SCRATCH_MAX_GB
    reserve_bytes = max(0, int(eff_min_gb * (1024**3)))
    usable_bytes = max(0, free_bytes - reserve_bytes)
    cap_bytes = int(eff_max_gb * (1024**3)) if eff_max_gb > 0.0 else 0
    budget_bytes = min(cap_bytes, usable_bytes)

    batch: list[_T] = []
    raw_total = 0
    est_total = 0
    for item in remaining_items:
        if max_count > 0 and len(batch) >= max_count:
            break
        raw_sz = max(0, int(size_fn(item)))
        est_sz = int(math.ceil(raw_sz * overhead_factor)) + _STAGE_OVERHEAD_BYTES
        if est_total + est_sz > budget_bytes:
            break
        batch.append(item)
        raw_total += raw_sz
        est_total += est_sz
    return batch, raw_total, budget_bytes, free_bytes


def is_enospc_error(exc: BaseException) -> bool:
    """Return True if an OSError represents out-of-space (ENOSPC / EDQUOT)."""
    return isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))


_ACTIVE_SCRATCH_DIRS: list[Path] = []


def _cleanup_all_scratch() -> None:
    for d in list(_ACTIVE_SCRATCH_DIRS):
        shutil.rmtree(d, ignore_errors=True)
    _ACTIVE_SCRATCH_DIRS.clear()


atexit.register(_cleanup_all_scratch)


@contextmanager
def local_task_dir(explicit_scratch: str | None = None, prefix: str = "relion_warp_q_") -> Iterator[Path]:
    """Create a private 0700 local-NVMe directory for WarpTools --task_dir and always clean it up."""
    root = resolve_local_scratch_root(explicit_scratch)
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))
    os.chmod(path, 0o700)
    _ACTIVE_SCRATCH_DIRS.append(path)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, frame: Any) -> None:
        _cleanup_all_scratch()
        if callable(prev_sigterm):
            prev_sigterm(signum, frame)
        raise SystemExit(143)

    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        yield path
    finally:
        if in_main_thread:
            signal.signal(signal.SIGTERM, prev_sigterm)
        shutil.rmtree(path, ignore_errors=True)
        if path in _ACTIVE_SCRATCH_DIRS:
            _ACTIVE_SCRATCH_DIRS.remove(path)


def verify_mrcs_integrity(mrcs_path: Path, expected_particles: int, expected_box: int) -> tuple[bool, str]:
    """Verify an .mrcs stack exists, has non-zero size, valid MRC header, and exact particle count.

    Guards against WarpTools <= dev41 async-write races where a worker exits before flush completes.
    """
    if not mrcs_path.is_file():
        return False, f"Missing stack file: {mrcs_path}"
    size = mrcs_path.stat().st_size
    if size < 1024:
        return False, f"Truncated MRC header ({size} bytes): {mrcs_path}"

    # Read 1024-byte MRC header directly (zero extra dependency)
    with open(mrcs_path, "rb") as fh:
        hdr = np.frombuffer(fh.read(1024), dtype=np.int32)
    nx, ny, nz, mode = int(hdr[0]), int(hdr[1]), int(hdr[2]), int(hdr[3])
    nsymbt = int(hdr[23])
    if nx != expected_box or ny != expected_box:
        return False, f"Box mismatch in {mrcs_path.name}: got {nx}x{ny}, expected {expected_box}x{expected_box}"
    if nz != expected_particles:
        return False, f"Particle count mismatch in {mrcs_path.name}: got {nz}, expected {expected_particles}"
    bpp = {0: 1, 1: 2, 2: 4, 6: 2, 12: 2}.get(mode, 4)
    expected_bytes = 1024 + nsymbt + nx * ny * nz * bpp
    if size < expected_bytes:
        return False, f"Truncated payload in {mrcs_path.name}: {size} < {expected_bytes} bytes"
    return True, "ok"


def wait_for_mrcs_ready(
    mrcs_path: Path,
    expected_particles: int,
    expected_box: int,
    timeout_s: float = 30.0,
) -> tuple[bool, str]:
    """Wait briefly for async .mrcs flushes to settle, then verify exact integrity."""
    deadline = time.monotonic() + timeout_s
    last_reason = "not checked"
    while True:
        ok, reason = verify_mrcs_integrity(mrcs_path, expected_particles, expected_box)
        if ok:
            return True, "ok"
        last_reason = reason
        if time.monotonic() >= deadline:
            return False, last_reason
        time.sleep(0.15)


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Sequential copy into a sibling temp file followed by atomic rename (NAS-safe)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def is_tiff_file(path: Path) -> bool:
    """Return True if *path* starts with a classic TIFF or BigTIFF magic header.

    Falcon 4/4i `.gain` files are TIFF containers despite their `.gain` suffix,
    while legacy `.gain` files may be MRC. Sniffing the 4-byte magic handles both
    unambiguously, matching RELION's Image::openFile / rwTIFF semantics.
    """
    try:
        with open(path, "rb") as fh:
            magic = fh.read(4)
    except OSError:
        magic = b""
    if magic in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return True
    return path.suffix.lower() in (".tif", ".tiff")


def load_gain_as_mrc_orientation(gain_path: Path) -> np.ndarray:
    """Load a 2D float32 gain reference in RELION/MRC bottom-up row orientation.

    TIFF images (including Falcon 4/4i `.gain` TIFF files) are flipped vertically
    (`np.flipud`) to match RELION's `rwTIFF.h` bottom-up row convention.
    """
    gsrc = Path(gain_path)
    if is_tiff_file(gsrc):
        import tifffile  # type: ignore

        arr = np.asarray(tifffile.imread(str(gsrc)), dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        arr = np.flipud(arr)
    else:
        import mrcfile  # type: ignore

        with mrcfile.open(str(gsrc), permissive=True) as fh:
            arr = np.asarray(fh.data, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
    return np.ascontiguousarray(arr, dtype=np.float32)


def orient_gain_relion(arr: np.ndarray, gain_rot: int = 0, gain_flip: int = 0) -> np.ndarray:
    """Apply RELION's exact gain rotation-then-flip convention (src/motioncorr_runner.cpp:1735-1767)."""
    out = arr
    rot = int(gain_rot) % 4
    if rot:
        out = np.rot90(out, k=-rot)
    if int(gain_flip) == 1:
        out = np.flipud(out)
    elif int(gain_flip) == 2:
        out = np.fliplr(out)
    return np.ascontiguousarray(out, dtype=np.float32)


def stage_gain_corrected_movie_streaming(
    raw_movie: Path,
    gain_path: Path,
    dst_movie: Path,
    *,
    gain_flip_x: bool = False,
    gain_flip_y: bool = False,
    gain_transpose: bool = False,
    gain_rot_90: int = 0,
    pixel_size: float = 1.0,
) -> tuple[int, int, int]:
    """Stream-apply gain correction frame-by-frame to a temporary float16 MRC stack (<256 MiB RAM).

    Used ONLY as a gain-safe fallback when WarpTools <= v2.0.0dev41 is invoked with a gain reference.
    Matches RELION / Warp gain orientation conventions exactly.
    Returns (width, height, n_frames).
    """
    import mrcfile  # type: ignore

    m_ext = raw_movie.suffix.lower()
    if m_ext in (".eer", ".ecc"):
        raise ValueError(
            f"Streaming MRC gain staging does not support EER/ECC movie '{raw_movie}'; "
            "pass EER movies directly to WarpTools >= v2.0.0dev42."
        )

    # Load gain image in RELION/MRC bottom-up orientation (handles MRC, TIFF, and Falcon .gain TIFF)
    gain = load_gain_as_mrc_orientation(gain_path)

    # Apply orientation transforms:
    # - Warp convention (gain_transpose=True, gain_rot_90=0): flipX -> flipY -> transpose
    # - RELION convention (gain_transpose=False): rot90(k=-gain_rot_90) -> flipX/flipY
    if gain_rot_90 % 4:
        gain = np.rot90(gain, k=-(gain_rot_90 % 4))
    if gain_flip_x:
        gain = np.fliplr(gain)
    if gain_flip_y:
        gain = np.flipud(gain)
    if gain_transpose:
        gain = gain.T
    gain = np.ascontiguousarray(gain, dtype=np.float32)

    dst_movie.parent.mkdir(parents=True, exist_ok=True)

    if is_tiff_file(raw_movie):
        import tifffile  # type: ignore

        with tifffile.TiffFile(str(raw_movie)) as tf:
            n_frames = len(tf.pages)
            first = tf.pages[0].asarray()
            ny, nx = first.shape[-2], first.shape[-1]
            if gain.shape != (ny, nx):
                raise ValueError(f"Gain shape {gain.shape} does not match movie frame {(ny, nx)}")
            with mrcfile.new_mmap(str(dst_movie), shape=(n_frames, ny, nx), mrc_mode=12, overwrite=True) as out:
                out.voxel_size = (pixel_size, pixel_size, pixel_size)
                for z in range(n_frames):
                    # Flip TIFF rows vertically to match RELION/MRC bottom-up convention before gain multiplication
                    frame = np.flipud(tf.pages[z].asarray()).astype(np.float32, copy=False)
                    out.data[z] = (frame * gain).astype(np.float16)
            return nx, ny, n_frames

    with mrcfile.mmap(str(raw_movie), mode="r", permissive=True) as mfh:
        data = mfh.data
        if data.ndim != 3:
            raise ValueError(f"Expected 3D movie stack in {raw_movie}, got {data.shape}")
        n_frames, ny, nx = data.shape
        if gain.shape != (ny, nx):
            raise ValueError(f"Gain shape {gain.shape} does not match movie frame {(ny, nx)}")
        with mrcfile.new_mmap(str(dst_movie), shape=(n_frames, ny, nx), mrc_mode=12, overwrite=True) as out:
            out.voxel_size = (pixel_size, pixel_size, pixel_size)
            for z in range(n_frames):
                frame = np.asarray(data[z], dtype=np.float32)
                out.data[z] = (frame * gain).astype(np.float16)
        return nx, ny, n_frames
