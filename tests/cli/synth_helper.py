# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
"""Zero-dependency synthetic MRC/MRCS/STAR generator for RELION CLI regression tests."""

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time


def write_mrc(path, data_3d, angpix=2.0, is_stack=False):
    """Write a float32 MRC volume or MRCS 2D stack (list of z slices of y rows of x floats)."""
    nz = len(data_3d)
    ny = len(data_3d[0])
    nx = len(data_3d[0][0])
    flat = []
    for sl in data_3d:
        for row in sl:
            flat.extend(row)
    finite = [v for v in flat if math.isfinite(v)]
    dmin = min(finite) if finite else 0.0
    dmax = max(finite) if finite else 0.0
    dmean = (sum(finite) / len(finite)) if finite else 0.0
    rms = math.sqrt(sum((v - dmean) ** 2 for v in finite) / max(1, len(finite))) if finite else 0.0

    hdr = bytearray(1024)
    struct.pack_into("<10i", hdr, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    struct.pack_into(
        "<6f",
        hdr,
        40,
        nx * angpix,
        ny * angpix,
        nz * angpix,
        90.0,
        90.0,
        90.0,
    )
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)
    struct.pack_into("<3f", hdr, 76, dmin, dmax, dmean)
    ispg = 0 if is_stack else 1
    struct.pack_into("<i", hdr, 88, ispg)
    hdr[208:212] = b"MAP "
    hdr[212:216] = bytes([0x44, 0x41, 0x00, 0x00])
    struct.pack_into("<f", hdr, 216, rms)

    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(struct.pack("<%df" % len(flat), *flat))


def read_mrc(path):
    """Read float32 MRC file -> (nx, ny, nz, list_of_floats)."""
    with open(path, "rb") as fh:
        hdr = fh.read(1024)
        nx, ny, nz, mode = struct.unpack_from("<4i", hdr, 0)
        nsymbt = struct.unpack_from("<i", hdr, 92)[0]
        if nsymbt > 0:
            fh.seek(nsymbt, os.SEEK_CUR)
        if mode != 2:
            raise ValueError(f"Expected float32 MRC mode 2, got {mode}")
        n = nx * ny * nz
        vals = list(struct.unpack("<%df" % n, fh.read(4 * n)))
        return nx, ny, nz, vals


def pearson_cc(a, b):
    """Compute Pearson correlation coefficient between two equal-length float sequences."""
    n = len(a)
    assert n == len(b) and n > 0
    ma = sum(a) / n
    mb = sum(b) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for x, y in zip(a, b):
        dx = x - ma
        dy = y - mb
        num += dx * dy
        da += dx * dx
        db += dy * dy
    denom = math.sqrt(da * db)
    return (num / denom) if denom > 0.0 else 0.0


def make_asymmetric_blob(box=24, sym="C1"):
    """Create a smooth asymmetric (or D2-symmetric) 3D Gaussian-blob density map."""
    c = box / 2.0
    if sym.upper() == "D2":
        # 4 blobs placed with exact D2 symmetry (x,y,z), (-x,-y,z), (x,-y,-z), (-x,y,-z)
        base = [(3.2, 1.8, 2.4, 2.0, 1.0), (1.0, 4.2, -1.5, 1.7, 0.8)]
        blobs = []
        for x, y, z, s, w in base:
            blobs.append((x, y, z, s, w))
            blobs.append((-x, -y, z, s, w))
            blobs.append((x, -y, -z, s, w))
            blobs.append((-x, y, -z, s, w))
    else:
        blobs = [
            (0.0, 0.0, 0.0, 3.0, 1.0),
            (3.8, 1.2, -1.5, 2.1, 0.9),
            (-2.6, 3.3, 1.8, 1.9, 0.85),
            (1.1, -3.5, 2.6, 1.8, 0.75),
            (-1.8, -1.6, -3.4, 1.7, 0.7),
        ]
    vol = []
    for k in range(box):
        z = k - c
        sl = []
        for i in range(box):
            y = i - c
            row = []
            for j in range(box):
                x = j - c
                v = 0.0
                for bx, by, bz, sig, w in blobs:
                    d2 = (x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2
                    v += w * math.exp(-0.5 * d2 / (sig * sig))
                row.append(v)
            sl.append(row)
        vol.append(sl)
    return vol


def generate_synthetic_dataset(bin_dir, work_dir, n_particles=48, box=24, angpix=2.0, sym="C1", seed=42, white_noise=0.05):
    """Generate reference.mrc, noisy projections stack particles.mrcs, and particles.star via relion_project."""
    os.makedirs(work_dir, exist_ok=True)
    ref_mrc = os.path.join(work_dir, "ref.mrc")
    vol = make_asymmetric_blob(box=box, sym=sym)
    write_mrc(ref_mrc, vol, angpix=angpix, is_stack=False)

    # Deterministic Euler angles covering sphere
    ang_star = os.path.join(work_dir, "angles.star")
    with open(ang_star, "w") as fh:
        fh.write("\ndata_optics\nloop_\n")
        fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnVoltage #3\n")
        fh.write("_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n")
        fh.write("_rlnImagePixelSize #6\n_rlnImageSize #7\n_rlnImageDimensionality #8\n")
        fh.write(f"opticsGroup1 1 300.0 2.7 0.1 {angpix:.4f} {box} 2\n")
        fh.write("\ndata_particles\nloop_\n")
        fh.write("_rlnAngleRot #1\n_rlnAngleTilt #2\n_rlnAnglePsi #3\n")
        fh.write("_rlnOriginXAngst #4\n_rlnOriginYAngst #5\n_rlnOpticsGroup #6\n")
        fh.write("_rlnRandomSubset #7\n")
        for idx in range(n_particles):
            # Fibonacci-like sphere distribution
            z = 1.0 - 2.0 * (idx + 0.5) / n_particles
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, z))))
            rot = ((idx * 137.508) % 360.0) - 180.0
            psi = ((idx * 73.123) % 360.0) - 180.0
            subset = (idx % 2) + 1
            fh.write(f"{rot:.4f} {tilt:.4f} {psi:.4f} 0.0 0.0 1 {subset}\n")

    proj_bin = os.path.join(bin_dir, "relion_project")
    proj_prefix = os.path.join(work_dir, "particles")
    cmd = [
        proj_bin,
        "--i", ref_mrc,
        "--o", proj_prefix,
        "--ang", ang_star,
        "--angpix", str(angpix),
        "--add_noise",
        "--white_noise", f"{white_noise:.4f}",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"relion_project failed (rc={res.returncode}):\n{res.stdout}")

    part_star = proj_prefix + ".star"
    # Ensure optics group & RandomSubset are present cleanly for Refine3D/Class3D
    with open(part_star, "r") as fh:
        txt = fh.read()
    if "_rlnOpticsGroup" not in txt:
        # relion_project wrote old-style star; wrap with data_optics
        lines = [l for l in txt.splitlines() if l.strip()]
        with open(part_star, "w") as fh:
            fh.write("\ndata_optics\nloop_\n")
            fh.write("_rlnOpticsGroupName #1\n_rlnOpticsGroup #2\n_rlnImagePixelSize #3\n")
            fh.write("_rlnImageSize #4\n_rlnImageDimensionality #5\n")
            fh.write(f"opticsGroup1 1 {angpix:.4f} {box} 2\n")
            fh.write("\ndata_particles\nloop_\n")
            cols = []
            rows = []
            for l in lines:
                if l.startswith("_rln"):
                    cols.append(l.split()[0])
                elif not l.startswith("data_") and not l.startswith("loop_"):
                    rows.append(l)
            cols_out = list(cols)
            add_og = "_rlnOpticsGroup" not in cols_out
            add_rs = "_rlnRandomSubset" not in cols_out
            if add_og:
                cols_out.append("_rlnOpticsGroup")
            if add_rs:
                cols_out.append("_rlnRandomSubset")
            for ci, cname in enumerate(cols_out, 1):
                fh.write(f"{cname} #{ci}\n")
            for ri, row in enumerate(rows):
                extra = []
                if add_og:
                    extra.append("1")
                if add_rs:
                    extra.append(str((ri % 2) + 1))
                fh.write(row + (" " + " ".join(extra) if extra else "") + "\n")

    return ref_mrc, part_star, proj_prefix + ".mrcs"


def parse_star_table(star_path, table_name="data_particles"):
    """Parse a STAR loop table into (col_names, list_of_row_dicts)."""
    cols = []
    rows = []
    in_table = False
    in_loop = False
    with open(star_path, "r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("data_"):
                if in_table and rows:
                    break
                in_table = (line == table_name or (table_name == "data_particles" and line == "data_"))
                in_loop = False
                continue
            if not in_table:
                continue
            if line == "loop_":
                in_loop = True
                continue
            if in_loop and line.startswith("_rln"):
                cols.append(line.split()[0])
                continue
            if in_loop and cols:
                toks = line.split()
                if len(toks) >= len(cols):
                    rows.append(dict(zip(cols, toks)))
    return cols, rows


def has_usable_gpu():
    """Return True if nvidia-smi reports at least one GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        return r.returncode == 0 and "GPU " in r.stdout
    except Exception:
        return False


def gpu_skip_or_fail(reason):
    if os.environ.get("RELION_TEST_REQUIRE_GPU", "0") in ("1", "true", "TRUE", "yes", "on"):
        sys.stderr.write(f"FAIL (RELION_TEST_REQUIRE_GPU=1): {reason}\n")
        sys.exit(1)
    sys.stderr.write(f"SKIPPED: {reason}\n")
    sys.exit(77)


def run_cmd(
    cmd,
    env_extra=None,
    cwd=None,
    timeout=120,
    env=None,
    expect_ok=True,
    return_proc=False,
    clear_stock_parity=False,
    merge_stderr=True,
):
    """Run a CLI subprocess with optional env overrides and failure assertion."""
    if env is None:
        run_env = os.environ.copy()
        if clear_stock_parity:
            run_env.pop("RELION_STOCK_PARITY", None)
    else:
        run_env = env.copy()
    if env_extra:
        for k, v in env_extra.items():
            if v is None:
                run_env.pop(k, None)
            else:
                run_env[k] = v
    res = subprocess.run(
        cmd,
        cwd=cwd,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=(subprocess.STDOUT if merge_stderr else subprocess.PIPE),
        text=True,
        timeout=timeout,
    )
    if expect_ok and res.returncode != 0:
        out_tail = (res.stdout or "")[-3000:]
        err_tail = (res.stderr or "")[-1000:] if not merge_stderr else ""
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{out_tail}{err_tail}"
        )
    return res if return_proc else res.stdout


def binary_is_fp32_cpu(bin_dir):
    """Detect whether RELION was compiled with DoublePrec_CPU=OFF (RELION_SINGLE_PRECISION)."""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("DoublePrec_CPU:BOOL="):
                    return line.strip().endswith("=OFF")
    return False


def binary_has_cuda(bin_dir, refine_bin):
    """Detect whether relion_refine was compiled with CUDA enabled."""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("CUDA:BOOL="):
                    return line.strip().endswith("=ON")
    ldd_bin = shutil.which("ldd")
    if ldd_bin:
        r = subprocess.run(
            [ldd_bin, refine_bin],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        )
        if r.returncode == 0:
            return ("libcudart" in r.stdout) or ("libcublas" in r.stdout) or ("libcufft" in r.stdout)
    return True


def poll_process_gpu_pids(cmd, env_extra=None, timeout=120):
    """Run cmd redirecting output to a temp file (avoiding pipe-buffer deadlocks) while polling nvidia-smi."""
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
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=5,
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
                raise AssertionError(
                    f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{out[-3000:]}"
                )
            return out, saw_gpu
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
