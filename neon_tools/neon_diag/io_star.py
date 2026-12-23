# -*- coding: utf-8 -*-
"""Zero-dependency streaming STAR & CryoSPARC .cs I/O (GPL-2.0-or-later clean-room).

Supports:
- Streaming column-projected RELION STAR reader (``data_optics``,
  ``data_particles`` / legacy ``data_``, ``data_micrographs``,
  ``data_model_general``, ``data_model_classes``, ``data_optimiser_general``),
  preserving ``# version 50001`` and bracketed arrays (e.g., ``_rlnOddZernike``).
- Lossless 4 MiB chunked byte-preserving STAR subset writer.
- Direct CryoSPARC ``.cs`` reader (``np.load(..., mmap_mode='r')``) and subset
  writer with ``uid``-aligned ``--passthrough`` filtering.
- Exact CryoSPARC Rodrigues viewing vector ``R_std(pose) @ e_z``.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class StarBlockInfo:
    """Header metadata for one STAR data block."""

    name: str
    is_loop: bool
    columns: List[str]
    version: Optional[str] = None


@dataclass
class StarTable:
    """Column-projected table read from a STAR ``loop_`` block."""

    block_name: str
    columns: List[str]
    all_columns: List[str]
    data: Dict[str, Union[np.ndarray, List[str]]]
    row_count: int
    version: Optional[str] = None

    def __contains__(self, col: str) -> bool:
        return col in self.data

    def __getitem__(self, col: str) -> Union[np.ndarray, List[str]]:
        return self.data[col]


def _tokenize_star_line(line: str) -> List[str]:
    """Tokenize a STAR data line preserving quoted strings and ``[...]`` arrays."""
    # Fast path: overwhelmingly common in particle tables (no quotes, no spaced brackets)
    if '"' not in line and "'" not in line and "[" not in line:
        return line.split()

    tokens: List[str] = []
    n = len(line)
    i = 0
    while i < n:
        # Skip whitespace
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            start = i
            while i < n and line[i] != quote:
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        elif ch == "[":
            start = i
            depth = 0
            while i < n:
                if line[i] == "[":
                    depth += 1
                elif line[i] == "]":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            tokens.append(line[start:i])
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _normalize_block_name(name: str) -> str:
    """Normalize STAR block names (case-sensitive prefix ``data_``)."""
    name = name.strip()
    if not name.startswith("data_"):
        return "data_" + name
    return name


def inspect_star_blocks(path: str) -> List[StarBlockInfo]:
    """Scan a STAR file and return metadata for all ``data_*`` blocks."""
    blocks: List[StarBlockInfo] = []
    cur_version: Optional[str] = None
    cur_block: Optional[StarBlockInfo] = None
    in_loop = False
    in_data = False

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                if in_data:
                    in_data = False
                    in_loop = False
                continue
            if s.startswith("#"):
                if s.lower().startswith("# version"):
                    cur_version = s
                continue
            if s.startswith("data_"):
                cur_block = StarBlockInfo(
                    name=s.split()[0],
                    is_loop=False,
                    columns=[],
                    version=cur_version,
                )
                blocks.append(cur_block)
                in_loop = False
                in_data = False
                continue
            if cur_block is None:
                continue
            if s == "loop_":
                cur_block.is_loop = True
                in_loop = True
                in_data = False
                continue
            if s.startswith("_"):
                toks = _tokenize_star_line(s)
                if in_loop:
                    cur_block.columns.append(toks[0])
                else:
                    cur_block.columns.append(toks[0])
                continue
            if in_loop:
                in_data = True
    return blocks


def read_star_kv(path: str, block_name: str) -> Dict[str, str]:
    """Read a non-loop key-value STAR block (e.g., ``data_model_general``)."""
    target = _normalize_block_name(block_name)
    found = False
    result: Dict[str, str] = {}

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("data_"):
                bname = s.split()[0]
                if found:
                    break
                if bname == target:
                    found = True
                continue
            if not found:
                continue
            if s == "loop_":
                # Reached a loop inside the same block; stop reading KV pairs
                break
            if s.startswith("_"):
                toks = _tokenize_star_line(s)
                if len(toks) >= 2:
                    result[toks[0]] = toks[1]
                elif len(toks) == 1:
                    result[toks[0]] = ""
    if not found:
        raise KeyError(f"STAR block '{target}' not found in '{path}'.")
    return result


def read_star_table(
    path: str,
    block_name: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
    float_columns: Optional[Iterable[str]] = None,
    int_columns: Optional[Iterable[str]] = None,
    fallback_blocks: Optional[Sequence[str]] = None,
) -> StarTable:
    """Stream-read a ``loop_`` STAR block with column projection.

    Parameters
    ----------
    path:
        Path to the ``.star`` file.
    block_name:
        Target block (e.g., ``data_particles``, ``data_optics``,
        ``data_micrographs``, ``data_model_classes``). If ``None``, reads the
        first ``loop_`` block matching ``data_particles``, ``data_micrographs``,
        ``data_``, or any first ``loop_`` block.
    columns:
        Optional subset of column names to materialize. Columns not in the file
        are silently omitted from ``StarTable.data`` (callers can inspect
        ``table.columns``).
    float_columns / int_columns:
        Column names to parse directly into ``float64`` / ``int64`` NumPy
        arrays without retaining intermediate strings.
    fallback_blocks:
        Ordered alternative block names to try if ``block_name`` is absent
        (e.g., ``["data_"]`` for legacy RELION 3.0 STAR files).
    """
    candidates: List[str] = []
    if block_name is not None:
        candidates.append(_normalize_block_name(block_name))
    if fallback_blocks:
        for fb in fallback_blocks:
            nb = _normalize_block_name(fb)
            if nb not in candidates:
                candidates.append(nb)

    if not candidates:
        # Auto-pick block from headers
        infos = inspect_star_blocks(path)
        loop_names = [b.name for b in infos if b.is_loop]
        for preferred in ("data_particles", "data_micrographs", "data_", "data_model_classes"):
            if preferred in loop_names:
                candidates = [preferred]
                break
        if not candidates:
            if loop_names:
                candidates = [loop_names[0]]
            else:
                raise KeyError(f"No loop_ STAR blocks found in '{path}'.")

    # Resolve which candidate block actually exists
    target_block = candidates[0]
    if len(candidates) > 1:
        present = {b.name for b in inspect_star_blocks(path) if b.is_loop}
        chosen = None
        for c in candidates:
            if c in present:
                chosen = c
                break
        if chosen is None:
            raise KeyError(
                f"None of STAR blocks {candidates} found in '{path}' (present: {sorted(present)})."
            )
        target_block = chosen

    float_set = set(float_columns or ())
    int_set = set(int_columns or ())
    want_set = set(columns) if columns is not None else None

    version: Optional[str] = None
    in_target = False
    in_loop = False
    reading_rows = False
    all_cols: List[str] = []
    sel_cols: List[str] = []
    sel_indices: List[int] = []
    sel_kinds: List[int] = []  # 0=str, 1=float, 2=int
    buffers: List[list] = []
    row_count = 0
    n_all_cols = 0

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                if reading_rows:
                    break
                continue
            if s.startswith("#"):
                if not in_target and s.lower().startswith("# version"):
                    version = s
                continue
            if s.startswith("data_"):
                bname = s.split()[0]
                if in_target:
                    break
                if bname == target_block:
                    in_target = True
                continue
            if not in_target:
                continue
            if s == "loop_":
                in_loop = True
                continue
            if in_loop and not reading_rows and s.startswith("_"):
                col_name = s.split()[0]
                all_cols.append(col_name)
                continue
            if in_loop:
                if not reading_rows:
                    reading_rows = True
                    n_all_cols = len(all_cols)
                    for idx, cname in enumerate(all_cols):
                        if want_set is None or cname in want_set:
                            sel_cols.append(cname)
                            sel_indices.append(idx)
                            if cname in float_set:
                                sel_kinds.append(1)
                            elif cname in int_set:
                                sel_kinds.append(2)
                            else:
                                sel_kinds.append(0)
                            buffers.append([])

                # Fast token extraction
                if '"' not in s and "'" not in s:
                    toks = s.split()
                    if len(toks) != n_all_cols and "[" in s:
                        toks = _tokenize_star_line(s)
                else:
                    toks = _tokenize_star_line(s)

                if len(toks) < n_all_cols:
                    # Skip malformed trailing fragment if any, else raise
                    raise ValueError(
                        f"STAR row {row_count} in '{path}' ({target_block}) has "
                        f"{len(toks)} tokens, expected {n_all_cols}."
                    )

                for b_i, (col_i, kind) in enumerate(zip(sel_indices, sel_kinds)):
                    tok = toks[col_i]
                    if kind == 1:
                        buffers[b_i].append(float(tok))
                    elif kind == 2:
                        buffers[b_i].append(int(float(tok)))
                    else:
                        buffers[b_i].append(tok)
                row_count += 1

    if not in_target:
        raise KeyError(f"STAR block '{target_block}' not found in '{path}'.")

    # Handle header-only (0-row) loop cleanly
    if not reading_rows and all_cols:
        for idx, cname in enumerate(all_cols):
            if want_set is None or cname in want_set:
                sel_cols.append(cname)
                if cname in float_set:
                    sel_kinds.append(1)
                elif cname in int_set:
                    sel_kinds.append(2)
                else:
                    sel_kinds.append(0)
                buffers.append([])

    data_dict: Dict[str, Union[np.ndarray, List[str]]] = {}
    for cname, kind, buf in zip(sel_cols, sel_kinds, buffers):
        if kind == 1:
            data_dict[cname] = np.asarray(buf, dtype=np.float64)
        elif kind == 2:
            data_dict[cname] = np.asarray(buf, dtype=np.int64)
        else:
            data_dict[cname] = buf

    return StarTable(
        block_name=target_block,
        columns=sel_cols,
        all_columns=all_cols,
        data=data_dict,
        row_count=row_count,
        version=version,
    )


def write_star_subset(
    src_path: str,
    dst_path: str,
    keep_mask: np.ndarray,
    target_block: str = "data_particles",
    fallback_blocks: Sequence[str] = ("data_",),
    chunk_bytes: int = 4 * 1024 * 1024,
) -> int:
    """Lossless byte-preserving STAR subset writer streamed in 4 MiB chunks.

    Every non-filtered byte (``# version 50001``, ``data_optics``, bracketed
    ``_rlnOddZernike`` arrays, comments, whitespace, line endings, and any
    trailing blocks) is copied verbatim. When ``keep_mask`` is all ``True``,
    the output file is 100% SHA-256 bit-identical to ``src_path``.

    Returns the number of retained data rows.
    """
    mask = np.asarray(keep_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError(f"keep_mask must be 1D, got shape {mask.shape}.")
    n_expected = int(mask.shape[0])

    # Resolve target block name if fallback is needed
    candidates = [_normalize_block_name(target_block)] + [
        _normalize_block_name(fb) for fb in fallback_blocks
    ]
    present = {b.name for b in inspect_star_blocks(src_path) if b.is_loop}
    chosen_block = None
    for c in candidates:
        if c in present:
            chosen_block = c
            break
    if chosen_block is None:
        raise KeyError(
            f"Target STAR block '{target_block}' (or fallbacks {fallback_blocks}) "
            f"not found in '{src_path}'."
        )
    target_bytes = chosen_block.encode("ascii")

    parent = os.path.dirname(os.path.abspath(dst_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Guard against accidental in-place truncation
    same_file = os.path.exists(dst_path) and os.path.samefile(src_path, dst_path)
    tmp_dst = dst_path + ".neon_tmp" if same_file else dst_path

    # State machine:
    # 0 = scanning before target block
    # 1 = inside target block header (before loop_ data rows)
    # 2 = inside target block loop_ headers (_rln...)
    # 3 = inside target block data rows
    # 4 = finished target block (pass everything remaining verbatim)
    state = 0
    row_idx = 0
    kept_rows = 0
    out_buf = bytearray()

    try:
        with open(src_path, "rb") as fin, open(tmp_dst, "wb") as fout:
            for raw_line in fin:
                stripped = raw_line.strip()

                if state == 4:
                    out_buf.extend(raw_line)
                elif state == 0:
                    out_buf.extend(raw_line)
                    if stripped.startswith(b"data_"):
                        first_tok = stripped.split(None, 1)[0]
                        if first_tok == target_bytes:
                            state = 1
                elif state == 1:
                    out_buf.extend(raw_line)
                    if stripped == b"loop_":
                        state = 2
                    elif stripped.startswith(b"data_"):
                        state = 4
                elif state == 2:
                    if not stripped or stripped.startswith(b"#") or stripped.startswith(b"_"):
                        out_buf.extend(raw_line)
                    elif stripped.startswith(b"data_"):
                        out_buf.extend(raw_line)
                        state = 4
                    else:
                        # First data row!
                        state = 3
                        if row_idx >= n_expected:
                            raise ValueError(
                                f"STAR block '{chosen_block}' has more rows than "
                                f"keep_mask length ({n_expected})."
                            )
                        if mask[row_idx]:
                            out_buf.extend(raw_line)
                            kept_rows += 1
                        row_idx += 1
                elif state == 3:
                    if not stripped:
                        out_buf.extend(raw_line)
                        state = 4
                    elif stripped.startswith(b"#"):
                        out_buf.extend(raw_line)
                    elif stripped.startswith(b"data_"):
                        out_buf.extend(raw_line)
                        state = 4
                    else:
                        if row_idx >= n_expected:
                            raise ValueError(
                                f"STAR block '{chosen_block}' has more rows than "
                                f"keep_mask length ({n_expected})."
                            )
                        if mask[row_idx]:
                            out_buf.extend(raw_line)
                            kept_rows += 1
                        row_idx += 1

                if len(out_buf) >= chunk_bytes:
                    fout.write(out_buf)
                    out_buf.clear()

            if out_buf:
                fout.write(out_buf)
                out_buf.clear()

        if row_idx != n_expected:
            raise ValueError(
                f"Row count mismatch in '{src_path}' ({chosen_block}): "
                f"saw {row_idx} rows, keep_mask has length {n_expected}."
            )

        if same_file:
            os.replace(tmp_dst, dst_path)
    except Exception:
        if os.path.exists(tmp_dst) and (same_file or tmp_dst != src_path):
            try:
                os.remove(tmp_dst)
            except OSError:
                pass
        raise

    return kept_rows


# ---------------------------------------------------------------------------
# Direct CryoSPARC .cs I/O & Exact Rodrigues Viewing Vectors
# ---------------------------------------------------------------------------


def is_cs_file(path: str) -> bool:
    """Return True if path looks like a CryoSPARC ``.cs`` numpy structured file."""
    return path.lower().endswith(".cs")


def read_cs(path: str) -> np.ndarray:
    """Memory-map a CryoSPARC ``.cs`` structured NumPy array safely (read-only)."""
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.dtype.names is None:
        raise ValueError(f"File '{path}' is not a structured CryoSPARC .cs array.")
    return arr


def align_cs_passthrough(
    primary_uids: np.ndarray,
    passthrough: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align a CryoSPARC passthrough array to ``primary_uids`` order.

    Returns ``(matched_indices_in_passthrough, found_mask_in_primary)``.
    Uses an O(N) fast-path when UIDs are already identical and ordered, and
    an O(N log N) ``argsort`` + ``searchsorted`` lookup otherwise.
    """
    p_uids = np.asarray(primary_uids, dtype=np.uint64)
    if "uid" not in (passthrough.dtype.names or ()):
        raise KeyError("Passthrough .cs array does not contain a 'uid' field.")
    pt_uids = np.asarray(passthrough["uid"], dtype=np.uint64)

    if pt_uids.shape == p_uids.shape and np.array_equal(pt_uids, p_uids):
        n = p_uids.shape[0]
        return np.arange(n, dtype=np.int64), np.ones(n, dtype=bool)

    order = np.argsort(pt_uids, kind="mergesort")
    sorted_pt = pt_uids[order]
    pos = np.searchsorted(sorted_pt, p_uids)
    in_bounds = pos < sorted_pt.shape[0]
    safe_pos = np.where(in_bounds, pos, 0)
    found = in_bounds & (sorted_pt[safe_pos] == p_uids)
    idx = np.where(found, order[safe_pos], -1)
    return idx, found


def write_cs_subset(
    src_path: str,
    dst_path: str,
    keep_mask: np.ndarray,
    passthrough_path: Optional[str] = None,
    passthrough_out_path: Optional[str] = None,
) -> Tuple[int, Optional[int]]:
    """Write a subset of a CryoSPARC ``.cs`` file (and optional ``--passthrough``).

    Uses an explicit binary file handle so ``np.save`` never appends ``.npy``.
    Returns ``(n_kept_primary, n_kept_passthrough_or_None)``.
    """
    mask = np.asarray(keep_mask, dtype=bool)
    cs = read_cs(src_path)
    if mask.ndim != 1 or mask.shape[0] != cs.shape[0]:
        raise ValueError(
            f"keep_mask shape {mask.shape} does not match .cs length {cs.shape[0]}."
        )

    sub = np.ascontiguousarray(cs[mask])
    parent = os.path.dirname(os.path.abspath(dst_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(dst_path, "wb") as fh:
        np.save(fh, sub, allow_pickle=False)
    n_kept = int(sub.shape[0])

    n_pt_kept: Optional[int] = None
    if passthrough_path is not None:
        if passthrough_out_path is None:
            base, ext = os.path.splitext(dst_path)
            passthrough_out_path = f"{base}_passthrough{ext or '.cs'}"
        pt = read_cs(passthrough_path)
        if "uid" not in (cs.dtype.names or ()):
            raise KeyError(f"Primary .cs '{src_path}' lacks 'uid' needed for passthrough alignment.")
        pt_idx, found = align_cs_passthrough(sub["uid"], pt)
        valid_idx = pt_idx[found]
        pt_sub = np.ascontiguousarray(pt[valid_idx])
        pt_parent = os.path.dirname(os.path.abspath(passthrough_out_path))
        if pt_parent:
            os.makedirs(pt_parent, exist_ok=True)
        with open(passthrough_out_path, "wb") as fh:
            np.save(fh, pt_sub, allow_pickle=False)
        n_pt_kept = int(pt_sub.shape[0])

    return n_kept, n_pt_kept


def cs_pose_to_vectors(pose: np.ndarray) -> np.ndarray:
    """Convert CryoSPARC Rodrigues axis-angle pose vectors to unit viewing vectors.

    Computes the exact standard Rodrigues action on ``e_z = (0, 0, 1)``:

        n(e) = R_std(e) @ e_z
             = ( w_y sin(theta) + w_x w_z (1 - cos(theta)),
                -w_x sin(theta) + w_y w_z (1 - cos(theta)),
                 cos(theta)     + w_z^2   (1 - cos(theta)) )

    where ``theta = ||e||``, ``w = e / theta``, and ``n = (0, 0, 1)`` for
    ``theta < 1e-12``. Matches RELION ``Euler_angles2direction(rot, tilt)``.
    """
    e = np.asarray(pose, dtype=np.float64)
    single = e.ndim == 1
    if single:
        e = e[None, :]
    if e.ndim != 2 or e.shape[1] != 3:
        raise ValueError(f"Expected pose array of shape (N, 3) or (3,), got {pose.shape}.")

    theta = np.linalg.norm(e, axis=1)
    small = theta < 1e-12
    safe_theta = np.where(small, 1.0, theta)
    w = np.where(small[:, None], 0.0, e / safe_theta[:, None])

    c = np.cos(theta)
    s = np.sin(theta)
    omc = 1.0 - c

    wx = w[:, 0]
    wy = w[:, 1]
    wz = w[:, 2]

    nx = np.where(small, 0.0, wy * s + wx * wz * omc)
    ny = np.where(small, 0.0, -wx * s + wy * wz * omc)
    nz = np.where(small, 1.0, c + wz * wz * omc)

    out = np.stack((nx, ny, nz), axis=1)
    # Normalize against tiny floating-point drift
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.where(norms > 0.0, norms, 1.0)
    return out[0] if single else out


def read_optics_pixel_size(path: str) -> Optional[float]:
    """Extract default pixel size (Angstrom) from a STAR ``data_optics`` or ``.cs`` file."""
    if is_cs_file(path):
        cs = read_cs(path)
        names = cs.dtype.names or ()
        for field in ("blob/psize_A", "alignments3D/psize_A", "location/micrograph_psize_A"):
            if field in names and cs.shape[0] > 0:
                val = float(cs[field][0])
                if val > 0.0:
                    return val
        return None

    try:
        opt = read_star_table(
            path,
            block_name="data_optics",
            columns=("_rlnImagePixelSize", "_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize"),
            float_columns=("_rlnImagePixelSize", "_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize"),
        )
        for col in ("_rlnImagePixelSize", "_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize"):
            if col in opt and len(opt[col]) > 0:
                val = float(opt[col][0])
                if val > 0.0:
                    return val
    except Exception:
        return None
    return None
