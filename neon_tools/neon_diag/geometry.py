# -*- coding: utf-8 -*-
"""RELION Euler conventions, exact point-group matrices, Friedel ASU & Fibonacci grids.

Point-group definitions match RELION ``src/symmetries.cpp`` (GPL-2.0-or-later):
- ``C<n>``: n-fold rotation around Z
- ``D<n>``: n-fold rotation around Z + 2-fold rotation around X
- ``T``:    3-fold around Z + 2-fold around ``(0, sqrt(2/3), 1/sqrt(3))``
- ``O``:    4-fold around Z + 3-fold around ``(1, 1, 1) / sqrt(3)``
- ``I`` / ``I2``, ``I1``, ``I3``, ``I4``: icosahedral conventions matching RELION
- Improper groups (``CI``, ``CS``, ``CNH``, ``CNV``, ``SN``, ``DNV``, ``DNH``,
  ``TD``, ``TH``, ``OH``, ``IH`` / ``I1H..I4H``) also supported.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# RELION ZYZ Euler Angles <-> Unit Viewing Vectors & Rotation Matrices
# ---------------------------------------------------------------------------


def euler_to_vectors(rot_deg: np.ndarray, tilt_deg: np.ndarray) -> np.ndarray:
    """Convert RELION Euler ``(rot, tilt)`` in degrees to unit viewing vectors.

    Matches ``Euler_angles2direction`` in RELION ``src/euler.cpp``:
        v = (sin(tilt) * cos(rot), sin(tilt) * sin(rot), cos(tilt))
    """
    rot = np.deg2rad(np.asarray(rot_deg, dtype=np.float64))
    tilt = np.deg2rad(np.asarray(tilt_deg, dtype=np.float64))
    st = np.sin(tilt)
    ct = np.cos(tilt)
    vecs = np.stack((st * np.cos(rot), st * np.sin(rot), ct), axis=-1)
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.where(norms > 0.0, norms, 1.0)


def vectors_to_euler(vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert unit viewing vectors ``(N, 3)`` to RELION ``(rot_deg, tilt_deg)``.

    Matches ``Euler_direction2angles`` in RELION ``src/euler.cpp``:
    ``rot in [-180, 180]``, ``tilt in [0, 180]``, with ``rot = 0`` at poles.
    """
    v = np.asarray(vecs, dtype=np.float64)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v / np.where(norms > 0.0, norms, 1.0)
    z = np.clip(v[..., 2], -1.0, 1.0)
    tilt = np.rad2deg(np.arccos(z))
    rot = np.rad2deg(np.arctan2(v[..., 1], v[..., 0]))
    pole = (np.abs(tilt) < 1e-3) | (np.abs(tilt - 180.0) < 1e-3)
    rot = np.where(pole, 0.0, rot)
    return rot, tilt


def euler_to_matrices(
    rot_deg: np.ndarray,
    tilt_deg: np.ndarray,
    psi_deg: np.ndarray,
) -> np.ndarray:
    """Convert RELION ZYZ Euler angles ``(rot, tilt, psi)`` to 3x3 matrices.

    Matches ``Euler_angles2matrix`` in RELION ``src/euler.cpp``.
    """
    a = np.deg2rad(np.asarray(rot_deg, dtype=np.float64))
    b = np.deg2rad(np.asarray(tilt_deg, dtype=np.float64))
    g = np.deg2rad(np.asarray(psi_deg, dtype=np.float64))

    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cg, sg = np.cos(g), np.sin(g)

    cc, cs = cb * ca, cb * sa
    sc, ss = sb * ca, sb * sa

    shape = np.broadcast_shapes(a.shape, b.shape, g.shape)
    out = np.empty(shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = cg * cc - sg * sa
    out[..., 0, 1] = cg * cs + sg * ca
    out[..., 0, 2] = -cg * sb
    out[..., 1, 0] = -sg * cc - cg * sa
    out[..., 1, 1] = -sg * cs + cg * ca
    out[..., 1, 2] = sg * sb
    out[..., 2, 0] = sc
    out[..., 2, 1] = ss
    out[..., 2, 2] = cb
    return out


# ---------------------------------------------------------------------------
# Exact RELION Point-Group Symmetry Matrices (src/symmetries.cpp)
# ---------------------------------------------------------------------------


def rotation_matrix_axis_angle(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Right-handed 3x3 rotation matrix around ``axis`` by ``angle_rad``."""
    u = np.asarray(axis, dtype=np.float64)
    nrm = float(np.linalg.norm(u))
    if nrm == 0.0:
        raise ValueError("Rotation axis must be non-zero.")
    ux, uy, uz = u / nrm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    omc = 1.0 - c
    R = np.array(
        [
            [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
            [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
            [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
        ],
        dtype=np.float64,
    )
    R[np.abs(R) < 1e-14] = 0.0
    return R


def reflection_matrix(normal: Tuple[float, float, float]) -> np.ndarray:
    """3x3 Householder reflection across the plane orthogonal to ``normal``."""
    u = np.asarray(normal, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    R = np.eye(3, dtype=np.float64) - 2.0 * np.outer(u, u)
    R[np.abs(R) < 1e-14] = 0.0
    return R


def _close_matrix_group(generators: List[np.ndarray], tol: float = 1e-5, max_order: int = 512) -> np.ndarray:
    """Generate the finite subgroup of O(3) closed under multiplication."""
    mats: List[np.ndarray] = [np.eye(3, dtype=np.float64)]

    def _add_if_new(M: np.ndarray) -> bool:
        for existing in mats:
            if np.max(np.abs(M - existing)) < tol:
                return False
        M_clean = M.copy()
        M_clean[np.abs(M_clean) < 1e-14] = 0.0
        mats.append(M_clean)
        if len(mats) > max_order:
            raise RuntimeError(f"Symmetry group closure exceeded max_order={max_order}.")
        return True

    for G in generators:
        _add_if_new(G)

    idx = 0
    while idx < len(mats):
        A = mats[idx]
        for G in generators:
            _add_if_new(A @ G)
            _add_if_new(G @ A)
        idx += 1

    return np.stack(mats, axis=0)


@lru_cache(maxsize=64)
def point_group_matrices(symmetry: str) -> np.ndarray:
    """Return all ``(|G|, 3, 3)`` orthogonal matrices for a RELION point group.

    Matches RELION ``src/symmetries.cpp`` conventions exactly:
    - ``C<n>`` (n >= 1): order n
    - ``D<n>`` (n >= 1): order 2n, 2-fold along X ``(1, 0, 0)``
    - ``T``: order 12, 3-fold along Z, 2-fold along ``(0, sqrt(2/3), 1/sqrt(3))``
    - ``O``: order 24, 4-fold along Z, 3-fold along ``(1, 1, 1)/sqrt(3)``
    - ``I`` / ``I2``, ``I1``, ``I3``, ``I4``: order 60 icosahedral conventions
    """
    sym = symmetry.strip().upper()
    if not sym or sym == "C1":
        return np.eye(3, dtype=np.float64)[None, :, :]

    phi = 0.5 * (1.0 + math.sqrt(5.0))  # Golden ratio
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    # Exact icosahedral direction cosines
    s5 = 1.0 / math.sqrt(1.0 + phi * phi)       # ~0.5257311121191336
    c5 = phi / math.sqrt(1.0 + phi * phi)       # ~0.8506508083520400
    a3 = 1.0 / (phi * math.sqrt(3.0))           # ~0.3568220897730899
    b3 = phi / math.sqrt(3.0)                   # ~0.9341723589627157

    gens: List[np.ndarray] = []
    expected_order: int = 0

    m_cn = re.fullmatch(r"C(\d+)", sym)
    m_dn = re.fullmatch(r"D(\d+)", sym)
    m_cnh = re.fullmatch(r"C(\d+)H", sym)
    m_cnv = re.fullmatch(r"C(\d+)V", sym)
    m_sn = re.fullmatch(r"S(\d+)", sym)
    m_dnh = re.fullmatch(r"D(\d+)H", sym)
    m_dnv = re.fullmatch(r"D(\d+)V", sym)

    if m_cn:
        n = int(m_cn.group(1))
        if n < 1:
            raise ValueError(f"Invalid symmetry '{symmetry}'.")
        if n == 1:
            return np.eye(3, dtype=np.float64)[None, :, :]
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / n))
        expected_order = n
    elif m_dn:
        n = int(m_dn.group(1))
        if n < 1:
            raise ValueError(f"Invalid symmetry '{symmetry}'.")
        if n > 1:
            gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / n))
        gens.append(rotation_matrix_axis_angle((1.0, 0.0, 0.0), math.pi))
        expected_order = 2 * n
    elif sym == "CI":
        gens.append(-np.eye(3, dtype=np.float64))
        expected_order = 2
    elif sym == "CS":
        gens.append(reflection_matrix((0.0, 0.0, 1.0)))
        expected_order = 2
    elif m_cnh:
        n = int(m_cnh.group(1))
        if n < 1:
            raise ValueError(f"Order for Cnh symmetry must be >= 1, got '{symmetry}'.")
        if n > 1:
            gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / n))
        gens.append(reflection_matrix((0.0, 0.0, 1.0)))
        expected_order = 2 * n
    elif m_cnv:
        n = int(m_cnv.group(1))
        if n < 1:
            raise ValueError(f"Order for Cnv symmetry must be >= 1, got '{symmetry}'.")
        if n > 1:
            gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / n))
        gens.append(reflection_matrix((0.0, 1.0, 0.0)))
        expected_order = 2 * n
    elif m_sn:
        n = int(m_sn.group(1))
        if n < 2 or n % 2 != 0:
            raise ValueError(f"Order for Sn symmetry must be even >= 2, got '{symmetry}'.")
        # RELION symmetries.cpp: rot_axis (n/2) Z + inversion
        half_n = n // 2
        if half_n > 1:
            gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / half_n))
        gens.append(-np.eye(3, dtype=np.float64))
        expected_order = n
    elif m_dnh:
        n = int(m_dnh.group(1))
        if n < 1:
            raise ValueError(f"Order for Dnh symmetry must be >= 1, got '{symmetry}'.")
        if n > 1:
            gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / n))
        gens.append(rotation_matrix_axis_angle((1.0, 0.0, 0.0), math.pi))
        gens.append(reflection_matrix((0.0, 0.0, 1.0)))
        expected_order = 4 * n
    elif m_dnv:
        n = int(m_dnv.group(1))
        if n < 1:
            raise ValueError(f"Order for Dnv symmetry must be >= 1, got '{symmetry}'.")
        if n > 1:
            gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / n))
        gens.append(rotation_matrix_axis_angle((1.0, 0.0, 0.0), math.pi))
        gens.append(reflection_matrix((1.0, 0.0, 0.0)))
        expected_order = 4 * n
    elif sym == "T":
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / 3.0))
        gens.append(rotation_matrix_axis_angle((0.0, math.sqrt(2.0 / 3.0), inv_sqrt3), math.pi))
        expected_order = 12
    elif sym == "TD":
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / 3.0))
        gens.append(rotation_matrix_axis_angle((0.0, math.sqrt(2.0 / 3.0), inv_sqrt3), math.pi))
        gens.append(reflection_matrix((math.sqrt(2.0), math.sqrt(6.0), 0.0)))
        expected_order = 24
    elif sym == "TH":
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 2.0 * math.pi / 3.0))
        gens.append(rotation_matrix_axis_angle((0.0, -math.sqrt(2.0 / 3.0), -inv_sqrt3), math.pi))
        gens.append(-np.eye(3, dtype=np.float64))
        expected_order = 24
    elif sym == "O":
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 0.5 * math.pi))
        gens.append(rotation_matrix_axis_angle((inv_sqrt3, inv_sqrt3, inv_sqrt3), 2.0 * math.pi / 3.0))
        expected_order = 24
    elif sym == "OH":
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), 0.5 * math.pi))
        gens.append(rotation_matrix_axis_angle((inv_sqrt3, inv_sqrt3, inv_sqrt3), 2.0 * math.pi / 3.0))
        gens.append(reflection_matrix((0.0, 1.0, 1.0)))
        expected_order = 48
    elif sym in ("I", "I2", "IH", "I2H"):
        gens.append(rotation_matrix_axis_angle((0.0, 0.0, 1.0), math.pi))
        gens.append(rotation_matrix_axis_angle((s5, 0.0, c5), 2.0 * math.pi / 5.0))
        gens.append(rotation_matrix_axis_angle((0.0, a3, b3), 2.0 * math.pi / 3.0))
        if sym.endswith("H"):
            gens.append(reflection_matrix((1.0, 0.0, 0.0)))
            expected_order = 120
        else:
            expected_order = 60
    elif sym in ("I1", "I1H"):
        gens.append(rotation_matrix_axis_angle((1.0, 0.0, 0.0), math.pi))
        gens.append(rotation_matrix_axis_angle((c5, 0.0, -s5), 2.0 * math.pi / 5.0))
        gens.append(rotation_matrix_axis_angle((b3, a3, 0.0), 2.0 * math.pi / 3.0))
        if sym.endswith("H"):
            gens.append(reflection_matrix((0.0, 0.0, -1.0)))
            expected_order = 120
        else:
            expected_order = 60
    elif sym in ("I3", "I3H"):
        # Exact rotation of I2 around Y by -atan(1/phi) so 5-fold lies on +Z
        alpha = -math.atan2(s5, c5)
        Ry = rotation_matrix_axis_angle((0.0, 1.0, 0.0), alpha)
        ax2 = tuple(Ry @ np.array([0.0, 0.0, 1.0]))
        ax5 = (0.0, 0.0, 1.0)
        ax3 = tuple(Ry @ np.array([0.0, a3, b3]))
        gens.append(rotation_matrix_axis_angle(ax2, math.pi))
        gens.append(rotation_matrix_axis_angle(ax5, 2.0 * math.pi / 5.0))
        gens.append(rotation_matrix_axis_angle(ax3, 2.0 * math.pi / 3.0))
        if sym.endswith("H"):
            gens.append(reflection_matrix((c5, 0.0, s5)))
            expected_order = 120
        else:
            expected_order = 60
    elif sym in ("I4", "I4H"):
        # Exact rotation of I2 around Y by +atan(1/phi) matching RELION symmetries.cpp
        alpha = math.atan2(s5, c5)
        Ry = rotation_matrix_axis_angle((0.0, 1.0, 0.0), alpha)
        ax2 = tuple(Ry @ np.array([0.0, 0.0, 1.0]))
        ax5 = tuple(Ry @ np.array([s5, 0.0, c5]))
        ax3 = tuple(Ry @ np.array([0.0, a3, b3]))
        gens.append(rotation_matrix_axis_angle(ax2, math.pi))
        gens.append(rotation_matrix_axis_angle(ax5, 2.0 * math.pi / 5.0))
        gens.append(rotation_matrix_axis_angle(ax3, 2.0 * math.pi / 3.0))
        if sym.endswith("H"):
            gens.append(reflection_matrix((c5, 0.0, -s5)))
            expected_order = 120
        else:
            expected_order = 60
    else:
        raise ValueError(
            f"Unsupported RELION symmetry group '{symmetry}'. "
            "Supported: C<n>, D<n>, T, O, I/I1/I2/I3/I4 (and standard improper variants)."
        )

    G = _close_matrix_group(gens, tol=1e-5, max_order=max(256, expected_order * 2))
    if expected_order and G.shape[0] != expected_order:
        raise RuntimeError(
            f"Internal error: symmetry '{symmetry}' generated order {G.shape[0]}, "
            f"expected {expected_order}."
        )
    return G


@lru_cache(maxsize=64)
def friedel_group_matrices(symmetry: str) -> np.ndarray:
    """Return deduplicated matrices for the Friedel-extended group ``G x {+I, -I}``."""
    G = point_group_matrices(symmetry)
    neg_I = -np.eye(3, dtype=np.float64)
    # Check if -I is already in G
    if any(np.max(np.abs(m - neg_I)) < 1e-5 for m in G):
        return G.copy()
    return np.concatenate([G, -G], axis=0)


# Generic irrational unit anchor strictly off every symmetry axis/plane of all finite groups
_ASU_ANCHOR = np.array([0.2141592653589793, 0.4718281828459045, 0.8551962149127431], dtype=np.float64)
_ASU_ANCHOR /= np.linalg.norm(_ASU_ANCHOR)


def fold_to_friedel_asu(vecs: np.ndarray, symmetry: str = "C1") -> np.ndarray:
    """Fold unit viewing vectors canonically into the Friedel-reduced ASU of ``G x {+-I}``.

    Two viewing directions lie in the same ``G x {+-I}`` orbit if and only if
    they map to the same canonical folded vector (up to floating-point precision).
    """
    v = np.asarray(vecs, dtype=np.float64)
    single = v.ndim == 1
    if single:
        v = v[None, :]
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"Expected vectors of shape (N, 3), got {vecs.shape}.")

    norms = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / np.where(norms > 0.0, norms, 1.0)

    sym = symmetry.strip().upper() or "C1"
    # Fast exact path for C1 (upper hemisphere z >= 0)
    if sym == "C1":
        flip = (v[:, 2] < 0.0) | ((v[:, 2] == 0.0) & (v[:, 1] < 0.0)) | (
            (v[:, 2] == 0.0) & (v[:, 1] == 0.0) & (v[:, 0] < 0.0)
        )
        out = np.where(flip[:, None], -v, v)
        return out[0] if single else out

    # Fast exact path for C<n> (upper hemisphere z >= 0, phi in [0, 2*pi/n))
    m_cn = re.fullmatch(r"C(\d+)", sym)
    if m_cn:
        n = int(m_cn.group(1))
        flip = (v[:, 2] < 0.0) | ((v[:, 2] == 0.0) & (v[:, 1] < 0.0)) | (
            (v[:, 2] == 0.0) & (v[:, 1] == 0.0) & (v[:, 0] < 0.0)
        )
        u = np.where(flip[:, None], -v, v)
        sector = 2.0 * math.pi / n
        phi = np.mod(np.arctan2(u[:, 1], u[:, 0]), 2.0 * math.pi)
        phi_fold = np.mod(phi, sector)
        # For odd n on the equator (z == 0), -I shifts azimuth by pi == pi/n (mod 2*pi/n)
        if n % 2 == 1:
            eq = u[:, 2] == 0.0
            if np.any(eq):
                phi_fold = np.where(eq, np.mod(phi, 0.5 * sector), phi_fold)
        r_xy = np.hypot(u[:, 0], u[:, 1])
        out = np.stack((r_xy * np.cos(phi_fold), r_xy * np.sin(phi_fold), u[:, 2]), axis=1)
        return out[0] if single else out

    # General exact Voronoi fundamental domain of G_tilde = G x {+-I} around generic anchor.
    # For each v, compute orbit {R @ v : R in G_tilde} and pick the unique image
    # maximizing dot(R @ v, anchor) with deterministic lexicographic tie-breaking.
    G_tilde = friedel_group_matrices(sym)  # (K, 3, 3)
    # Precompute anchor images: dot(R @ v, a) = dot(v, R^T @ a)
    # Wait: R @ v has z-component = dot(v, R[2, :]).
    n_pts = v.shape[0]
    out = np.empty_like(v)
    a_pull = np.einsum("kij,i->kj", G_tilde, _ASU_ANCHOR)  # (K, 3) = R_k^T @ a
    # Tiny irrational secondary tie-breaker vector orthogonal to anchor
    t_vec = np.array([0.7320508075688772, -0.5830951894845301, 0.3523127981234567], dtype=np.float64)
    t_vec -= np.dot(t_vec, _ASU_ANCHOR) * _ASU_ANCHOR
    t_vec /= np.linalg.norm(t_vec)
    t_pull = np.einsum("kij,i->kj", G_tilde, t_vec)

    chunk = 16384
    for i0 in range(0, n_pts, chunk):
        vc = v[i0 : i0 + chunk]  # (C, 3)
        scores = vc @ a_pull.T + 1e-11 * (vc @ t_pull.T)  # (C, K)
        best_k = np.argmax(scores, axis=1)  # (C,)
        # Apply R_{best_k} @ vc
        R_best = G_tilde[best_k]  # (C, 3, 3)
        out[i0 : i0 + chunk] = np.einsum("cij,cj->ci", R_best, vc)

    return out[0] if single else out


# ---------------------------------------------------------------------------
# Fibonacci Sphere, Upper Hemisphere & Friedel-Reduced ASU Bins
# ---------------------------------------------------------------------------


_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def fibonacci_sphere(n_points: int) -> np.ndarray:
    """Generate ``n_points`` nearly uniform equal-area unit vectors on ``S^2``."""
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}.")
    j = np.arange(n_points, dtype=np.float64)
    z = 1.0 - 2.0 * (j + 0.5) / float(n_points)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = j * _GOLDEN_ANGLE
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def fibonacci_hemisphere(n_points: int) -> np.ndarray:
    """Generate ``n_points`` nearly uniform equal-area unit vectors on ``S^2_+`` (z > 0)."""
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}.")
    j = np.arange(n_points, dtype=np.float64)
    z = (j + 0.5) / float(n_points)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = j * _GOLDEN_ANGLE
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def fibonacci_asu_bins(n_bins: int, symmetry: str = "C1") -> np.ndarray:
    """Generate ~``n_bins`` equal-area Fibonacci bin centers inside the Friedel-reduced ASU.

    For ``C1``, returns exactly ``n_bins`` upper-hemisphere Fibonacci points.
    For general point groups ``G``, generates ``n_bins * |G x {+-I}|`` full-sphere
    Fibonacci points and retains those lying inside the canonical Friedel-reduced
    Voronoi ASU (exact solid angle ``4*pi / |G x {+-I}|``).
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    sym = symmetry.strip().upper() or "C1"
    if sym == "C1":
        return fibonacci_hemisphere(n_bins)

    m_cn = re.fullmatch(r"C(\d+)", sym)
    if m_cn:
        n = int(m_cn.group(1))
        hemi = fibonacci_hemisphere(n_bins * n)
        phi = np.mod(np.arctan2(hemi[:, 1], hemi[:, 0]), 2.0 * math.pi)
        in_asu = phi < (2.0 * math.pi / n)
        pts = hemi[in_asu]
        return pts if pts.shape[0] > 0 else hemi[:1]

    G_tilde = friedel_group_matrices(sym)
    order = int(G_tilde.shape[0])
    full = fibonacci_sphere(n_bins * order)
    # Point lies in the canonical Voronoi ASU iff identity (index 0 in G_tilde) maximizes dot(R@x, anchor)
    a_pull = np.einsum("kij,i->kj", G_tilde, _ASU_ANCHOR)
    scores = full @ a_pull.T  # (M, K)
    best_k = np.argmax(scores, axis=1)
    pts = full[best_k == 0]
    return pts if pts.shape[0] > 0 else _ASU_ANCHOR[None, :].copy()


def assign_to_asu_bins(
    vecs: np.ndarray,
    bin_centers: np.ndarray,
    symmetry: str = "C1",
    chunk_size: int = 16384,
) -> np.ndarray:
    """Assign each viewing vector to its nearest Friedel-ASU bin with zero seam artifacts.

    Maximizes ``max_{R in G} |v . (R @ c_b)|`` over all bins ``b`` and symmetry
    operations ``R in G``, guaranteeing exact invariance under ``G x {+-I}``.
    """
    v = np.asarray(vecs, dtype=np.float64)
    c = np.asarray(bin_centers, dtype=np.float64)
    if v.shape[0] == 0:
        return np.empty(0, dtype=np.int64)

    G = point_group_matrices(symmetry)  # (K, 3, 3)
    K = G.shape[0]
    B = c.shape[0]
    # Expand bin centers under G: (B, K, 3) -> (B * K, 3)
    c_exp = np.einsum("kij,bj->bki", G, c).reshape(B * K, 3)
    c_exp_T = np.ascontiguousarray(c_exp.T)  # (3, B * K)

    out = np.empty(v.shape[0], dtype=np.int64)
    # Adjust chunk size so temporary matrix (chunk * B * K * 8 B) stays <= ~64 MB
    eff_chunk = max(256, min(chunk_size, int(8_000_000 // max(1, B * K))))
    for i0 in range(0, v.shape[0], eff_chunk):
        vc = v[i0 : i0 + eff_chunk]
        # abs(dot) automatically incorporates Friedel +-I symmetry!
        dots = np.abs(vc @ c_exp_T)  # (C, B * K)
        best_flat = np.argmax(dots, axis=1)
        out[i0 : i0 + eff_chunk] = best_flat // K
    return out
