# -*- coding: utf-8 -*-
"""Pure NumPy 1D K in {1, 2} EM Gaussian Mixture Model (GPL-2.0-or-later clean-room).

Implements:
- Optional ``--log-scale`` transform with strict ``x > 0`` validation and
  same-space BIC comparison: ``delta_BIC = 2*(ll_2 - ll_1) - 3*ln(N)``.
- Variance floor ``sigma_k^2 >= 1e-6 * Var(z)`` and constant-array guard.
- Exact quadratic Bayes decision boundary with linear fallback
  (``|a| < 1e-12 / Var(z)``) and no-root-in-(mu_0, mu_1) guard.
- Ashman's D separation statistic and unimodality refusal guard.

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class GMM1DResult:
    """Result of fitting 1D K=1 and K=2 Gaussian Mixture Models."""

    n_total: int
    n_finite: int
    log_scale: bool

    # K=1 parameters (in modeling space z: x if linear, ln(x) if log_scale)
    mu1: float
    std1: float
    ll1: float
    bic1: float

    # K=2 parameters sorted by mu_0 <= mu_1 (in modeling space z)
    weights: Tuple[float, float]
    means_z: Tuple[float, float]
    stds_z: Tuple[float, float]
    ll2: float
    bic2: float
    delta_bic: float  # BIC_1 - BIC_2 = 2*(ll2 - ll1) - 3*ln(N); >0 favors K=2
    ashman_d: float

    # Bayes decision boundary
    has_interior_boundary: bool
    boundary_z: Optional[float]
    boundary: Optional[float]  # Back-transformed exp(boundary_z) if log_scale else boundary_z
    is_bimodal: bool
    unimodal_reasons: List[str]
    converged: bool
    n_iter: int

    def posterior_upper(self, values: np.ndarray) -> np.ndarray:
        """Compute posterior P(component=1 | x) for each input value."""
        x = np.asarray(values, dtype=np.float64)
        if self.log_scale:
            z = np.where(x > 0.0, np.log(np.where(x > 0.0, x, 1.0)), -np.inf)
        else:
            z = x
        w0, w1 = self.weights
        m0, m1 = self.means_z
        s0, s1 = self.stds_z
        if s0 <= 0.0 or s1 <= 0.0 or w0 <= 0.0 or w1 <= 0.0:
            return np.ones_like(z, dtype=np.float64)
        lp0 = math.log(w0) - 0.5 * (_LOG_2PI + 2.0 * math.log(s0) + ((z - m0) / s0) ** 2)
        lp1 = math.log(w1) - 0.5 * (_LOG_2PI + 2.0 * math.log(s1) + ((z - m1) / s1) ** 2)
        hi = np.maximum(lp0, lp1)
        p1 = np.exp(lp1 - hi) / (np.exp(lp0 - hi) + np.exp(lp1 - hi))
        return np.where(np.isfinite(z), p1, 0.0)

    def to_summary_dict(self) -> Dict[str, Any]:
        means_orig = (
            (float(math.exp(self.means_z[0])), float(math.exp(self.means_z[1])))
            if self.log_scale
            else (float(self.means_z[0]), float(self.means_z[1]))
        )
        return {
            "n_total": int(self.n_total),
            "n_finite": int(self.n_finite),
            "log_scale": bool(self.log_scale),
            "k1_mean_z": float(self.mu1),
            "k1_std_z": float(self.std1),
            "ll1": float(self.ll1),
            "bic1": float(self.bic1),
            "k2_weights": [float(self.weights[0]), float(self.weights[1])],
            "k2_means_z": [float(self.means_z[0]), float(self.means_z[1])],
            "k2_means_orig_scale": [means_orig[0], means_orig[1]],
            "k2_stds_z": [float(self.stds_z[0]), float(self.stds_z[1])],
            "ll2": float(self.ll2),
            "bic2": float(self.bic2),
            "delta_bic": float(self.delta_bic),
            "ashman_d": float(self.ashman_d),
            "has_interior_boundary": bool(self.has_interior_boundary),
            "boundary_z": None if self.boundary_z is None else float(self.boundary_z),
            "boundary": None if self.boundary is None else float(self.boundary),
            "is_bimodal": bool(self.is_bimodal),
            "unimodal_reasons": list(self.unimodal_reasons),
            "converged": bool(self.converged),
            "n_iter": int(self.n_iter),
        }


def _solve_bayes_boundary(
    w0: float,
    w1: float,
    mu0: float,
    mu1: float,
    var0: float,
    var1: float,
    var_data: float,
) -> Tuple[bool, Optional[float]]:
    """Solve w0 * N(z; mu0, var0) == w1 * N(z; mu1, var1) strictly inside (mu0, mu1).

    Uses linear fallback when |a| < 1e-12 / Var(z) and guards against the
    no-interior-root case (when one component dominates across all of [mu0, mu1]).
    """
    if mu1 <= mu0 or w0 <= 0.0 or w1 <= 0.0 or var0 <= 0.0 or var1 <= 0.0:
        return False, None

    a = 0.5 / var1 - 0.5 / var0
    b = mu0 / var0 - mu1 / var1
    c = (
        0.5 * (mu1 * mu1) / var1
        - 0.5 * (mu0 * mu0) / var0
        + math.log((w0 * math.sqrt(var1)) / (w1 * math.sqrt(var0)))
    )

    eps_a = 1e-12 / max(var_data, 1e-30)
    candidates: List[float] = []

    if abs(a) < eps_a:
        # Linear fallback: b * z + c = 0
        if abs(b) > 1e-15:
            z_lin = -c / b
            if mu0 < z_lin < mu1:
                candidates.append(z_lin)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for root in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
                if mu0 < root < mu1:
                    candidates.append(root)

    if not candidates:
        return False, None
    if len(candidates) == 1:
        return True, float(candidates[0])

    # If 2 interior roots exist, select the crossing where log(w1 N1) - log(w0 N0)
    # has positive derivative (i.e., transitions from component 0 to component 1)
    # Derivative of (a z^2 + b z + c) = log(p0/p1) is 2*a*z + b; we want p1/p0 increasing
    # -> log(p0/p1) decreasing -> 2*a*z + b < 0.
    upward = [r for r in candidates if (2.0 * a * r + b) < 0.0]
    if upward:
        return True, float(upward[0])
    mid = 0.5 * (mu0 + mu1)
    best = min(candidates, key=lambda r: abs(r - mid))
    return True, float(best)


def _run_em_2comp(
    z: np.ndarray,
    init_mu: Tuple[float, float],
    init_var: Tuple[float, float],
    init_w: Tuple[float, float],
    var_floor: float,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], float, bool, int]:
    """Run one deterministic 2-component 1D EM optimization with variance floor."""
    n = float(z.size)
    w0, w1 = float(init_w[0]), float(init_w[1])
    m0, m1 = float(init_mu[0]), float(init_mu[1])
    v0 = max(float(init_var[0]), var_floor)
    v1 = max(float(init_var[1]), var_floor)

    prev_ll = -math.inf
    converged = False
    n_iter = 0
    w_eps = 1e-12

    for it in range(1, max_iter + 1):
        n_iter = it
        log_w0 = math.log(max(w0, w_eps))
        log_w1 = math.log(max(w1, w_eps))
        lp0 = log_w0 - 0.5 * (_LOG_2PI + math.log(v0) + ((z - m0) ** 2) / v0)
        lp1 = log_w1 - 0.5 * (_LOG_2PI + math.log(v1) + ((z - m1) ** 2) / v1)

        hi = np.maximum(lp0, lp1)
        e0 = np.exp(lp0 - hi)
        e1 = np.exp(lp1 - hi)
        denom = e0 + e1
        ll = float(np.sum(hi + np.log(denom)))

        if it > 1 and abs(ll - prev_ll) <= tol * (1.0 + abs(ll)):
            converged = True
            prev_ll = ll
            break
        prev_ll = ll

        r1 = e1 / denom
        r0 = 1.0 - r1
        n0 = float(np.sum(r0))
        n1 = float(np.sum(r1))

        if n0 <= 1e-12 or n1 <= 1e-12:
            # Component collapsed; return cleanly without NaN
            break

        w0 = max(w_eps, min(1.0 - w_eps, n0 / n))
        w1 = 1.0 - w0
        m0 = float(np.dot(r0, z) / n0)
        m1 = float(np.dot(r1, z) / n1)
        v0 = max(float(np.dot(r0, (z - m0) ** 2) / n0), var_floor)
        v1 = max(float(np.dot(r1, (z - m1) ** 2) / n1), var_floor)

    # Final exact log-likelihood at converged parameters
    lp0 = math.log(max(w0, w_eps)) - 0.5 * (_LOG_2PI + math.log(v0) + ((z - m0) ** 2) / v0)
    lp1 = math.log(max(w1, w_eps)) - 0.5 * (_LOG_2PI + math.log(v1) + ((z - m1) ** 2) / v1)
    hi = np.maximum(lp0, lp1)
    final_ll = float(np.sum(hi + np.log(np.exp(lp0 - hi) + np.exp(lp1 - hi))))

    # Canonical ordering: mu0 <= mu1
    if m0 > m1:
        w0, w1 = w1, w0
        m0, m1 = m1, m0
        v0, v1 = v1, v0

    return (w0, w1), (m0, m1), (v0, v1), final_ll, converged, n_iter


def fit_gmm_1d(
    values: np.ndarray,
    log_scale: bool = False,
    min_delta_bic: float = 10.0,
    min_ashman_d: float = 2.0,
    min_weight: float = 0.01,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> GMM1DResult:
    """Fit 1D K=1 and K=2 Gaussian Mixture Models and test for bimodality."""
    raw = np.asarray(values, dtype=np.float64).ravel()
    n_total = int(raw.size)
    finite = raw[np.isfinite(raw)]
    n_finite = int(finite.size)

    if n_finite == 0:
        raise ValueError("Input array contains no finite values for GMM fitting.")

    if log_scale:
        n_nonpos = int(np.sum(finite <= 0.0))
        if n_nonpos > 0:
            raise ValueError(
                f"--log-scale requires strictly positive values, but {n_nonpos}/{n_finite} "
                f"finite values are <= 0 (min={float(np.min(finite)):.6g})."
            )
        z = np.log(finite)
    else:
        z = finite

    mu1 = float(np.mean(z))
    var_data = float(np.mean((z - mu1) ** 2))
    std1 = math.sqrt(max(var_data, 0.0))

    # Constant-array or tiny-sample guard
    if n_finite < 4 or var_data <= 0.0 or std1 <= 1e-15 * max(1.0, abs(mu1)):
        return GMM1DResult(
            n_total=n_total,
            n_finite=n_finite,
            log_scale=log_scale,
            mu1=mu1,
            std1=std1,
            ll1=0.0,
            bic1=0.0,
            weights=(0.0, 1.0),
            means_z=(mu1, mu1),
            stds_z=(std1, std1),
            ll2=0.0,
            bic2=0.0,
            delta_bic=0.0,
            ashman_d=0.0,
            has_interior_boundary=False,
            boundary_z=None,
            boundary=None,
            is_bimodal=False,
            unimodal_reasons=["constant_or_insufficient_data"],
            converged=True,
            n_iter=0,
        )

    # K=1 exact MLE log-likelihood & BIC in modeling space z
    ll1 = -0.5 * n_finite * (_LOG_2PI + math.log(var_data) + 1.0)
    ln_n = math.log(float(n_finite))
    bic1 = -2.0 * ll1 + 2.0 * ln_n

    var_floor = max(1e-6 * var_data, 1e-30)

    # Deterministic multi-start initializations spanning symmetric & skewed mixtures
    q = np.percentile(z, [10, 20, 25, 40, 50, 60, 75, 80, 90])
    starts = [
        ((q[2], q[6]), (0.25 * var_data, 0.25 * var_data), (0.5, 0.5)),
        ((q[0], q[5]), (0.20 * var_data, 0.30 * var_data), (0.2, 0.8)),
        ((q[3], q[8]), (0.30 * var_data, 0.20 * var_data), (0.8, 0.2)),
        ((q[1], q[7]), (0.15 * var_data, 0.15 * var_data), (0.35, 0.65)),
        ((mu1 - 0.8 * std1, mu1 + 0.8 * std1), (0.5 * var_data, 0.5 * var_data), (0.5, 0.5)),
    ]

    best = None
    for init_mu, init_var, init_w in starts:
        cand = _run_em_2comp(
            z=z,
            init_mu=init_mu,
            init_var=init_var,
            init_w=init_w,
            var_floor=var_floor,
            max_iter=max_iter,
            tol=tol,
        )
        if best is None or cand[3] > best[3]:
            best = cand

    assert best is not None
    (w0, w1), (m0, m1), (v0, v1), ll2, converged, n_iter = best
    s0, s1 = math.sqrt(v0), math.sqrt(v1)

    bic2 = -2.0 * ll2 + 5.0 * ln_n
    # Same-space delta_BIC = BIC_1 - BIC_2 = 2*(ll2 - ll1) - 3*ln(N)
    delta_bic = 2.0 * (ll2 - ll1) - 3.0 * ln_n
    ashman_d = math.sqrt(2.0) * abs(m1 - m0) / math.sqrt(v0 + v1)

    has_b, bz = _solve_bayes_boundary(w0, w1, m0, m1, v0, v1, var_data)
    boundary = (math.exp(bz) if log_scale else bz) if (has_b and bz is not None) else None

    reasons: List[str] = []
    if delta_bic < min_delta_bic:
        reasons.append(f"delta_bic={delta_bic:.2f} < {min_delta_bic:.2f}")
    if ashman_d < min_ashman_d:
        reasons.append(f"ashman_d={ashman_d:.3f} < {min_ashman_d:.3f}")
    if min(w0, w1) < min_weight:
        reasons.append(f"min_weight={min(w0, w1):.4f} < {min_weight:.4f}")
    if not has_b:
        reasons.append("no_bayes_boundary_in_(mu0,mu1)")

    is_bimodal = len(reasons) == 0

    return GMM1DResult(
        n_total=n_total,
        n_finite=n_finite,
        log_scale=log_scale,
        mu1=mu1,
        std1=std1,
        ll1=ll1,
        bic1=bic1,
        weights=(w0, w1),
        means_z=(m0, m1),
        stds_z=(s0, s1),
        ll2=ll2,
        bic2=bic2,
        delta_bic=delta_bic,
        ashman_d=ashman_d,
        has_interior_boundary=has_b,
        boundary_z=bz,
        boundary=boundary,
        is_bimodal=is_bimodal,
        unimodal_reasons=reasons,
        converged=converged,
        n_iter=n_iter,
    )
