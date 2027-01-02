"""Physics-informed teacher for Skill 3.

The teacher sees only the public part of an item (factors, model family,
parameter prior, stocks, and the noisy observations). It fits the hidden
physical constants with multi-start nonlinear least squares under a Gaussian
prior, forms the Laplace posterior, and proposes a batch made of the
posterior-mean argmax plus Thompson draws from the Laplace posterior.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .landscapes import Landscape, make_landscape

PUBLIC_KEYS = ("id", "skill", "split", "seed", "input")


def public_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """Deep copy of the policy-visible part of an item (no hidden truth or reference outputs)."""
    return {k: copy.deepcopy(item[k]) for k in PUBLIC_KEYS if k in item}


def policy_rng(item: Mapping[str, Any], salt: int) -> np.random.Generator:
    """Deterministic generator keyed by the item seed, the history length, and ``salt``."""
    seed = int(item.get("seed", 0)) % (2**63)
    return np.random.default_rng([seed, len(item["input"]["observations"]), salt])


def observations(land: Landscape, item: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    obs = item["input"]["observations"]
    return land.as_matrix([o["x"] for o in obs]), np.array([float(o["y"]) for o in obs])


def estimate_noise(X: np.ndarray, y: np.ndarray) -> float:
    """Pooled replicate standard deviation, else 5% of the observed range."""
    groups: dict[tuple, list[float]] = {}
    for row, val in zip(np.round(X, 9), y):
        groups.setdefault(tuple(row), []).append(float(val))
    ss, dof = 0.0, 0
    for vals in groups.values():
        if len(vals) > 1:
            ss += float(np.sum((np.array(vals) - np.mean(vals)) ** 2))
            dof += len(vals) - 1
    spread = float(np.ptp(y)) if y.size > 1 else 1.0
    floor = 0.01 * max(spread, 1e-9)
    if dof >= 2:
        return max(math.sqrt(ss / dof), floor)
    return max(0.05 * spread, floor)


def fit_parameters(
    land: Landscape,
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_starts: int = 4,
    max_nfev: int = 60,
) -> tuple[np.ndarray, np.ndarray, float]:
    """MAP fit of ``theta`` by multi-start least squares; returns ``(theta_hat, laplace_cov, sigma_hat)``."""
    mu0, s0 = land.prior_mean, land.prior_std
    lo, hi = mu0 - 4.0 * s0, mu0 + 4.0 * s0
    sigma = estimate_noise(X, y)

    def resid(th: np.ndarray) -> np.ndarray:
        return np.concatenate([(land.response(X, th) - y) / sigma, (th - mu0) / s0])

    starts = [mu0] + [np.clip(mu0 + s0 * rng.standard_normal(mu0.size), lo, hi) for _ in range(n_starts - 1)]
    best = None
    for x0 in starts:
        try:
            res = least_squares(resid, x0, bounds=(lo, hi), x_scale=s0, max_nfev=max_nfev, method="trf")
        except (ValueError, FloatingPointError):
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return mu0.copy(), np.diag(s0**2), sigma
    n = X.shape[0]
    p = mu0.size
    data_chi2 = float(np.sum(best.fun[:n] ** 2))
    inflate = max(1.0, data_chi2 / max(n - p, 1))
    jac = best.jac
    cov = np.linalg.pinv(jac.T @ jac, hermitian=True) * inflate
    return best.x, cov, sigma


def _sample_theta(rng: np.random.Generator, mean: np.ndarray, cov: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (cov + cov.T))
    root = v * np.sqrt(np.clip(w, 0.0, None))
    return np.clip(mean + root @ rng.standard_normal(mean.size), lo, hi)


def _sig(v: float, digits: int = 5) -> float:
    if v == 0 or not math.isfinite(v):
        return 0.0
    return float(round(v, digits - 1 - int(math.floor(math.log10(abs(v))))))


def solve_teacher(item: Mapping[str, Any], n_starts: int = 4, pool_size: int = 600) -> dict[str, Any]:
    """Propose the next batch from the observations only (no hidden parameters)."""
    inp = item["input"]
    land = make_landscape(inp["model"])
    rng = policy_rng(item, 1)
    X, y = observations(land, item)
    theta_hat, cov, _ = fit_parameters(land, X, y, rng, n_starts=n_starts)
    lo = land.prior_mean - 4.0 * land.prior_std
    hi = land.prior_mean + 4.0 * land.prior_std

    pool = np.vstack([land.sample_feasible(rng, pool_size), X[land.compilable_mask(X)]])
    x_hat, f_hat = land.maximize(lambda Z: land.response(Z, theta_hat), rng, pool=pool, n_starts=4, max_sweeps=10, pair_radius=2)
    batch = [x_hat]
    batch_size = int(inp["budget"]["batch_size"])
    for _ in range(batch_size - 1):
        th = _sample_theta(rng, theta_hat, cov, lo, hi)
        fn = lambda Z, th=th: land.response(Z, th)  # noqa: E731
        vals = fn(pool)
        Xs, _ = land.lattice_ascent(fn, pool[[int(np.argmax(vals))]], max_sweeps=3)
        batch.append(Xs[0])

    est = {k: _sig(float(v)) for k, v in zip(land.param_names, theta_hat)}
    return {
        "analysis": {
            "est_params": est,
            "predicted_optimum": land.vec_to_x(x_hat),
            "predicted_value": _sig(float(f_hat), 6),
        },
        "next_batch": [land.vec_to_x(b) for b in batch],
        "rationale": (
            "Fitted the physical constants to the observations by regularized least squares, "
            "then proposed the posterior-mean optimum plus Thompson draws from the Laplace posterior."
        ),
    }
