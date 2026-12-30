"""Equal-information baselines for Skill 3, all computed from the observations only.

- :func:`gp_ei_baseline`: q-batch Gaussian-process expected improvement with
  an ARD Matern-5/2 kernel (marginal-likelihood hyperparameters) and the
  kriging-believer heuristic, the standard self-driving-lab baseline.
- :func:`naive_grid_baseline`: a Latin hypercube snapped to the lattice.
- :func:`repeat_incumbent_baseline`: ``B`` replicates of the best observed point.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

from .landscapes import Landscape, make_landscape
from .teacher import observations, policy_rng

SQRT5 = math.sqrt(5.0)


def matern52(A: np.ndarray, B: np.ndarray, lengthscales: np.ndarray, signal_var: float) -> np.ndarray:
    """ARD Matern-5/2 kernel matrix between rows of ``A`` and ``B``."""
    d = (A[:, None, :] - B[None, :, :]) / lengthscales
    r = np.sqrt(np.maximum(np.sum(d * d, axis=-1), 0.0))
    return signal_var * (1.0 + SQRT5 * r + 5.0 / 3.0 * r * r) * np.exp(-SQRT5 * r)


class GaussianProcess:
    """Zero-mean GP on standardized targets with fitted ARD Matern-5/2 hyperparameters."""

    BOUNDS = (math.log(0.03), math.log(5.0))

    def __init__(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_restarts: int = 3) -> None:
        self.X = np.asarray(X, dtype=float)
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y)) or 1.0
        self.y = (np.asarray(y, dtype=float) - self.y_mean) / self.y_std
        self._fit(rng, n_restarts)
        self._factor()

    def _unpack(self, p: np.ndarray) -> tuple[np.ndarray, float, float]:
        d = self.X.shape[1]
        return np.exp(p[:d]), float(np.exp(p[d])), float(np.exp(p[d + 1]))

    def _nll(self, p: np.ndarray) -> float:
        ls, sf2, sn2 = self._unpack(p)
        K = matern52(self.X, self.X, ls, sf2) + (sn2 + 1e-8) * np.eye(len(self.y))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve(c, self.y)
        return float(0.5 * self.y @ alpha + np.sum(np.log(np.diag(c[0]))))

    def _fit(self, rng: np.random.Generator, n_restarts: int) -> None:
        d = self.X.shape[1]
        bounds = [self.BOUNDS] * d + [(math.log(0.05), math.log(20.0)), (math.log(1e-4), math.log(1.0))]
        starts = [np.array([math.log(0.3)] * d + [0.0, math.log(0.05)])]
        for _ in range(n_restarts - 1):
            starts.append(np.array([rng.uniform(lo, hi) for lo, hi in bounds]))
        best_p, best_v = starts[0], self._nll(starts[0])
        for p0 in starts:
            res = minimize(self._nll, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
            if res.fun < best_v:
                best_p, best_v = res.x, float(res.fun)
        self.params = best_p

    def _factor(self) -> None:
        ls, sf2, sn2 = self._unpack(self.params)
        self.ls, self.sf2, self.sn2 = ls, sf2, sn2
        K = matern52(self.X, self.X, ls, sf2) + (sn2 + 1e-8) * np.eye(len(self.y))
        self.chol = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.chol, self.y)

    def add_fantasy(self, x: np.ndarray, y_std_units: float) -> None:
        """Append a kriging-believer observation (standardized units) without refitting hyperparameters."""
        self.X = np.vstack([self.X, x.reshape(1, -1)])
        self.y = np.append(self.y, y_std_units)
        self._factor()

    def predict(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and standard deviation in standardized units."""
        Ks = matern52(Z, self.X, self.ls, self.sf2)
        mu = Ks @ self.alpha
        v = cho_solve(self.chol, Ks.T)
        var = np.maximum(self.sf2 - np.sum(Ks * v.T, axis=1), 1e-12)
        return mu, np.sqrt(var)


def expected_improvement(mu: np.ndarray, sd: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


def _analysis(land: Landscape, x: np.ndarray, value: float) -> dict[str, Any]:
    return {"est_params": {}, "predicted_optimum": land.vec_to_x(x), "predicted_value": float(round(value, 6))}


def gp_ei_baseline(item: Mapping[str, Any], pool_size: int = 1500) -> dict[str, Any]:
    """q-batch GP-EI with the kriging believer, using only the observations."""
    land = make_landscape(item["input"]["model"])
    rng = policy_rng(item, 2)
    X, y = observations(land, item)
    Xn = land.normalize(X)
    gp = GaussianProcess(Xn, y, rng)
    pool = land.sample_feasible(rng, pool_size)
    pool_n = land.normalize(pool)

    mu_obs, _ = gp.predict(Xn)
    mu_pool, _ = gp.predict(pool_n)
    cand = np.vstack([X, pool])
    cand_mu = np.concatenate([mu_obs, mu_pool])
    k = int(np.argmax(cand_mu))
    x_hat, y_hat = cand[k], float(cand_mu[k]) * gp.y_std + gp.y_mean

    batch = []
    best = float(np.max(gp.y))
    for _ in range(int(item["input"]["budget"]["batch_size"])):
        mu, sd = gp.predict(pool_n)
        j = int(np.argmax(expected_improvement(mu, sd, best)))
        batch.append(pool[j])
        gp.add_fantasy(pool_n[j], float(mu[j]))
        best = max(best, float(mu[j]))
    return {
        "analysis": _analysis(land, x_hat, y_hat),
        "next_batch": [land.vec_to_x(b) for b in batch],
        "rationale": "Matern-5/2 Gaussian process with expected improvement and kriging-believer batching.",
    }


def latin_hypercube(land: Landscape, n: int, rng: np.random.Generator) -> np.ndarray:
    """Latin hypercube over the factor box, snapped to the lattice / choice set."""
    X = np.empty((n, land.dim))
    for j, f in enumerate(land.factors):
        u = (rng.permutation(n) + rng.uniform(size=n)) / n
        if f.is_discrete:
            ch = np.asarray(f.choices)
            X[:, j] = ch[np.minimum((u * ch.size).astype(int), ch.size - 1)]
        else:
            X[:, j] = f.lo + u * (f.hi - f.lo)
    return land.snap(X)


def naive_grid_baseline(item: Mapping[str, Any]) -> dict[str, Any]:
    """Space-filling Latin hypercube batch; infeasible points move to the nearest feasible point."""
    land = make_landscape(item["input"]["model"])
    rng = np.random.default_rng([int(item.get("seed", 0)) % (2**63), 4242])
    B = int(item["input"]["budget"]["batch_size"])
    X = latin_hypercube(land, B, rng)
    bad = ~land.compilable_mask(X)
    if bad.any():
        pool = land.sample_feasible(rng, 1000)
        pool_n = land.normalize(pool)
        for i in np.flatnonzero(bad):
            j = int(np.argmin(np.sum((pool_n - land.normalize(X[i])) ** 2, axis=1)))
            X[i] = pool[j]
    Xo, yo = observations(land, item)
    k = int(np.argmax(yo))
    return {
        "analysis": _analysis(land, Xo[k], float(yo[k])),
        "next_batch": [land.vec_to_x(x) for x in X],
        "rationale": "Space-filling Latin hypercube over the factor box.",
    }


def repeat_incumbent_baseline(item: Mapping[str, Any]) -> dict[str, Any]:
    """``B`` replicates of the best observed point."""
    land = make_landscape(item["input"]["model"])
    X, y = observations(land, item)
    k = int(np.argmax(y))
    B = int(item["input"]["budget"]["batch_size"])
    x = land.vec_to_x(X[k])
    return {
        "analysis": _analysis(land, X[k], float(y[k])),
        "next_batch": [dict(x) for _ in range(B)],
        "rationale": "Replicate the best observed condition.",
    }
