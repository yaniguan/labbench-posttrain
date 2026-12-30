"""Verifier for Skill 3 (closed-loop experiment design).

The verifier scores a proposed batch on the hidden true landscape:

- ``feas_frac``: fraction of the ``B`` points that are in bounds, on the
  resolution grid, and preparable from the stocks with legal pipette volumes.
- ``r_regret = clip((max_i f(x_i) - f_rand) / (f* - f_rand), 0, 1)`` over the
  feasible points, where ``f_rand`` is the median of 256 random feasible points.
- ``r_info``: reduction of the Laplace-posterior variance of the response over
  the near-optimal set when the batch is added to the observations,
  linearized at the true parameters with the true heteroscedastic noise, and
  normalized by the reduction achieved by the oracle batch (capped at 1).
- ``r_pred = exp(-d / 0.1) * exp(-|y_hat - f(x_hat)| / (s * span))`` where ``d``
  is the RMS normalized distance from the claimed optimum to the nearest
  near-optimal point and ``s`` is 0.1 for under-claims and 0.05 for
  over-claims, so inflating ``predicted_value`` can only lose reward.
- ``r_improve``: 1 if the best feasible point beats the incumbent's true value.

``R = feas_frac * (0.50 r_regret + 0.25 r_info + 0.15 r_pred + 0.10 r_improve)``.
Strict pass: all points feasible and normalized regret <= 0.05.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..common.budget import json_extract_strict
from .landscapes import Landscape, landscape_from_item, laplace_covariance, predictive_variance

WEIGHTS = {"r_regret": 0.50, "r_info": 0.25, "r_pred": 0.15, "r_improve": 0.10}
COMPONENT_KEYS = ("feas_frac", "r_regret", "r_info", "r_pred", "r_improve")
STRICT_REGRET = 0.05
TOP_REQUIRED = frozenset({"analysis", "next_batch"})
TOP_OPTIONAL = frozenset({"rationale"})
ANALYSIS_KEYS = frozenset({"est_params", "predicted_optimum", "predicted_value"})
MAX_RATIONALE_WORDS = 60
PRED_DIST_SCALE = 0.1
PRED_UNDER_SCALE = 0.10
PRED_OVER_SCALE = 0.05


def _is_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def parse_skill3_output(output: Any) -> tuple[dict | None, str | None]:
    """Return ``(obj, None)`` for exactly one JSON object, else ``(None, error)``."""
    if isinstance(output, Mapping):
        return dict(output), None
    if not isinstance(output, str):
        return None, "output must be a JSON string or an object"
    value, err = json_extract_strict(output)
    if err is not None:
        return None, err
    if not isinstance(value, dict):
        return None, "top-level JSON value must be an object"
    return value, None


def validate_schema(item: Mapping[str, Any], obj: Mapping[str, Any]) -> str | None:
    """Return an error string if ``obj`` violates the Skill 3 output schema, else ``None``."""
    keys = set(obj.keys())
    if not TOP_REQUIRED <= keys:
        return f"missing keys: {sorted(TOP_REQUIRED - keys)}"
    extra = keys - TOP_REQUIRED - TOP_OPTIONAL
    if extra:
        return f"unknown keys: {sorted(extra)}"
    analysis = obj["analysis"]
    if not isinstance(analysis, Mapping) or set(analysis.keys()) != ANALYSIS_KEYS:
        return "analysis must have exactly est_params, predicted_optimum, predicted_value"
    model = item["input"]["model"]
    est = analysis["est_params"]
    if not isinstance(est, Mapping):
        return "est_params must be an object"
    unknown = set(est.keys()) - set(model["param_names"])
    if unknown:
        return f"unknown parameter names: {sorted(unknown)}"
    if not all(_is_number(v) for v in est.values()):
        return "est_params values must be finite numbers"
    names = {f["name"] for f in model["factors"]}
    opt = analysis["predicted_optimum"]
    if not isinstance(opt, Mapping) or set(opt.keys()) != names or not all(_is_number(v) for v in opt.values()):
        return "predicted_optimum must map exactly the active factors to numbers"
    if not _is_number(analysis["predicted_value"]):
        return "predicted_value must be a finite number"
    batch = obj["next_batch"]
    if not isinstance(batch, list):
        return "next_batch must be a list"
    for pt in batch:
        if not isinstance(pt, Mapping) or set(pt.keys()) != names:
            return "each next_batch point must map exactly the active factors"
    if "rationale" in obj:
        r = obj["rationale"]
        if not isinstance(r, str) or len(r.split()) > MAX_RATIONALE_WORDS:
            return f"rationale must be a string of at most {MAX_RATIONALE_WORDS} words"
    return None


def observation_matrix(land: Landscape, item: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    obs = item["input"]["observations"]
    X = land.as_matrix([o["x"] for o in obs])
    y = np.array([float(o["y"]) for o in obs])
    return X, y


def posterior_variance(land: Landscape, X: np.ndarray, Z: np.ndarray) -> float:
    """Mean Laplace predictive variance over ``Z`` given design ``X`` at the true parameters."""
    jac = land.jacobian(X)
    sd = land.noise_sd(land.response(X))
    cov = laplace_covariance(jac, sd, land.prior_std)
    return float(np.mean(predictive_variance(land.jacobian(Z), cov)))


def info_gain(land: Landscape, X_obs: np.ndarray, X_batch: np.ndarray, Z: np.ndarray) -> float:
    """Variance reduction over ``Z`` from adding ``X_batch`` to ``X_obs`` (non-negative)."""
    if X_batch.shape[0] == 0:
        return 0.0
    v0 = posterior_variance(land, X_obs, Z)
    v1 = posterior_variance(land, np.vstack([X_obs, X_batch]), Z)
    return max(0.0, v0 - v1)


def normalized_regret(f: float, f_star: float, span: float) -> float:
    return (f_star - f) / span


def pred_score(land: Landscape, hidden: Mapping[str, Any], x_hat: Mapping[str, float], y_hat: float) -> float:
    """Location-and-value accuracy of the claimed optimum (see module docstring)."""
    span = hidden["span"]
    v = land.snap(land.x_to_vec(x_hat))[0]
    near = land.as_matrix(hidden["near_opt"])
    d = float(np.min(np.sqrt(np.mean((land.normalize(near) - land.normalize(v)) ** 2, axis=1))))
    f_hat = float(land.response(v.reshape(1, -1))[0])
    err = float(y_hat) - f_hat
    scale = (PRED_OVER_SCALE if err > 0 else PRED_UNDER_SCALE) * span
    return math.exp(-d / PRED_DIST_SCALE) * math.exp(-abs(err) / scale)


def _result(**kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total": 0.0,
        "strict_pass": False,
        "parsed": False,
        "components": {k: 0.0 for k in COMPONENT_KEYS},
        "error": None,
        "info": {},
    }
    out.update(kw)
    return out


def verify_skill3(item: Mapping[str, Any], output: Any) -> dict[str, Any]:
    """Score a Skill 3 output (JSON text or dict) against the hidden landscape."""
    obj, err = parse_skill3_output(output)
    if obj is None:
        return _result(error=err)
    err = validate_schema(item, obj)
    if err is not None:
        return _result(error=err)
    batch_size = int(item["input"]["budget"]["batch_size"])
    batch = obj["next_batch"]
    if len(batch) != batch_size:
        return _result(parsed=True, error=f"next_batch has {len(batch)} points, expected {batch_size}")

    land = landscape_from_item(item)
    hidden = item["hidden"]
    f_star, span = float(hidden["f_star"]), float(hidden["span"])
    feas = [land.point_feasible(p) for p in batch]
    feasible = [p for p, (ok, _) in zip(batch, feas) if ok]
    feas_frac = len(feasible) / batch_size
    errors = sorted({e for ok, e in feas if not ok and e})

    if feasible:
        Xb = land.as_matrix(feasible)
        f_batch = land.response(Xb)
        best = float(np.max(f_batch))
        regret = normalized_regret(best, f_star, span)
        r_regret = float(np.clip(1.0 - regret, 0.0, 1.0))
        r_improve = 1.0 if best > float(hidden["incumbent"]["f_true"]) + 1e-12 else 0.0
        X_obs, _ = observation_matrix(land, item)
        Z = land.as_matrix(hidden["near_opt"])
        gain = info_gain(land, X_obs, Xb, Z)
        ref = float(hidden["info_ref"])
        r_info = 1.0 if ref <= 1e-15 else float(np.clip(gain / ref, 0.0, 1.0))
    else:
        best, regret = float("nan"), float("inf")
        r_regret = r_info = r_improve = 0.0

    analysis = obj["analysis"]
    r_pred = pred_score(land, hidden, analysis["predicted_optimum"], float(analysis["predicted_value"]))

    comps = {"feas_frac": feas_frac, "r_regret": r_regret, "r_info": r_info, "r_pred": r_pred, "r_improve": r_improve}
    total = feas_frac * sum(WEIGHTS[k] * comps[k] for k in WEIGHTS)
    strict = feas_frac == 1.0 and regret <= STRICT_REGRET
    return _result(
        total=float(total),
        strict_pass=bool(strict),
        parsed=True,
        components={k: float(v) for k, v in comps.items()},
        info={
            "normalized_regret": float(regret),
            "best_true": best,
            "n_feasible": len(feasible),
            "infeasible_reasons": errors,
        },
    )
