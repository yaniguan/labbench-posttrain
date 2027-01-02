"""Per-step training telemetry, the zero-variance abort rule, and NVTX ranges.

- :class:`ShowcaseStepLogger` writes one JSON line per optimizer step with a
  fixed set of fields, so SFT and GRPO runs of every arm are comparable.
- :class:`ZeroVarianceMonitor` implements the abort rule: stop when the
  fraction of zero-variance GRPO groups exceeds a threshold for too many
  consecutive steps.
- :func:`nvtx_range` labels rollout, scoring, forward, backward, and optimizer
  phases for Nsight Systems timelines; it is a no-op without CUDA.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

STEP_FIELDS = (
    "step",
    "stage",
    "loss",
    "reward_mean",
    "reward_std",
    "strict_rate",
    "reward_components",
    "kl_to_sft",
    "grad_norm",
    "clip_fraction",
    "entropy",
    "zero_variance_fraction",
    "response_len_mean",
    "truncation_rate",
    "rollout_s",
    "score_s",
    "train_s",
    "tokens_per_s",
    "gpu_mem_peak_gb",
)
NVTX_STAGES = ("rollout", "score", "fwd", "bwd", "opt")


def _torch() -> Any | None:
    try:
        import torch
    except ImportError:
        return None
    return torch


def cuda_peak_mem_gb() -> float | None:
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1e9, 3)


def _clean(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON types and non-finite floats to ``None``."""
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def group_zero_variance_fraction(rewards: Sequence[float], group_size: int, tol: float = 1e-8) -> float:
    """Fraction of consecutive groups of ``group_size`` rewards whose spread is at most ``tol``."""
    r = np.asarray(rewards, dtype=float)
    if group_size <= 0 or r.size == 0 or r.size % group_size:
        raise ValueError(f"need a non-empty reward list divisible by group_size={group_size}")
    groups = r.reshape(-1, group_size)
    return float(np.mean(np.ptp(groups, axis=1) <= tol))


def summarize_rewards(breakdowns: Sequence[Mapping[str, Any]], group_size: int | None = None) -> dict[str, Any]:
    """Aggregate verifier outputs (``total``, ``strict_pass``, ``components``) into step fields."""
    if not breakdowns:
        return {"reward_mean": None, "reward_std": None, "strict_rate": None, "reward_components": {}}
    totals = np.array([float(b.get("total", 0.0)) for b in breakdowns])
    comps: dict[str, list[float]] = {}
    for b in breakdowns:
        for k, v in (b.get("components") or {}).items():
            comps.setdefault(k, []).append(float(v))
    out: dict[str, Any] = {
        "reward_mean": float(totals.mean()),
        "reward_std": float(totals.std()),
        "strict_rate": float(np.mean([bool(b.get("strict_pass", False)) for b in breakdowns])),
        "reward_components": {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in comps.items()},
    }
    if group_size:
        out["zero_variance_fraction"] = group_zero_variance_fraction(totals, group_size)
    return out


class ShowcaseStepLogger:
    """Append-only per-step JSONL logger with the showcase's fixed field set.

    Missing fields are written as ``null``; ``reward_components`` may be given
    as ``{name: {"mean", "std"}}`` or as ``{name: [values]}``. Unknown keyword
    fields go under ``extra``. ``gpu_mem_peak_gb`` is filled from CUDA when not
    supplied.
    """

    def __init__(self, path: str | Path, run_meta: Mapping[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self.records: list[dict[str, Any]] = []
        if run_meta:
            self._write({"type": "run_meta", "time": time.time(), **_clean(dict(run_meta))})

    def _write(self, row: Mapping[str, Any]) -> None:
        self._fh.write(json.dumps(row, sort_keys=False) + "\n")
        self._fh.flush()

    def log(self, step: int, stage: str, **fields: Any) -> dict[str, Any]:
        comps = fields.pop("reward_components", None) or {}
        norm_comps: dict[str, dict[str, float]] = {}
        for k, v in comps.items():
            if isinstance(v, Mapping):
                norm_comps[k] = {"mean": float(v["mean"]), "std": float(v.get("std", 0.0))}
            else:
                arr = np.asarray(v, dtype=float).ravel()
                norm_comps[k] = {"mean": float(arr.mean()), "std": float(arr.std())}
        row: dict[str, Any] = {name: None for name in STEP_FIELDS}
        row.update({"step": int(step), "stage": str(stage), "reward_components": norm_comps})
        extra = {}
        for k, v in fields.items():
            if k in row:
                row[k] = v
            else:
                extra[k] = v
        if row["gpu_mem_peak_gb"] is None:
            row["gpu_mem_peak_gb"] = cuda_peak_mem_gb()
        if extra:
            row["extra"] = extra
        row = _clean(row)
        self.records.append(row)
        self._write(row)
        return row

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> ShowcaseStepLogger:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class ZeroVarianceMonitor:
    """Abort flag after ``patience`` consecutive steps with zero-variance fraction above ``threshold``."""

    def __init__(self, threshold: float = 0.30, patience: int = 20) -> None:
        if not 0.0 <= threshold <= 1.0 or patience < 1:
            raise ValueError("threshold must be in [0, 1] and patience >= 1")
        self.threshold = threshold
        self.patience = patience
        self.consecutive = 0
        self.max_consecutive = 0
        self.abort = False
        self.history: list[float] = []

    def update(self, zero_variance_fraction: float) -> bool:
        """Record one step; returns the (sticky) abort flag."""
        z = float(zero_variance_fraction)
        self.history.append(z)
        self.consecutive = self.consecutive + 1 if z > self.threshold else 0
        self.max_consecutive = max(self.max_consecutive, self.consecutive)
        if self.consecutive >= self.patience:
            self.abort = True
        return self.abort

    def reset(self) -> None:
        self.consecutive = 0
        self.abort = False


@contextlib.contextmanager
def nvtx_range(name: str) -> Iterator[None]:
    """Label a code region for Nsight Systems when CUDA is available; otherwise do nothing."""
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()
