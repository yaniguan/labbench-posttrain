"""Throughput, step-time breakdown, GPU sampling, and NVTX summary for the showcase runs.

Inputs (whatever exists):

- per-step JSONL: ``runs/showcase/**/steps.jsonl`` (SFT: ``train_s``, ``tokens_per_s``; GRPO:
  ``rollout_s``, ``score_s``, ``fwd_bwd_s``, ``opt_s``, ``step_time_s``, ``tokens_per_s``);
- GPU sampling CSV from ``nvidia-smi --query-gpu=... -l 5`` (``<out>/gpu_samples.csv``, started by run_lambda.sh);
- Nsight Systems stats CSVs (``<out>/nsys_*/stats_nvtx_sum.csv``) and the ``.nsys-rep`` timelines;
- torch profiler traces (``<out>/torch_*/trace.json``).

Writes ``<out>/summary.json`` and ``<out>/summary.md``.

    PYTHONPATH=.:src python scripts/showcase/profile_summary.py --out results/showcase/profile
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PHASES = ("rollout_s", "score_s", "fwd_bwd_s", "opt_s", "train_s")


def _num(v: Any) -> float | None:
    try:
        f = float(str(v).strip().split()[0])
    except (ValueError, IndexError):
        return None
    return f if np.isfinite(f) else None


def _row_value(row: dict[str, Any], key: str) -> Any:
    val = row.get(key)
    if val is not None:
        return val
    extra = row.get("extra")
    return extra.get(key) if isinstance(extra, dict) else None


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def run_stats(path: Path) -> dict[str, Any] | None:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("type") != "run_meta" and r.get("step") is not None]
    if not rows:
        return None
    stage = rows[-1].get("stage")
    out: dict[str, Any] = {"run": _display_path(path.parent), "stage": stage, "steps": len(rows)}
    for key in ("step_time_s", "tokens_per_s", "gpu_mem_peak_gb", *PHASES):
        vals = [
            float(v)
            for r in (rows[1:] or rows)
            if isinstance((v := _row_value(r, key)), (int, float)) and not isinstance(v, bool) and np.isfinite(v)
        ]  # skip the warm-up step
        if vals:
            out[key] = {"mean": float(np.mean(vals)), "p50": float(np.median(vals)), "max": float(np.max(vals))}
    step = out.get("step_time_s", {}).get("mean")
    if step:
        out["phase_fraction"] = {p: round(out[p]["mean"] / step, 4) for p in PHASES if p in out and p != "train_s"}
    return out


def gpu_stats(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open() as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return None
    head = [h.strip() for h in rows[0]]
    cols: dict[str, list[float]] = {}
    for r in rows[1:]:
        for h, v in zip(head, r, strict=False):
            f = _num(v)
            if f is not None:
                cols.setdefault(h, []).append(f)
    out: dict[str, Any] = {"samples": len(rows) - 1, "file": _display_path(path)}
    for h, vals in cols.items():
        if any(k in h for k in ("utilization", "memory.used", "power.draw", "temperature")):
            out[h] = {"mean": float(np.mean(vals)), "p95": float(np.percentile(vals, 95)), "max": float(np.max(vals))}
    return out


def nvtx_stats(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        name = r.get("Range") or r.get("Name") or ""
        out.append({"range": name, "total_ns": _num(r.get("Total Time (ns)")), "instances": _num(r.get("Instances")),
                    "pct": _num(r.get("Time (%)"))})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/showcase/profile")
    ap.add_argument("--runs", default="runs/showcase")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [s for p in sorted(Path(args.runs).rglob("steps.jsonl")) if (s := run_stats(p))]
    nsys = {d.name: {"nvtx": nvtx_stats(d / "stats_nvtx_sum.csv"), "timeline": _display_path(d / "showcase.nsys-rep"),
                     "timeline_exists": (d / "showcase.nsys-rep").exists()} for d in sorted(out.glob("nsys_*")) if d.is_dir()}
    torch_traces = {d.name: _display_path(d / "trace.json") for d in sorted(out.glob("torch_*")) if (d / "trace.json").exists()}
    report = {"runs": runs, "gpu": gpu_stats(out / "gpu_samples.csv"), "nsys": nsys, "torch_traces": torch_traces}
    (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")

    lines = ["# Profile summary", "", "| Run | Stage | Steps | step s (mean) | tokens/s (mean) | peak GPU GB | rollout | score | fwd_bwd | opt |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        f = r.get("phase_fraction", {})
        cell = lambda k: f"{f[k]:.0%}" if k in f else "-"  # noqa: E731
        st, tp, mem = r.get("step_time_s", {}).get("mean"), r.get("tokens_per_s", {}).get("mean"), r.get("gpu_mem_peak_gb", {}).get("max")
        lines.append(f"| {r['run']} | {r['stage']} | {r['steps']} | {st if st is None else round(st, 2)} | {tp if tp is None else round(tp, 1)} | "
                     f"{mem} | {cell('rollout_s')} | {cell('score_s')} | {cell('fwd_bwd_s')} | {cell('opt_s')} |")
    if report["gpu"]:
        lines += ["", "GPU sampling: " + ", ".join(f"{k}: mean {v['mean']:.1f}, p95 {v['p95']:.1f}" for k, v in report["gpu"].items() if isinstance(v, dict))]
    for name, n in nsys.items():
        lines += ["", f"Nsight `{name}`: timeline `{n['timeline']}` ({'present' if n['timeline_exists'] else 'missing'})"]
        for r in sorted(n["nvtx"], key=lambda x: -(x["total_ns"] or 0))[:10]:
            lines.append(f"- {r['range']}: {(r['total_ns'] or 0) / 1e9:.2f} s over {int(r['instances'] or 0)} ranges")
    for name, p in torch_traces.items():
        lines.append(f"- torch profiler `{name}`: `{p}` (chrome://tracing or Perfetto)")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
