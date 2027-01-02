"""Write results/showcase/metrics_live.json for an external supervisor, once or every ``--interval`` seconds.

Contents: the current stage (``<stages>/CURRENT``), stage markers (done / failed / skipped), job elapsed
hours and the estimated spend (``--price-per-hour`` x elapsed, an estimate), the latest per-step record
of the most recently updated ``steps.jsonl`` under ``runs/showcase`` (step, loss, reward, strict rate,
KL, tokens/s, peak memory), and the latest GPU sample from ``gpu_samples.csv``.

    PYTHONPATH=.:src python scripts/showcase/live_metrics.py --watch --interval 30 &
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

KEYS = ("step", "stage", "loss", "reward_mean", "reward_std", "strict_rate", "parse_rate", "kl_to_sft", "grad_norm",
        "zero_variance_fraction", "response_len_mean", "truncation_rate", "tokens_per_s", "step_time_s", "rollout_s",
        "train_s", "gpu_mem_peak_gb")


def _last_record(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") != "run_meta":
            return rec
    return None


def snapshot(args: argparse.Namespace) -> dict[str, Any]:
    stages = Path(args.stages)
    now = time.time()
    start = now
    if os.environ.get("JOB_START_EPOCH"):
        start = float(os.environ["JOB_START_EPOCH"])
    elif (stages / "JOB_START").exists():
        start = float((stages / "JOB_START").read_text().split()[0])
    current = (stages / "CURRENT").read_text().strip() if (stages / "CURRENT").exists() else None
    marks = {k: sorted(p.stem for p in stages.glob(f"*.{k}")) for k in ("done", "failed", "skipped")} if stages.exists() else {}
    stage_start = None
    if current and (stages / f"{current}.started").exists():
        stage_start = float((stages / f"{current}.started").read_text().split()[0])
    out: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "current_stage": current,
        "stage_elapsed_s": round(now - stage_start, 1) if stage_start else None,
        "job_elapsed_h": round((now - start) / 3600.0, 3), "price_per_hour": args.price_per_hour,
        "est_spend_usd": round((now - start) / 3600.0 * args.price_per_hour, 2), "stages": marks,
    }
    steps = sorted(Path(args.runs).rglob("steps.jsonl"), key=lambda p: p.stat().st_mtime) if Path(args.runs).exists() else []
    if steps:
        rec = _last_record(steps[-1]) or {}
        out["run"] = str(steps[-1].parent)
        out["run_updated_s_ago"] = round(now - steps[-1].stat().st_mtime, 1)
        extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
        out["latest"] = {
            k: (rec[k] if rec.get(k) is not None else extra.get(k, rec.get(k)))
            for k in KEYS
            if k in rec or k in extra
        }
    gpu = Path(args.gpu_csv)
    if gpu.exists():
        lines = gpu.read_text().splitlines()
        if len(lines) >= 2:
            out["gpu"] = dict(zip([h.strip() for h in lines[0].split(",")], [v.strip() for v in lines[-1].split(",")], strict=False))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="results/showcase/stages")
    ap.add_argument("--runs", default="runs/showcase")
    ap.add_argument("--gpu-csv", default="results/showcase/profile/gpu_samples.csv")
    ap.add_argument("--out", default="results/showcase/metrics_live.json")
    ap.add_argument("--price-per-hour", type=float, default=float(os.environ.get("PRICE_PER_HOUR", "4.89")))
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=float, default=30.0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        snap = snapshot(args)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, indent=1, default=str) + "\n")
        tmp.replace(out)
        if not args.watch:
            print(json.dumps(snap, indent=1, default=str))
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
