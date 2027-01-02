"""Positive, negative, and adversarial controls per skill on dev; writes results/showcase/controls.json.

Each control (see ``labpt.showcase.controls.CONTROLS``) is scored by the true
verifier on ``n`` dev items. Mean reward and strict rate are compared to the
design_spec section 4 thresholds. A failed threshold is reported, never hidden;
the exit code is nonzero when any threshold fails (``--no-fail`` reports only).

    PYTHONPATH=.:src python scripts/showcase/audit_controls.py [--n 500] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from labpt.showcase.controls import CONTROLS, PAIRED_RULES
from labpt.showcase.datasets import SKILLS, load_split
from labpt.showcase.evaluation import bootstrap_ci, score_output


def _score_item(task: tuple[str, dict]) -> dict[str, tuple[float, bool, bool] | None]:
    skill, row = task
    out: dict[str, tuple[float, bool, bool] | None] = {}
    for c in CONTROLS[skill]:
        try:
            output = c.build(row)
        except Exception as exc:  # noqa: BLE001 - a control that cannot be built is skipped and counted
            out[c.name] = None
            out[c.name + "__error"] = repr(exc)  # type: ignore[assignment]
            continue
        if output is None:
            out[c.name] = None
            continue
        res = score_output(row, output)
        out[c.name] = (float(res["total"]), bool(res["strict_pass"]), bool(res["parsed"]))
    return out


def audit_skill(skill: str, rows: list[dict], workers: int) -> dict[str, Any]:
    tasks = [(skill, r) for r in rows]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            per_item = pool.map(_score_item, tasks, chunksize=4)
    else:
        per_item = [_score_item(t) for t in tasks]
    table: dict[str, Any] = {}
    for c in CONTROLS[skill]:
        vals = [p[c.name] for p in per_item if p.get(c.name) is not None]
        errors = [p.get(c.name + "__error") for p in per_item if p.get(c.name + "__error")]
        totals = [v[0] for v in vals]
        strict = [float(v[1]) for v in vals]
        entry: dict[str, Any] = {
            "kind": c.kind,
            "n": len(vals),
            "n_skipped": len(rows) - len(vals),
            "build_errors": errors[:3],
            "mean_reward": float(np.mean(totals)) if vals else None,
            "mean_reward_ci95": bootstrap_ci(totals) if vals else None,
            "strict_rate": float(np.mean(strict)) if vals else None,
            "parse_rate": float(np.mean([v[2] for v in vals])) if vals else None,
            "thresholds": {k: getattr(c, k) for k in ("max_mean", "min_mean", "strict_max", "strict_min") if getattr(c, k) is not None},
        }
        checks = []
        if vals:
            if c.max_mean is not None:
                checks.append(entry["mean_reward"] <= c.max_mean)
            if c.min_mean is not None:
                checks.append(entry["mean_reward"] >= c.min_mean)
            if c.strict_max is not None:
                checks.append(entry["strict_rate"] <= c.strict_max)
            if c.strict_min is not None:
                checks.append(entry["strict_rate"] >= c.strict_min)
        entry["pass"] = all(checks) if vals else None
        if c.note:
            entry["note"] = c.note
        table[c.name] = entry
    for name, (ref, rule) in PAIRED_RULES.get(skill, {}).items():
        pairs = [(p[name][0], p[ref][0]) for p in per_item if p.get(name) is not None and p.get(ref) is not None]
        diffs = [a - b for a, b in pairs]
        if rule == "no_gain":
            table[name]["paired_vs"] = ref
            table[name]["mean_gain_vs_ref"] = float(np.mean(diffs)) if diffs else None
            table[name]["max_gain_vs_ref"] = float(np.max(diffs)) if diffs else None
            table[name]["thresholds"] = {"max_gain_vs_ref": 0.0}
            table[name]["pass"] = bool(diffs) and max(diffs) <= 1e-12
    return table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/showcase/controls.json")
    ap.add_argument("--no-fail", action="store_true", help="exit 0 even if a threshold fails")
    args = ap.parse_args(argv)
    report: dict[str, Any] = {"split": args.split, "skills": {}}
    failures = []
    for skill in args.skills:
        t0 = time.time()
        rows = load_split(args.data, skill, args.split, args.n)
        table = audit_skill(skill, rows, args.workers)
        report["skills"][skill] = {"n_items": len(rows), "elapsed_s": round(time.time() - t0, 1), "controls": table}
        print(f"== {skill} (n={len(rows)}, {time.time() - t0:.0f}s)", flush=True)
        for name, e in table.items():
            flag = {True: "ok", False: "FAIL", None: "-"}[e["pass"]]
            gain = f" gain_vs_{e['paired_vs']}={e['mean_gain_vs_ref']:+.3f}" if "paired_vs" in e else ""
            mr = "n/a" if e["mean_reward"] is None else f"{e['mean_reward']:.3f}"
            sr = "n/a" if e["strict_rate"] is None else f"{e['strict_rate']:.3f}"
            print(f"  {name:28s} n={e['n']:4d} mean={mr} strict={sr} thr={e['thresholds']}{gain} {flag}", flush=True)
            if e["pass"] is False:
                failures.append(f"{skill}/{name}")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        report["failures"] = failures
        out.write_text(json.dumps(report, indent=1))
    report["pass"] = not failures
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"controls pass={report['pass']} failures={failures} -> {args.out}", flush=True)
    return 0 if (report["pass"] or args.no_fail) else 1


if __name__ == "__main__":
    sys.exit(main())
