"""Reward floor and difficulty filter for the lean_proof env: how often does a one-line automation
tactic already prove the target? Items that `simp`/`aesop`/`omega`/... close carry no learning signal
and should be dropped (or down-weighted) before RL.

  LEAN_CHECK_PROJECT=/path/to/mathlib_project python scripts/lean_proof_baselines.py \
      --data data/lean_papers --split val --n 30 --workers 6 --out outputs/lean_proof_baselines.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bioenvs.lean_check import checker_from_env, full_target  # noqa: E402

TACTICS = ["by rfl", "by simp", "by omega", "by norm_num", "by aesop", "by decide", "by exact?"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "lean_papers")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tactics", nargs="*", default=TACTICS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    checker = checker_from_env()
    if checker is None:
        raise SystemExit("set LEAN_CHECK_PROJECT (or LEAN_CHECK_CMD)")
    checker.timeout = a.timeout
    rows = [json.loads(ln) for ln in (a.data / f"{a.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    contexts = json.loads((a.data / "contexts.json").read_text(encoding="utf-8"))
    rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))

    def target(r):
        return full_target(r.get("namespace", ""), r["target"])

    jobs = [(r, t) for r in rows for t in ["<reference>"] + a.tactics]

    def run(job):
        r, tac = job
        body = r["reference_proof"] if tac == "<reference>" else tac
        ctx = contexts[r["context_id"]][: r["context_chars"]]
        res = checker.check(ctx, r["header"], body, target(r), r["statement_sha256"])
        return r["id"], tac, res.ok, res.seconds, res.reason[:120]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run, jobs))
    per = {}
    for tac in ["<reference>"] + a.tactics:
        sub = [x for x in results if x[1] == tac]
        secs = sorted(x[3] for x in sub)
        per[tac] = {"n": len(sub), "ok": sum(x[2] for x in sub),
                    "median_seconds": round(secs[len(secs) // 2], 2) if secs else None}
    ref_ok = {x[0] for x in results if x[1] == "<reference>" and x[2]}
    any_auto = {x[0] for x in results if x[1] not in ("<reference>",) and x[2]}
    summary = {"split": a.split, "n_tasks": len(rows), "per_tactic": per,
               "reference_ok": len(ref_ok), "solved_by_any_tactic": len(any_auto),
               "hard_and_verified": len(ref_ok - any_auto), "wall_seconds": round(time.time() - t0, 1),
               "workers": a.workers, "failures": sorted({x[4] for x in results if not x[2] and x[1] == "<reference>"})}
    print(json.dumps(summary, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
