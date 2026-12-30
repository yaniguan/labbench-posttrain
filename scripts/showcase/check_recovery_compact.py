"""Check the compact recovery prompt: length, exact round trip, and preserved diagnostic signal.

For each recovery item the script

1. measures prompt tokens (approximate counter, or ``--tokenizer``) for the
   previous rendering (``json.dumps(public_input)``) and the compact rendering,
   zero-shot and 3-shot (fixed and retrieval demonstrations from train_sft);
2. checks that ``parse_compact(render_compact(view)) == view``;
3. runs the teacher and the heuristic on the raw input and on
   ``expand_input(view)`` (exactly the values the prompt shows) and scores both
   with the unchanged verifier.

Writes results/showcase/recovery_compact.json; exits nonzero when the round trip
fails, the zero-shot p99 is at least ``--max-p99``, or a mean score drops by more
than ``--max-drop``.

    PYTHONPATH=.:src python scripts/showcase/check_recovery_compact.py --n 500 --workers 8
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

from labpt.showcase.common.budget import approx_token_count
from labpt.showcase.datasets import load_split
from labpt.showcase.prompts import SCHEMAS, SYSTEM_PROMPT, format_prompt, public_input, select_few_shot, task_view
from labpt.showcase.skill2_recovery import heuristic_solve, teacher_solve, verify_skill2
from labpt.showcase.skill2_recovery.compact import expand_input, parse_compact, render_compact

_TOK: Any = None


def _count(text: str) -> int:
    return approx_token_count(text, _TOK)


def _legacy_messages(item: dict, shots: list[dict]) -> list[dict[str, str]]:
    """The previous rendering: one compact-JSON public input per user turn."""
    def task(x: dict) -> str:
        return "Task input:\n" + json.dumps(public_input(x), separators=(",", ":"), ensure_ascii=True)

    msgs = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + SCHEMAS["recovery"].split("\nInput format:")[0]}]
    for ex in shots:
        msgs += [{"role": "user", "content": task(ex)}, {"role": "assistant", "content": json.dumps(ex["sft_target"], separators=(",", ":"))}]
    msgs.append({"role": "user", "content": task(item)})
    return msgs


def _tokens(msgs: list[dict[str, str]]) -> int:
    return sum(_count(m["content"]) for m in msgs)


def _score_item(row: dict) -> dict[str, Any]:
    view = task_view(row)
    text = render_compact(view)
    roundtrip = parse_compact(text) == json.loads(json.dumps(view))
    expanded = dict(row, input=dict(row["input"], **expand_input(view)))
    out: dict[str, Any] = {"id": row["id"], "roundtrip": roundtrip}
    for name, fn in (("teacher", teacher_solve), ("heuristic", heuristic_solve)):
        for tag, it in (("raw", row), ("compact", expanded)):
            try:
                res = verify_skill2(row, fn(it))
                out[f"{name}_{tag}"] = (float(res["total"]), bool(res["strict_pass"]))
            except Exception as exc:  # noqa: BLE001 - a solver crash is recorded as zero
                out[f"{name}_{tag}"] = (0.0, False)
                out[f"{name}_{tag}_error"] = repr(exc)
    return out


def _pct(xs: list[int]) -> dict[str, float]:
    a = np.asarray(xs, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def main() -> int:
    global _TOK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--splits", nargs="+", default=["dev", "test_ood"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--pool-rows", type=int, default=2000, help="train_sft rows in the few-shot pool (as run_baselines)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer name/path; default is the approximate counter")
    ap.add_argument("--max-p99", type=float, default=6000.0)
    ap.add_argument("--max-drop", type=float, default=0.02)
    ap.add_argument("--out", default="results/showcase/recovery_compact.json")
    args = ap.parse_args()
    if args.tokenizer:
        from transformers import AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained(args.tokenizer)

    t0 = time.time()
    pool = load_split(args.data, "recovery", "train_sft", args.pool_rows)
    report: dict[str, Any] = {"counter": args.tokenizer or "approx_token_count", "n_per_split": args.n, "splits": {}}
    ok = True
    for split in args.splits:
        rows = load_split(args.data, "recovery", split, args.n)
        lens: dict[str, list[int]] = {k: [] for k in ("legacy_0shot", "compact_0shot", "legacy_3shot_fixed", "compact_3shot_fixed", "compact_3shot_retrieval")}
        fixed = select_few_shot(pool, rows[0], mode="fixed", k=3)
        for row in rows:
            lens["legacy_0shot"].append(_tokens(_legacy_messages(row, [])))
            lens["compact_0shot"].append(_tokens(format_prompt(row)))
            lens["legacy_3shot_fixed"].append(_tokens(_legacy_messages(row, fixed)))
            lens["compact_3shot_fixed"].append(_tokens(format_prompt(row, fixed)))
            lens["compact_3shot_retrieval"].append(_tokens(format_prompt(row, select_few_shot(pool, row, mode="retrieval", k=3))))
        with mp.get_context("fork").Pool(args.workers) as p:
            per = p.map(_score_item, rows, chunksize=4)
        entry: dict[str, Any] = {"n": len(rows), "prompt_tokens": {k: _pct(v) for k, v in lens.items()}}
        entry["roundtrip_exact"] = float(np.mean([r["roundtrip"] for r in per]))
        for name in ("teacher", "heuristic"):
            raw = np.array([r[f"{name}_raw"][0] for r in per])
            cmp_ = np.array([r[f"{name}_compact"][0] for r in per])
            entry[name] = {
                "raw_mean": float(raw.mean()),
                "compact_mean": float(cmp_.mean()),
                "raw_strict": float(np.mean([r[f"{name}_raw"][1] for r in per])),
                "compact_strict": float(np.mean([r[f"{name}_compact"][1] for r in per])),
                "mean_drop": float(raw.mean() - cmp_.mean()),
                "identical_score_frac": float(np.mean(np.isclose(raw, cmp_, atol=1e-9))),
                "errors": sum(1 for r in per if f"{name}_compact_error" in r),
            }
            if entry[name]["mean_drop"] > args.max_drop:
                ok = False
        if entry["roundtrip_exact"] < 1.0 or entry["prompt_tokens"]["compact_0shot"]["p99"] >= args.max_p99:
            ok = False
        report["splits"][split] = entry
        print(json.dumps({split: entry}, indent=1), flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["pass"] = ok
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}; pass={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
