"""Before/after demo on a few fixed held-out items per skill.

For each item it prints the task (goal, failure summary, or design budget), the
base-model output, the trained-model output, the verifier breakdown, and the
simulated outcome reported by the verifier (wells within tolerance, recovered
wells, regret of the proposed batch). ``--reference`` shows the verified target
(oracle / SFT reference) when no model is available.

    PYTHONPATH=.:src python scripts/showcase/demo.py --reference
    PYTHONPATH=.:src python scripts/showcase/demo.py --base-model Qwen/Qwen3-1.7B --trained-model runs/showcase/grpo_s0/hf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from labpt.showcase.arms import run_llm_arm, skill_token_budget
from labpt.showcase.datasets import SKILLS, load_split
from labpt.showcase.evaluation import score_output
from labpt.showcase.gen_engine import CLI_ENGINES, load_for_engine

DEFAULT_INDICES = (0, 1)


def task_summary(row: dict[str, Any]) -> str:
    inp = row["input"]
    if row["skill"] == "protocol":
        return f"Goal: {inp['goal']}"
    if row["skill"] == "recovery":
        note = inp.get("operator_note") or ""
        n_steps = len(inp["protocol"].get("actions", [])) if isinstance(inp["protocol"], dict) else len(inp["protocol"])
        return (f"Run stopped at step {inp['failure_step']} ({n_steps} protocol actions); {len(inp['trace'])} trace records; "
                f"{len(inp['well_targets'])} target wells. Operator note: {note}")
    factors = ", ".join(f"{f['name']} [{f.get('lo')}, {f.get('hi')}]" for f in inp["factors"])
    return (f"Landscape {inp['landscape']}, objective {inp['objective']}; factors: {factors}; "
            f"{len(inp['observations'])} observations; next batch of {inp['budget']['batch_size']}.")


def outcome(res: dict[str, Any]) -> str:
    """Simulator-side facts from the verifier: hard violations, contamination, resources used, regret."""
    keep: dict[str, Any] = {}
    for k in ("n_hard_violations", "n_contam", "used"):
        if k in res:
            keep[k] = res[k]
    for k, v in (res.get("info") or {}).items():
        if isinstance(v, (int, float, str, bool)):
            keep[k] = v
    return json.dumps(keep, default=str)[:400]


def show(label: str, row: dict[str, Any], output: Any) -> None:
    res = score_output(row, output)
    text = output if isinstance(output, str) else json.dumps(output, separators=(",", ":"))
    print(f"  [{label}] output ({len(text)} chars): {text[:300]}{' ...' if len(text) > 300 else ''}")
    comps = ", ".join(f"{k}={v:.2f}" for k, v in res.get("components", {}).items())
    print(f"  [{label}] reward={res['total']:.3f} strict={res['strict_pass']} parsed={res['parsed']} error={res.get('error')}")
    print(f"  [{label}] components: {comps}")
    print(f"  [{label}] simulated outcome: {outcome(res)}")


def generate(model_path: str, skill: str, rows: list[dict], data: str, engine: str = "auto") -> list[str]:
    model, tok = load_for_engine(model_path, engine)
    max_new = int(skill_token_budget(load_split(data, skill, "train_sft", 2000), tok)["budget"])
    recs = run_llm_arm(model, tok, rows, "demo", max_new, engine=engine, model_path=model_path)
    return [r["output"] for r in recs]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--splits", nargs="+", default=["test_id", "test_ood"])
    ap.add_argument("--indices", nargs="+", type=int, default=list(DEFAULT_INDICES))
    ap.add_argument("--base-model")
    ap.add_argument("--trained-model")
    ap.add_argument("--reference", action="store_true", help="show the verified target output")
    ap.add_argument("--engine", default="auto", choices=CLI_ENGINES)
    args = ap.parse_args(argv)
    if not (args.base_model or args.trained_model or args.reference):
        ap.error("give --base-model / --trained-model and/or --reference")
    for skill in args.skills:
        for split in args.splits:
            all_rows = load_split(args.data, skill, split, max(args.indices) + 1)
            rows = [all_rows[i] for i in args.indices if i < len(all_rows)]
            base = generate(args.base_model, skill, rows, args.data, args.engine) if args.base_model else None
            trained = generate(args.trained_model, skill, rows, args.data, args.engine) if args.trained_model else None
            for j, row in enumerate(rows):
                print(f"\n=== {skill} / {split} / {row['id']}")
                print(f"  task: {task_summary(row)[:600]}")
                if base is not None:
                    show("base", row, base[j])
                if trained is not None:
                    show("trained", row, trained[j])
                if args.reference:
                    show(f"reference:{row['reference_source']}", row, row["reference"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
