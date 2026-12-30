"""Variance filter for GRPO prompts: sample G completions per train_grpo prompt from the SFT checkpoint.

A prompt is kept when its mean true-verifier reward lies in [0.15, 0.85] and its
reward std is at least 0.05 (``scripts/posttrain/pass_rate_filter._prompt_keep``).
Writes per skill ``<out>/<skill>.json`` (kept fraction, zero-variance fraction,
reward stats, kept ids) and ``<out>/<skill>_prompts.jsonl``, plus a combined
``<out>/kept_ids.json`` for ``train_grpo.py --keep-ids``.

    PYTHONPATH=.:src python scripts/showcase/filter_grpo_prompts.py --model runs/showcase/sft/hf --n 2000 --group-size 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from labpt.showcase.arms import run_llm_arm, skill_token_budget
from labpt.showcase.datasets import SKILLS, load_split
from labpt.showcase.gen_engine import CLI_ENGINES, close_engines, engine_report, engine_status, load_for_engine

def _load_prompt_keep():
    """``_prompt_keep`` from scripts/posttrain/pass_rate_filter.py (scripts/ is not a package)."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "posttrain" / "pass_rate_filter.py"
    spec = importlib.util.spec_from_file_location("showcase_pass_rate_filter", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod._prompt_keep


_prompt_keep = _load_prompt_keep()

KEEP_LOW, KEEP_HIGH, MIN_STD = 0.15, 0.85, 0.05


def filter_skill(model: Any, tok: Any, rows: list[dict], group_size: int, max_new: int, temperature: float,
                 seed: int, batch_size: int, engine: str = "auto", model_path: str | None = None) -> tuple[list[dict], dict[str, Any]]:
    recs = run_llm_arm(model, tok, rows, "sft_filter", max_new, temperature=temperature, num_samples=group_size,
                       seed=seed, batch_size=batch_size, engine=engine, model_path=model_path)
    by_id: dict[str, list[dict]] = {}
    for r in recs:
        by_id.setdefault(r["id"], []).append(r)
    per_prompt = []
    for row in rows:
        rs = by_id.get(row["id"], [])
        tot = np.array([r["total"] for r in rs], dtype=float)
        mean, std = float(tot.mean()), float(tot.std())
        per_prompt.append({
            "id": row["id"], "mean_reward": mean, "std_reward": std,
            "strict_rate": float(np.mean([r["strict_pass"] for r in rs])),
            "parse_rate": float(np.mean([r["parsed"] for r in rs])),
            "truncation_rate": float(np.mean([r["truncated"] for r in rs])),
            "zero_variance": bool(np.ptp(tot) <= 1e-8),
            "keep": _prompt_keep(mean, std, low=KEEP_LOW, high=KEEP_HIGH, min_std=MIN_STD) and std >= MIN_STD,
        })
    n = max(1, len(per_prompt))
    stats = {
        "n_prompts": len(per_prompt),
        "group_size": group_size,
        "kept": sum(p["keep"] for p in per_prompt),
        "kept_fraction": sum(p["keep"] for p in per_prompt) / n,
        "zero_variance_fraction": sum(p["zero_variance"] for p in per_prompt) / n,
        "mean_reward": float(np.mean([p["mean_reward"] for p in per_prompt])) if per_prompt else None,
        "strict_rate": float(np.mean([p["strict_rate"] for p in per_prompt])) if per_prompt else None,
        "parse_rate": float(np.mean([p["parse_rate"] for p in per_prompt])) if per_prompt else None,
        "rule": {"mean_in": [KEEP_LOW, KEEP_HIGH], "min_std": MIN_STD},
    }
    return per_prompt, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="SFT checkpoint (HF format)")
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--split", default="train_grpo")
    ap.add_argument("--n", type=int, default=None, help="candidate prompts per skill (default: all)")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default: ceil(1.3 * p99) of train_sft references")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--engine", default="auto", choices=CLI_ENGINES, help="generation engine (labpt.showcase.gen_engine)")
    ap.add_argument("--out", default="results/showcase/grpo_filter")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_for_engine(args.model, args.engine, device=args.device)
    kept_all: dict[str, list[str]] = {}
    for skill in args.skills:
        t0 = time.time()
        rows = load_split(args.data, skill, args.split, args.n)
        max_new = args.max_new_tokens or int(skill_token_budget(load_split(args.data, skill, "train_sft", 2000), tok)["budget"])
        per_prompt, stats = filter_skill(model, tok, rows, args.group_size, max_new, args.temperature, args.seed, args.batch_size,
                                         engine=args.engine, model_path=args.model)
        stats.update({"skill": skill, "model": args.model, "engine": engine_report(), "engine_used": engine_status["used"], "max_new_tokens": max_new, "wall_s": round(time.time() - t0, 1)})
        kept_all[skill] = [p["id"] for p in per_prompt if p["keep"]]
        stats["kept_ids"] = kept_all[skill]
        with (out / f"{skill}_prompts.jsonl").open("w") as fh:
            for p in per_prompt:
                fh.write(json.dumps(p) + "\n")
        (out / f"{skill}.json").write_text(json.dumps(stats, indent=1))
        print(f"{skill}: kept {stats['kept']}/{stats['n_prompts']} ({stats['kept_fraction']:.3f}); "
              f"zero-variance {stats['zero_variance_fraction']:.3f}; mean reward {stats['mean_reward']:.3f} ({stats['wall_s']}s)", flush=True)
    (out / "kept_ids.json").write_text(json.dumps({"kept_ids": kept_all}, indent=1))
    close_engines()
    return 0


if __name__ == "__main__":
    sys.exit(main())
