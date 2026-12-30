"""Evaluate a checkpoint or a CPU baseline on a split, or compare two per-item result files.

Metrics match run_baselines.py (mean reward, strict pass, parse rate, strict given
parse, truncation rate, latency, bootstrap 95% CI). ``--compare A B`` runs a paired
bootstrap of mean reward and strict pass over shared items plus an exact McNemar
test on strict pass.

    PYTHONPATH=.:src python scripts/showcase/eval.py --model runs/showcase/grpo_s0/hf --tag grpo_s0 --split test_id
    PYTHONPATH=.:src python scripts/showcase/eval.py --baseline heuristic_regex --skills protocol --split dev
    PYTHONPATH=.:src python scripts/showcase/eval.py --compare results/showcase/eval/grpo_s0/protocol/test_id.jsonl \\
        results/showcase/eval/sft/protocol/test_id.jsonl
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

from labpt.showcase.arms import cpu_arms, run_cpu_arm_item, run_llm_arm, skill_token_budget, write_records
from labpt.showcase.datasets import EVAL_SPLITS, SKILLS, load_split, read_jsonl
from labpt.showcase.evaluation import load_model, mcnemar, paired_bootstrap, summarize


def compare(a_path: str, b_path: str) -> dict[str, Any]:
    a, b = read_jsonl(a_path), read_jsonl(b_path)
    return {
        "a": a_path, "b": b_path,
        "a_summary": summarize(a), "b_summary": summarize(b),
        "mean_reward_diff": paired_bootstrap(a, b, "total"),
        "strict_diff": paired_bootstrap(a, b, "strict_pass"),
        "strict_mcnemar": mcnemar(a, b),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="checkpoint (HF format) or model id")
    ap.add_argument("--baseline", help="CPU arm name (see labpt.showcase.arms.cpu_arms)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two per-item JSONL files")
    ap.add_argument("--tag", help="name for the evaluated arm (default: checkpoint basename or baseline)")
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--split", default="dev", choices=EVAL_SPLITS)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--few-shot", type=int, default=0, choices=(0, 3))
    ap.add_argument("--few-shot-mode", default="fixed", choices=("fixed", "retrieval"))
    ap.add_argument("--k", type=int, default=1, help="samples per item (k > 1 samples at --temperature)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/showcase/eval")
    args = ap.parse_args(argv)

    if args.compare:
        res = compare(*args.compare)
        out = Path(args.out) / "compare" / f"{Path(args.compare[0]).parent.parent.name}_vs_{Path(args.compare[1]).parent.parent.name}_{Path(args.compare[0]).stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=str))
        d, s, m = res["mean_reward_diff"], res["strict_diff"], res["strict_mcnemar"]
        print(f"mean reward diff {d['diff']:+.4f} CI {d['ci95']} p={d['p_two_sided']:.4g} (n={d['n_items']})")
        print(f"strict diff {s['diff']:+.4f} CI {s['ci95']} p={s['p_two_sided']:.4g}; McNemar p={m['p_exact']:.4g}")
        print(f"-> {out}")
        return 0
    if bool(args.model) == bool(args.baseline):
        ap.error("give exactly one of --model, --baseline, --compare")

    tag = args.tag or (args.baseline if args.baseline else Path(args.model.rstrip("/")).name)
    summaries: dict[str, Any] = {}
    model = tok = None
    if args.model:
        model, tok = load_model(args.model, device=args.device)
    for skill in args.skills:
        rows = load_split(args.data, skill, args.split, args.n)
        t0 = time.time()
        if args.baseline:
            if args.baseline not in cpu_arms(skill):
                print(f"{skill}: no arm {args.baseline!r}; skipped", flush=True)
                continue
            with mp.get_context("fork").Pool(args.workers) as pool:
                recs = pool.map(run_cpu_arm_item, [(skill, args.baseline, r) for r in rows], chunksize=2)
        else:
            max_new = int(skill_token_budget(load_split(args.data, skill, "train_sft", 2000), tok)["budget"])
            pool_rows = load_split(args.data, skill, "train_sft", 2000) if args.few_shot else []
            recs = run_llm_arm(model, tok, rows, tag, max_new, few_shot=args.few_shot, few_shot_mode=args.few_shot_mode,
                               train_pool=pool_rows, temperature=args.temperature if args.k > 1 or args.temperature > 0 else 0.0,
                               num_samples=args.k, seed=args.seed, batch_size=args.batch_size)
        path = Path(args.out) / tag / skill / f"{args.split}.jsonl"
        write_records(path, recs)
        s = summarize(recs)
        s["wall_s"] = round(time.time() - t0, 1)
        summaries[skill] = s
        lo, hi = s["mean_reward_ci95"]
        print(f"{tag} {skill}/{args.split}: mean={s['mean_reward']:.3f} [{lo:.3f},{hi:.3f}] strict={s['strict']:.3f} "
              f"parse={s['parse_rate']:.3f} trunc={s['truncation_rate']:.3f} -> {path}", flush=True)
    spath = Path(args.out) / tag / f"summary_{args.split}.json"
    spath.parent.mkdir(parents=True, exist_ok=True)
    spath.write_text(json.dumps(summaries, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
