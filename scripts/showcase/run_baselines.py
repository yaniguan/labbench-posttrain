"""Baselines on dev / test_id / test_ood with per-item JSONL outputs and a summary table.

CPU arms (always available): oracle, teacher where one exists, heuristics, and
for skill 3 GP-EI / naive grid / repeat incumbent. Optional LLM arms via
HuggingFace transformers (``--model``) use the same prompt, schema, and per-skill
token budget, ``ceil(1.3 * p99)`` of the train_sft reference completion lengths
counted with the model tokenizer. LLM arms run greedy and, with ``--k``, ``k``
samples at ``--temperature``.

Outputs:
- results/showcase/baselines/<skill>/<split>/<arm>.jsonl (one record per item/sample)
- results/showcase/baselines_summary.json (merged across invocations)
- results/showcase/token_budgets.json

    PYTHONPATH=.:src python scripts/showcase/run_baselines.py --splits dev test_id test_ood
    PYTHONPATH=.:src python scripts/showcase/run_baselines.py --model Qwen/Qwen3-1.7B --few-shot 3 --k 4 --n 200
    PYTHONPATH=.:src python scripts/showcase/run_baselines.py --model PATH --latency --n 16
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
from labpt.showcase.datasets import EVAL_SPLITS, SKILLS, load_split
from labpt.showcase.evaluation import HFGenerator, load_model, summarize_with_subsets
from labpt.showcase.gen_engine import CLI_ENGINES, FastGenerator, close_engines, engine_report, engine_status, load_for_engine

RESULTS = Path("results/showcase")


def merge_summary(path: Path, skill: str, split: str, arm: str, entry: dict[str, Any]) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data.setdefault(skill, {}).setdefault(split, {})[arm] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))


def _fmt(s: dict[str, Any]) -> str:
    lo, hi = s["mean_reward_ci95"]
    return (
        f"mean={s['mean_reward']:.3f} [{lo:.3f},{hi:.3f}] strict={s['strict']:.3f} parse={s['parse_rate']:.3f} "
        f"trunc={s['truncation_rate']:.3f} lat={s['latency_s_mean'] or 0:.3f}s"
    )


def run_cpu(args: argparse.Namespace) -> None:
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for skill in args.skills:
            arms = cpu_arms(skill)
            selected = [a for a in arms if not args.arms or a in args.arms]
            for split in args.splits:
                rows = load_split(args.data, skill, split, args.n)
                for arm in selected:
                    t0 = time.time()
                    recs = pool.map(run_cpu_arm_item, [(skill, arm, r) for r in rows], chunksize=2)
                    write_records(args.out / "baselines" / skill / split / f"{arm}.jsonl", recs)
                    s = summarize_with_subsets(recs, skill, split, args.data)
                    s.update({"kind": arms[arm][0], "arm_type": "cpu", "wall_s": round(time.time() - t0, 1)})
                    merge_summary(args.out / "baselines_summary.json", skill, split, arm, s)
                    print(f"{skill}/{split}/{arm} ({arms[arm][0]}): {_fmt(s)} ({s['wall_s']}s)", flush=True)


def _budgets(args: argparse.Namespace, tokenizer: Any) -> dict[str, dict[str, Any]]:
    budgets = {}
    path = args.out / "token_budgets.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    for skill in args.skills:
        train = load_split(args.data, skill, "train_sft", args.budget_rows)
        b = skill_token_budget(train, tokenizer, max_tokens=args.max_new_tokens_cap)
        b["model"] = args.model
        budgets[skill] = b
        saved.setdefault(skill, {})[args.model or "approx"] = b
        print(f"token budget {skill}: {b}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1))
    return budgets


def run_llm(args: argparse.Namespace) -> None:
    model, tok = load_for_engine(args.model, args.engine, device=args.device, dtype=args.dtype)
    budgets = _budgets(args, tok)
    tag = args.tag or Path(args.model.rstrip("/")).name
    for skill in args.skills:
        pool = load_split(args.data, skill, "train_sft", args.pool_rows) if args.few_shot else []
        max_new = int(budgets[skill]["budget"])
        for split in args.splits:
            rows = load_split(args.data, skill, split, args.n)
            modes = [("greedy", 0.0, 1)] + ([(f"t{args.temperature}_k{args.k}", args.temperature, args.k)] if args.k > 0 else [])
            for mode_name, temp, k in modes:
                arm = f"{tag}_fs{args.few_shot}{'_' + args.few_shot_mode if args.few_shot else ''}_{mode_name}"
                t0 = time.time()
                recs = run_llm_arm(
                    model, tok, rows, arm, max_new,
                    few_shot=args.few_shot, few_shot_mode=args.few_shot_mode, train_pool=pool,
                    temperature=temp, num_samples=k, seed=args.seed, batch_size=args.batch_size,
                    engine=args.engine, model_path=args.model, max_context=args.max_context,
                )
                write_records(args.out / "baselines" / skill / split / f"{arm}.jsonl", recs)
                s = summarize_with_subsets(recs, skill, split, args.data)
                s.update({"kind": "base_llm", "arm_type": "llm", "model": args.model, "few_shot": args.few_shot,
                          "temperature": temp, "k": k, "max_new_tokens": max_new, "wall_s": round(time.time() - t0, 1),
                          "engine": engine_report(), "engine_used": engine_status["used"]})
                merge_summary(args.out / "baselines_summary.json", skill, split, arm, s)
                print(f"{skill}/{split}/{arm}: {_fmt(s)} ({s['wall_s']}s, engine {engine_status['used']})", flush=True)


def run_latency(args: argparse.Namespace) -> None:
    """Tokens/s and seconds per item for greedy decoding at the skill token budget."""
    import torch

    from labpt.showcase.arms import build_prompts

    if args.engine == "legacy":
        model, tok = load_model(args.model, device=args.device, dtype=args.dtype)
        gen: Any = HFGenerator(model, tok)
    else:
        model, tok = load_for_engine(args.model, args.engine, device=args.device, dtype=args.dtype)
        gen = FastGenerator(model, tok, engine=args.engine, model_path=args.model, max_context=args.max_context)
    budgets = _budgets(args, tok)
    device = str(next(model.parameters()).device) if model is not None else "cuda (vllm)"
    report: dict[str, Any] = {"model": args.model, "device": device, "torch": torch.__version__, "engine": args.engine, "skills": {}}
    for skill in args.skills:
        rows = load_split(args.data, skill, args.splits[0], args.n)
        prompts = build_prompts(tok, rows)
        max_new = int(budgets[skill]["budget"])
        t0 = time.perf_counter()
        outs = gen.generate(prompts, max_new, batch_size=args.batch_size)
        dt = time.perf_counter() - t0
        n_tok = sum(o[0]["n_tokens"] for o in outs)
        prompt_tok = sum(len(tok.encode(p, add_special_tokens=False)) for p in prompts)
        report["skills"][skill] = {
            "n_items": len(rows), "batch_size": args.batch_size, "max_new_tokens": max_new, "engine": engine_report(), "engine_used": engine_status["used"],
            "wall_s": round(dt, 3), "s_per_item": round(dt / max(1, len(rows)), 4),
            "generated_tokens": n_tok, "decode_tokens_per_s": round(n_tok / dt, 2) if dt > 0 else None,
            "prompt_tokens_mean": round(prompt_tok / max(1, len(rows)), 1),
        }
        print(f"latency {skill}: {report['skills'][skill]}", flush=True)
    path = args.out / f"latency_{args.tag or Path(args.model.rstrip('/')).name}.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"-> {path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS), choices=EVAL_SPLITS)
    ap.add_argument("--n", type=int, default=None, help="items per split (default: all)")
    ap.add_argument("--arms", nargs="*", help="restrict CPU arms by name")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", help="HF model id or path for an LLM arm")
    ap.add_argument("--tag", help="arm name prefix for the LLM (default: model basename)")
    ap.add_argument("--few-shot", type=int, default=0, choices=(0, 3))
    ap.add_argument("--few-shot-mode", default="fixed", choices=("fixed", "retrieval"))
    ap.add_argument("--k", type=int, default=0, help="sampled completions per item in addition to greedy")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--engine", default="auto", choices=CLI_ENGINES,
                    help="generation engine: auto (vllm if importable with CUDA, else batched HF), vllm, hf, legacy (previous HFGenerator)")
    ap.add_argument("--max-context", type=int, default=None, help="prompt + completion token cap (default: model limit)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--budget-rows", type=int, default=2000, help="train_sft rows used to compute the token budget")
    ap.add_argument("--pool-rows", type=int, default=2000, help="train_sft rows in the few-shot pool")
    ap.add_argument("--max-new-tokens-cap", type=int, default=4096)
    ap.add_argument("--latency", action="store_true", help="measure tokens/s and seconds per item for --model")
    args = ap.parse_args(argv)
    try:
        if args.latency:
            if not args.model:
                ap.error("--latency needs --model")
            run_latency(args)
        elif args.model:
            run_llm(args)
        else:
            run_cpu(args)
    finally:
        close_engines()
    return 0


if __name__ == "__main__":
    sys.exit(main())
