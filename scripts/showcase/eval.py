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
from labpt.showcase.datasets import EVAL_SPLITS, SKILLS, latent_novel_ids, load_split, read_jsonl
from labpt.showcase.evaluation import LATENT_SUBSET_SKILLS, mcnemar, paired_bootstrap, summarize, summarize_with_subsets
from labpt.showcase.gen_engine import CLI_ENGINES, close_engines, engine_report, engine_status, load_for_engine


def compare(a_path: str, b_path: str, data_dir: str = "data/showcase") -> dict[str, Any]:
    a, b = read_jsonl(a_path), read_jsonl(b_path)
    res: dict[str, Any] = {
        "a": a_path, "b": b_path,
        "a_summary": summarize(a), "b_summary": summarize(b),
        "mean_reward_diff": paired_bootstrap(a, b, "total"),
        "strict_diff": paired_bootstrap(a, b, "strict_pass"),
        "strict_mcnemar": mcnemar(a, b),
    }
    skill, split = (a[0].get("skill"), a[0].get("split")) if a else (None, None)
    if skill in LATENT_SUBSET_SKILLS and split:
        novel = latent_novel_ids(data_dir, skill, split)
        an, bn = ([r for r in a if r["id"] in novel], [r for r in b if r["id"] in novel]) if novel else ([], [])
        if {r["id"] for r in an} & {r["id"] for r in bn}:
            res["latent_novel"] = {
                "a_summary": summarize(an), "b_summary": summarize(bn),
                "mean_reward_diff": paired_bootstrap(an, bn, "total"),
                "strict_diff": paired_bootstrap(an, bn, "strict_pass"),
                "strict_mcnemar": mcnemar(an, bn),
            }
    return res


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
    ap.add_argument("--engine", default="auto", choices=CLI_ENGINES, help="generation engine (labpt.showcase.gen_engine)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/showcase/eval")
    args = ap.parse_args(argv)

    if args.compare:
        res = compare(*args.compare, data_dir=args.data)
        out = Path(args.out) / "compare" / f"{Path(args.compare[0]).parent.parent.name}_vs_{Path(args.compare[1]).parent.parent.name}_{Path(args.compare[0]).stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=str))
        d, s, m = res["mean_reward_diff"], res["strict_diff"], res["strict_mcnemar"]
        print(f"mean reward diff {d['diff']:+.4f} CI {d['ci95']} p={d['p_two_sided']:.4g} (n={d['n_items']})")
        print(f"strict diff {s['diff']:+.4f} CI {s['ci95']} p={s['p_two_sided']:.4g}; McNemar p={m['p_exact']:.4g}")
        if "latent_novel" in res:
            ln = res["latent_novel"]
            print(f"novel-latent subset: mean diff {ln['mean_reward_diff']['diff']:+.4f} strict diff {ln['strict_diff']['diff']:+.4f} "
                  f"(n={ln['mean_reward_diff']['n_items']})")
        print(f"-> {out}")
        return 0
    if bool(args.model) == bool(args.baseline):
        ap.error("give exactly one of --model, --baseline, --compare")

    tag = args.tag or (args.baseline if args.baseline else Path(args.model.rstrip("/")).name)
    summaries: dict[str, Any] = {}
    model = tok = None
    if args.model:
        model, tok = load_for_engine(args.model, args.engine, device=args.device)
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
                               num_samples=args.k, seed=args.seed, batch_size=args.batch_size,
                               engine=args.engine, model_path=args.model)
        path = Path(args.out) / tag / skill / f"{args.split}.jsonl"
        write_records(path, recs)
        s = summarize_with_subsets(recs, skill, args.split, args.data)
        s["wall_s"] = round(time.time() - t0, 1)
        if args.model:
            s["engine"] = engine_report()
            s["engine_used"] = engine_status["used"]
        summaries[skill] = s
        lo, hi = s["mean_reward_ci95"]
        print(f"{tag} {skill}/{args.split}: mean={s['mean_reward']:.3f} [{lo:.3f},{hi:.3f}] strict={s['strict']:.3f} "
              f"parse={s['parse_rate']:.3f} trunc={s['truncation_rate']:.3f} -> {path}", flush=True)
        if "latent_novel" in s:
            n = s["latent_novel"]
            print(f"{tag} {skill}/{args.split} novel-latent subset (n={n['n_items']}): mean={n.get('mean_reward', 0):.3f} "
                  f"strict={n.get('strict', 0):.3f}", flush=True)
    close_engines()
    spath = Path(args.out) / tag / f"summary_{args.split}.json"
    spath.parent.mkdir(parents=True, exist_ok=True)
    spath.write_text(json.dumps(summaries, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
