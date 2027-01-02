"""LabDojo SFT then multi-turn GRPO on a Hugging Face chat model (GPU), or the tiny model (CPU smoke).

GPU (LabDojo located by LABDOJO_ROOT or the pinned install):
    LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py \
        --model Qwen/Qwen3-1.7B --lora --seeds 0 1 2 \
        --demo-seeds 0 1 2 3 4 5 6 7 \
        --task-demo-seeds colorimeter=0:16 queue=0:16 \
        --train-episode-seeds 100 101 102 103 104 105 106 107 108 109 110 111 \
        --reward-mode graded --dynamic-sampling-max-rounds 2 --skip-zero-variance-steps \
        --eval-train-seeds --out outputs/labdojo/qwen3_1.7b_v2

CPU smoke of the same entry point:
    LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py --tiny --device cpu \
        --seeds 0 --tasks balance dispatch --sft-steps 20 --grpo-steps 2 --group-size 2 \
        --max-new-tokens 32 --out outputs/labdojo/train_smoke

SFT demonstrations and GRPO training episodes both use LabDojo dev-split seeds but are
kept strictly disjoint by default (#104); held-out evaluation uses public-split seeds.
Rewards come only from LabDojo replay verification. Each seed writes summary.json,
per-stage evaluation transcripts & sealed records under eval/<stage>/, and profile/
under --out/seed<seed>.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from posttrain import labdojo_bridge as lb  # noqa: E402
from posttrain import labdojo_train as lt  # noqa: E402

DEFAULT_DEMO_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
DEFAULT_GRPO_SEEDS = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3-1.7B", help="Hugging Face chat model id or local path")
    p.add_argument("--tiny", action="store_true", help="use the random tiny GPT-2 instead of --model (CPU smoke)")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16", "float16"))
    p.add_argument("--lora", action="store_true", help="train LoRA adapters (recommended on GPU)")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--grpo-trace-tokens", type=int, default=8,
                   help="generated tokens traced from the first GRPO step of the first seed (0 traces the full step)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds (model init, data order, sampling)")
    p.add_argument("--tasks", nargs="+", default=None, help="LabDojo tasks (default: all shipped tasks)")
    p.add_argument("--train-episode-seeds", type=int, nargs="+", default=None,
                   help="dev-split seeds for GRPO rollouts (default: 100..111, disjoint from --demo-seeds)")
    p.add_argument("--eval-episode-seeds", type=int, nargs="+", default=[2000, 2001], help="public-split seeds")
    p.add_argument("--demo-seeds", type=int, nargs="+", default=None,
                   help="dev-split seeds for SFT demonstrations (default: 0..7, disjoint from --train-episode-seeds)")
    p.add_argument("--task-demo-seeds", nargs="+", default=None,
                   help="per-task SFT demo seed overrides, e.g. colorimeter=0:16 queue=0:16 (#105)")
    p.add_argument("--allow-demo-grpo-overlap", action="store_true",
                   help="allow GRPO training seeds to overlap SFT demonstration seeds (not recommended, #104)")
    p.add_argument("--dispatch-teacher-scenarios", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=lb.DEFAULT_MAX_TURNS)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--enable-thinking", action="store_true",
                   help="enable chat-template thinking scratchpad before JSON decision (stripped before parsing, #105)")
    p.add_argument("--sft-steps", type=int, default=200)
    p.add_argument("--sft-batch-size", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    p.add_argument("--grpo-steps", type=int, default=50)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--prompts-per-step", type=int, default=2)
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--kl-beta", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--reward-mode", default="graded", choices=lt.VALID_REWARD_MODES,
                   help="replay-verified GRPO reward: graded (LabDojo score in [0,1]) or strict (binary 0/1) (#104)")
    p.add_argument("--dynamic-sampling-max-rounds", type=int, default=2,
                   help="extra resampling rounds to replace zero-variance GRPO groups (0 disables, #104)")
    p.add_argument("--skip-zero-variance-steps", action="store_true",
                   help="skip optimizer updates on steps where every group has zero reward variance (#104)")
    p.add_argument("--eval-train-seeds", action="store_true",
                   help="also evaluate on SFT demo seeds after SFT and GRPO to separate memorization from difficulty (#105)")
    p.add_argument("--skip-base-eval", action="store_true", help="skip held-out eval before SFT")
    p.add_argument("--smi-interval", type=float, default=1.0)
    p.add_argument("--out", default="outputs/labdojo/train")
    p.add_argument("--summary", default=None, help="also write the combined summary JSON here")
    return p.parse_args(argv)


def _resolve_seeds(args) -> tuple[list[int], list[int], dict[str, list[int]]]:
    task_demo_seeds = lt.parse_task_demo_seeds(args.task_demo_seeds)
    if args.train_episode_seeds is None and args.demo_seeds is None:
        demo_seeds = list(DEFAULT_DEMO_SEEDS)
        grpo_seeds = list(DEFAULT_GRPO_SEEDS)
    elif args.train_episode_seeds is not None and args.demo_seeds is None:
        grpo_seeds = list(args.train_episode_seeds)
        # Pick disjoint dev seeds automatically when --demo-seeds is omitted (#104).
        demo_seeds = lt.pick_disjoint_dev_seeds(set(grpo_seeds), len(grpo_seeds))
    elif args.train_episode_seeds is None and args.demo_seeds is not None:
        demo_seeds = list(args.demo_seeds)
        used = set(demo_seeds) | {s for vs in task_demo_seeds.values() for s in vs}
        grpo_seeds = lt.pick_disjoint_dev_seeds(used, len(DEFAULT_GRPO_SEEDS), start=100)
    else:
        demo_seeds = list(args.demo_seeds)
        grpo_seeds = list(args.train_episode_seeds)
    return demo_seeds, grpo_seeds, task_demo_seeds


def run_seed(
    args,
    seed: int,
    tasks: list[str],
    demo_seeds: list[int],
    grpo_seeds: list[int],
    task_demo_seeds: dict[str, list[int]],
    splits: dict,
    device: str,
    dtype: str,
    out_root: Path,
) -> dict:
    out = out_root / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    sampler = lt.NvidiaSmiSampler(args.smi_interval).start()
    t_all = time.perf_counter()

    demo_dir = out / "demos"
    manifest = lb.generate_demonstrations(
        demo_dir,
        tasks=tasks,
        seeds=demo_seeds,
        task_seeds=task_demo_seeds or None,
        max_turns=args.max_turns,
        dispatch_teacher_scenarios=args.dispatch_teacher_scenarios,
    )
    reverified = lb.verify_demonstrations(demo_dir)
    rows = lb.load_sft_rows(demo_dir / "sft.jsonl")
    demo_coverage = lt.inspect_task_seed_coverage(manifest["task_seeds"])

    model, tokenizer, model_name = lt.load_policy(args.model, tiny=args.tiny, lora=args.lora, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, device=device, dtype=dtype, seed=seed,
                                                  tiny_positions=max(args.max_context, 1024))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_pairs = [(t, s) for t in tasks for s in grpo_seeds]
    eval_pairs = [(t, s) for t in tasks for s in args.eval_episode_seeds]
    eval_kw = dict(
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        max_context=args.max_context,
        reward_mode=args.reward_mode,
        enable_thinking=args.enable_thinking,
    )

    evals: dict[str, dict] = {}
    if not args.skip_base_eval:
        ev_base, ro_base = lt.evaluate(model, tokenizer, eval_pairs, **eval_kw)
        ev_base["artifacts"] = lt.save_eval_artifacts(out, "heldout_before_sft", ro_base)
        evals["heldout_before_sft"] = ev_base

    sft_prof = lt.PhaseProfiler(out, "sft")
    sft = lt.train_sft_stage(model, tokenizer, rows, steps=args.sft_steps, batch_size=args.sft_batch_size,
                             lr=args.sft_lr, max_context=args.max_context, seed=seed, prof=sft_prof,
                             enable_thinking=args.enable_thinking)
    sft["profile"] = sft_prof.close()
    ev_sft, ro_sft = lt.evaluate(model, tokenizer, eval_pairs, **eval_kw)
    ev_sft["artifacts"] = lt.save_eval_artifacts(out, "heldout_after_sft", ro_sft)
    evals["heldout_after_sft"] = ev_sft

    train_seed_evals: dict[str, dict] = {}
    if args.eval_train_seeds:
        demo_eval_pairs = [(t, s) for t in tasks for s in manifest["task_seeds"][t][:4]]
        ev_tr_sft, ro_tr_sft = lt.evaluate(model, tokenizer, demo_eval_pairs, **eval_kw)
        ev_tr_sft["artifacts"] = lt.save_eval_artifacts(out, "train_after_sft", ro_tr_sft)
        train_seed_evals["train_after_sft"] = ev_tr_sft

    # Trace a short slice of the first GRPO step of the first seed only.
    first_seed = seed == args.seeds[0]
    grpo_prof = lt.PhaseProfiler(out, "grpo", trace_steps=(0, 0), trace=first_seed,
                                 slice_tokens=args.grpo_trace_tokens or None)
    dyn_rounds = 0 if args.tiny and args.dynamic_sampling_max_rounds == 2 and len(grpo_seeds) == 1 else args.dynamic_sampling_max_rounds
    grpo = lt.train_grpo_stage(
        model,
        tokenizer,
        train_pairs,
        steps=args.grpo_steps,
        group_size=args.group_size,
        prompts_per_step=args.prompts_per_step,
        lr=args.grpo_lr,
        kl_beta=args.kl_beta,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=seed,
        prof=grpo_prof,
        dynamic_sampling_max_rounds=dyn_rounds,
        skip_zero_variance_steps=args.skip_zero_variance_steps,
        **eval_kw,
    )
    grpo["profile"] = grpo_prof.close()
    ev_grpo, ro_grpo = lt.evaluate(model, tokenizer, eval_pairs, **eval_kw)
    ev_grpo["artifacts"] = lt.save_eval_artifacts(out, "heldout_after_grpo", ro_grpo)
    evals["heldout_after_grpo"] = ev_grpo

    if args.eval_train_seeds:
        demo_eval_pairs = [(t, s) for t in tasks for s in manifest["task_seeds"][t][:4]]
        ev_tr_grpo, ro_tr_grpo = lt.evaluate(model, tokenizer, demo_eval_pairs, **eval_kw)
        ev_tr_grpo["artifacts"] = lt.save_eval_artifacts(out, "train_after_grpo", ro_tr_grpo)
        train_seed_evals["train_after_grpo"] = ev_tr_grpo

    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    smi = sampler.stop(out / "profile" / "nvidia_smi.jsonl")
    summary = {
        "seed": seed,
        "model": model_name,
        "lora": {"enabled": args.lora, "r": args.lora_r, "alpha": args.lora_alpha} if args.lora else {"enabled": False},
        "trainable_parameters": trainable,
        "total_parameters": total,
        "device": device,
        "dtype": dtype,
        "tasks": tasks,
        "splits": splits,
        "demonstrations": {
            "totals": manifest["totals"],
            "task_seeds": manifest["task_seeds"],
            "coverage": demo_coverage,
            "reverified": reverified,
            "sft_rows": len(rows),
        },
        "sft": sft,
        "grpo": grpo,
        "evaluation": evals,
        "profiling": {"nvidia_smi": smi,
                      "gpu_mem_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
                      if torch.cuda.is_available() else None},
        "wall_s": round(time.perf_counter() - t_all, 3),
    }
    if train_seed_evals:
        summary["train_seed_evaluation"] = train_seed_evals
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    status = lb.labdojo_status()
    if not status["available"]:
        print(f"LabDojo unavailable: {status['reason']}", flush=True)
        return 2
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    out_root = Path(args.out)
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f"{out_root} is not empty; pass a new --out")
    out_root.mkdir(parents=True, exist_ok=True)

    tasks = list(args.tasks) if args.tasks else list(lb.shipped_tasks())
    unknown = [t for t in tasks if t not in lb.shipped_tasks()]
    if unknown:
        raise SystemExit(f"unknown LabDojo tasks {unknown}; shipped: {list(lb.shipped_tasks())}")

    demo_seeds, grpo_seeds, task_demo_seeds = _resolve_seeds(args)
    splits = lt.split_seeds(
        grpo_seeds,
        list(args.eval_episode_seeds),
        demo_seeds=demo_seeds,
        task_demo_seeds=task_demo_seeds,
        tasks=tasks,
        allow_demo_grpo_overlap=args.allow_demo_grpo_overlap,
    )

    per_seed = [
        run_seed(args, seed, tasks, demo_seeds, grpo_seeds, task_demo_seeds, splits, device, dtype, out_root)
        for seed in args.seeds
    ]
    combined = {
        "what": "LabDojo SFT then multi-turn GRPO with replay-verified rewards"
                + (" on the tiny random GPT-2 (CPU smoke, not a model result)." if args.tiny else "."),
        "labdojo": {k: status[k] for k in ("version", "commit", "commit_matches_pin", "via", "license")},
        "host": lt.host_info(),
        "args": {k: v for k, v in vars(args).items()},
        "seeds": args.seeds,
        "per_seed": per_seed,
    }
    text = json.dumps(combined, indent=1, sort_keys=True) + "\n"
    (out_root / "summary.json").write_text(text, encoding="utf-8")
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text, encoding="utf-8")
    for s in per_seed:
        ev = s["evaluation"]
        line = {k: {kk: v[kk] for kk in ("strict_pass", "episodes", "mean_score", "parse_failures", "rejected", "tamper_check")}
                for k, v in ev.items()}
        print(json.dumps({"seed": s["seed"], "eval": line, "grpo_totals": s["grpo"]["totals"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
