"""LabDojo SFT then multi-turn GRPO on a Hugging Face chat model (GPU), or the tiny model (CPU smoke).

GPU (LabDojo located by LABDOJO_ROOT or the pinned install):
    LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py \
        --model Qwen/Qwen3-1.7B --lora --seeds 0 1 2 --out outputs/labdojo/qwen3_1.7b

CPU smoke of the same entry point:
    LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py --tiny --device cpu \
        --seeds 0 --tasks balance dispatch --sft-steps 20 --grpo-steps 2 --group-size 2 \
        --max-new-tokens 32 --out outputs/labdojo/train_smoke

Training episodes use LabDojo dev-split seeds; held-out evaluation uses public-split seeds.
Rewards come only from LabDojo replay verification. Each seed writes summary.json and
profile/ (steps.jsonl, summary.json, trace.json, nvidia_smi.jsonl) under --out/seed<seed>.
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
    p.add_argument("--train-episode-seeds", type=int, nargs="+", default=[0, 1, 2, 3], help="dev-split seeds")
    p.add_argument("--eval-episode-seeds", type=int, nargs="+", default=[2000, 2001], help="public-split seeds")
    p.add_argument("--demo-seeds", type=int, nargs="+", default=None,
                   help="dev-split seeds for SFT demonstrations (default: --train-episode-seeds)")
    p.add_argument("--dispatch-teacher-scenarios", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=lb.DEFAULT_MAX_TURNS)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--max-context", type=int, default=8192)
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
    p.add_argument("--skip-base-eval", action="store_true", help="skip held-out eval before SFT")
    p.add_argument("--smi-interval", type=float, default=1.0)
    p.add_argument("--out", default="outputs/labdojo/train")
    p.add_argument("--summary", default=None, help="also write the combined summary JSON here")
    return p.parse_args(argv)


def run_seed(args, seed: int, tasks: list[str], splits: dict, device: str, dtype: str, out_root: Path) -> dict:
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
    manifest = lb.generate_demonstrations(demo_dir, tasks=tasks, seeds=args.demo_seeds or args.train_episode_seeds,
                                          max_turns=args.max_turns,
                                          dispatch_teacher_scenarios=args.dispatch_teacher_scenarios)
    reverified = lb.verify_demonstrations(demo_dir)
    rows = lb.load_sft_rows(demo_dir / "sft.jsonl")

    model, tokenizer, model_name = lt.load_policy(args.model, tiny=args.tiny, lora=args.lora, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, device=device, dtype=dtype, seed=seed,
                                                  tiny_positions=max(args.max_context, 1024))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_pairs = [(t, s) for t in tasks for s in args.train_episode_seeds]
    eval_pairs = [(t, s) for t in tasks for s in args.eval_episode_seeds]
    eval_kw = dict(max_turns=args.max_turns, max_new_tokens=args.max_new_tokens, max_context=args.max_context)

    evals: dict[str, dict] = {}
    if not args.skip_base_eval:
        evals["heldout_before_sft"], _ = lt.evaluate(model, tokenizer, eval_pairs, **eval_kw)

    sft_prof = lt.PhaseProfiler(out, "sft")
    sft = lt.train_sft_stage(model, tokenizer, rows, steps=args.sft_steps, batch_size=args.sft_batch_size,
                             lr=args.sft_lr, max_context=args.max_context, seed=seed, prof=sft_prof)
    sft["profile"] = sft_prof.close()
    evals["heldout_after_sft"], _ = lt.evaluate(model, tokenizer, eval_pairs, **eval_kw)

    # Trace a short slice of the first GRPO step of the first seed only. A full GRPO step holds many
    # multi-turn rollouts: its trace reached about 1.4 GB and key_averages() then ran for many minutes.
    first_seed = seed == args.seeds[0]
    grpo_prof = lt.PhaseProfiler(out, "grpo", trace_steps=(0, 0), trace=first_seed,
                                 slice_tokens=args.grpo_trace_tokens or None)
    grpo = lt.train_grpo_stage(model, tokenizer, train_pairs, steps=args.grpo_steps, group_size=args.group_size,
                               prompts_per_step=args.prompts_per_step, lr=args.grpo_lr, kl_beta=args.kl_beta,
                               temperature=args.temperature, top_p=args.top_p, seed=seed, prof=grpo_prof, **eval_kw)
    grpo["profile"] = grpo_prof.close()
    evals["heldout_after_grpo"], after = lt.evaluate(model, tokenizer, eval_pairs, **eval_kw)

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
        "demonstrations": {"totals": manifest["totals"], "reverified": reverified, "sft_rows": len(rows)},
        "sft": sft,
        "grpo": grpo,
        "evaluation": evals,
        "profiling": {"nvidia_smi": smi,
                      "gpu_mem_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
                      if torch.cuda.is_available() else None},
        "wall_s": round(time.perf_counter() - t_all, 3),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    del after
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

    splits = lt.split_seeds(list(args.train_episode_seeds), list(args.eval_episode_seeds))
    for s in args.demo_seeds or []:
        if lb._load().theta.split_of(s) != "dev":
            raise SystemExit(f"demonstration seed {s} is not in the dev split")
    tasks = list(args.tasks) if args.tasks else list(lb.shipped_tasks())
    unknown = [t for t in tasks if t not in lb.shipped_tasks()]
    if unknown:
        raise SystemExit(f"unknown LabDojo tasks {unknown}; shipped: {list(lb.shipped_tasks())}")

    per_seed = [run_seed(args, seed, tasks, splits, device, dtype, out_root) for seed in args.seeds]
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
        line = {k: {kk: v[kk] for kk in ("strict_pass", "episodes", "parse_failures", "rejected", "tamper_check")}
                for k, v in ev.items()}
        print(json.dumps({"seed": s["seed"], "eval": line, "grpo_totals": s["grpo"]["totals"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
