"""GRPO on the showcase skills, wrapping ``posttrain.grpo.train_grpo``.

The policy and the KL reference both start from the SFT checkpoint (``--sft``).
Reward is the true verifier (``--reward true``) or the format-only control arm
(``--reward format``). Defaults: group size 8, graded rewards, dynamic sampling
that replaces zero-variance groups (up to ``--resample-rounds``), KL to the SFT
reference (k3, coefficient ``--kl-coef``).

Per-step JSONL (``<out>/steps.jsonl``): loss, reward mean/std, reward components,
strict rate, KL to SFT, grad norm, zero-variance fraction, response length,
truncation rate, rollout / score / train seconds (train split into fwd_bwd_s and
opt_s), generated tokens/s, peak memory, and the fraction of prompts cut to fit the rollout context. The run aborts when the zero-variance
fraction exceeds 0.30 for 20 consecutive steps. NVTX ranges ``rollout``,
``score``, ``fwd_bwd``, and ``opt`` label each step on CUDA.

    PYTHONPATH=.:src python scripts/showcase/train_grpo.py --sft runs/showcase/sft/hf --out runs/showcase/grpo_s0 \\
        --keep-ids results/showcase/grpo_filter/kept_ids.json --steps 300 --prompts-per-step 16
    PYTHONPATH=.:src python scripts/showcase/train_grpo.py --tiny --steps 2 --out /tmp/grpo_tiny   # CPU smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from labpt.showcase.datasets import SKILLS
from labpt.showcase.telemetry import ZeroVarianceMonitor
from labpt.showcase.training import GRPOTelemetry, RewardRecorder, ZeroVarianceAbort, load_grpo_prompts, make_reward_fn, save_hf


def load_policy(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch

    if args.tiny:
        from posttrain.tiny import build_tiny_lm

        if args.sft:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            return AutoModelForCausalLM.from_pretrained(args.sft), AutoTokenizer.from_pretrained(args.sft)
        return build_tiny_lm(seed=args.seed, n_layer=2, n_embd=64, n_positions=args.tiny_context)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.sft)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (cuda and args.dtype == "auto") else (torch.float32 if args.dtype == "auto" else getattr(torch, args.dtype))
    model = AutoModelForCausalLM.from_pretrained(args.sft, torch_dtype=dtype)
    model.to("cuda" if cuda else "cpu")
    return model, tok


def _keep_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    ids = data["kept_ids"] if isinstance(data, dict) else data
    if isinstance(ids, dict):
        ids = [i for v in ids.values() for i in v]
    return set(ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", help="SFT checkpoint (HF format); policy init and KL reference")
    ap.add_argument("--tiny", action="store_true", help="repo tiny LM (CPU smoke); --sft optional")
    ap.add_argument("--tiny-context", type=int, default=512)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--split", default="train_grpo")
    ap.add_argument("--keep-ids", help="JSON from filter_grpo_prompts.py; restricts prompts to kept ids")
    ap.add_argument("--n-per-skill", type=int, default=None)
    ap.add_argument("--reward", default="true", choices=("true", "format"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default: per-run max of token_budgets.json, else 1024")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-coef", type=float, default=0.01)
    ap.add_argument("--no-dynamic-sampling", action="store_true")
    ap.add_argument("--resample-rounds", type=int, default=3)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--batched-group", action="store_true", help="sample a group in one generate call (GPU)")
    ap.add_argument("--rollout-max-context", type=int, default=32768,
                    help="prompt + completion token cap during rollouts (posttrain.rl_common.ROLLOUT_MAX_CONTEXT; the model limit still applies)")
    ap.add_argument("--zero-var-threshold", type=float, default=0.30)
    ap.add_argument("--zero-var-patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--profile", action="store_true", help="torch profiler trace of a few steps")
    args = ap.parse_args(argv)
    if not args.tiny and not args.sft:
        ap.error("--sft is required unless --tiny")

    import torch

    import posttrain.rl_common as rl_common
    from posttrain.grpo import train_grpo

    rl_common.ROLLOUT_MAX_CONTEXT = int(args.rollout_max_context)

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_policy(args)
    max_new = args.max_new_tokens
    if max_new is None:
        bpath = Path("results/showcase/token_budgets.json")
        budgets = json.loads(bpath.read_text()) if bpath.exists() else {}
        vals = [int(b["budget"]) for s in args.skills for b in budgets.get(s, {}).values()]
        max_new = max(vals) if vals else 1024
    prompts = load_grpo_prompts(args.data, args.skills, tok, args.split, args.n_per_skill, _keep_ids(args.keep_ids), args.seed)
    if not prompts:
        raise SystemExit("no GRPO prompts selected")
    recorder = RewardRecorder()
    reward_fn = make_reward_fn(args.reward, recorder)
    profiler = None
    if args.profile:
        from labpt.profiling import make_torch_profiler

        profiler = make_torch_profiler(out / "profile")
        profiler.__enter__()
    meta = {"stage": "grpo", "sft": args.sft or "tiny", "reward": args.reward, "skills": args.skills, "n_prompts": len(prompts),
            "steps": args.steps, "prompts_per_step": args.prompts_per_step, "group_size": args.group_size,
            "max_new_tokens": max_new, "rollout_max_context": args.rollout_max_context, "temperature": args.temperature, "lr": args.lr, "kl_coef": args.kl_coef,
            "dynamic_sampling": not args.no_dynamic_sampling, "seed": args.seed, "device": str(next(model.parameters()).device)}
    monitor = ZeroVarianceMonitor(args.zero_var_threshold, args.zero_var_patience)
    logger = GRPOTelemetry(out / "steps.jsonl", recorder, group_size=args.group_size, max_new_tokens=max_new,
                           monitor=monitor, profiler=profiler, run_meta=meta)
    print(f"grpo: {len(prompts)} prompts, max_new_tokens {max_new}, reward {args.reward}", flush=True)
    t0 = time.time()
    status, res = "completed", None
    try:
        with logger.patch_trainer():
            res = train_grpo(
                prompts, reward_fn,
                kl_coef=args.kl_coef, group_size=args.group_size, prompts_per_step=args.prompts_per_step,
                dynamic_sampling=not args.no_dynamic_sampling, dynamic_sampling_max_rounds=args.resample_rounds,
                micro_batch_size=args.micro_batch_size, batched_group=args.batched_group,
                max_new_tokens=max_new, temperature=args.temperature, steps=args.steps, lr=args.lr, seed=args.seed,
                model=model, tokenizer=tok, checkpoint_path=str(out / "trainer.pt"), logger=logger,
            )
    except ZeroVarianceAbort as exc:
        status = f"aborted: {exc}"
        print(f"grpo {status}", flush=True)
    finally:
        if profiler is not None:
            profiler.__exit__(None, None, None)
        logger.out.close()
    hf_dir = save_hf(res["model"] if res else model, tok, out / "hf")
    recs = logger.out.records
    summary = {**meta, "status": status, "steps_logged": len(recs), "wall_s": round(time.time() - t0, 1), "hf_dir": str(hf_dir),
               "reward_mean_first": recs[0]["reward_mean"] if recs else None, "reward_mean_last": recs[-1]["reward_mean"] if recs else None,
               "reference_unchanged": res.get("reference_unchanged") if res else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"grpo {status}: {len(recs)} steps in {summary['wall_s']}s; hf -> {hf_dir}", flush=True)
    return 0 if status == "completed" else 3


if __name__ == "__main__":
    sys.exit(main())
