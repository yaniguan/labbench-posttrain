"""Multi-task SFT for the showcase skills, wrapping ``posttrain.sft.train_sft``.

Prompts are the chat template applied to each row's ``messages``; the loss is on
the completion (reference) tokens only. Full fine-tuning by default; ``--lora``
needs peft. Saves an HF-format checkpoint + tokenizer (``<out>/hf``), a resumable
trainer checkpoint (``<out>/trainer.pt``), per-step JSONL (``<out>/steps.jsonl``:
loss, lr, grad norm, tokens/s, step time, peak memory), and optionally a torch
profiler trace (``--profile``, via ``labpt.profiling``). With ``--nvtx`` on CUDA
every op is labeled for Nsight Systems (``torch.autograd.profiler.emit_nvtx``)
and each forward is wrapped in an ``fwd`` range.

    PYTHONPATH=.:src python scripts/showcase/train_sft.py --model Qwen/Qwen3-1.7B --out runs/showcase/sft \\
        --steps 1500 --batch-size 16 --micro-batch-size 2 --lr 1e-5 --max-length 4096
    PYTHONPATH=.:src python scripts/showcase/train_sft.py --tiny --steps 5 --out /tmp/sft_tiny   # CPU smoke
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from labpt.showcase.datasets import SKILLS
from labpt.showcase.training import SFTTelemetry, load_chat_examples, peft_available, save_hf


def load_policy(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch

    if args.tiny:
        from posttrain.tiny import build_tiny_lm

        return build_tiny_lm(seed=args.seed, n_layer=2, n_embd=64, n_positions=args.max_length)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (cuda and args.dtype == "auto") else (torch.float32 if args.dtype == "auto" else getattr(torch, args.dtype))
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to("cuda" if cuda else "cpu")
    return model, tok


def add_fwd_nvtx_hooks(model: Any, nvtx: Any) -> list[Any]:
    """Wrap each forward of ``model`` in an NVTX ``fwd`` range; returns the hook handles.

    The hooks must return None: ``range_push`` / ``range_pop`` return the range depth (an int), and
    torch treats a non-None pre-hook result as replacement positional args (``forward(0, input_ids=...)``,
    "got multiple values for argument 'input_ids'") and a non-None forward-hook result as the output.
    """

    def _push(*_: Any) -> None:
        nvtx.range_push("fwd")

    def _pop(*_: Any) -> None:
        nvtx.range_pop()

    return [model.register_forward_pre_hook(_push), model.register_forward_hook(_pop)]


@contextlib.contextmanager
def nvtx_context(model: Any, enabled: bool):
    import torch

    if not (enabled and torch.cuda.is_available()):
        yield
        return
    handles = add_fwd_nvtx_hooks(model, torch.cuda.nvtx)
    try:
        with torch.autograd.profiler.emit_nvtx():
            yield
    finally:
        for h in handles:
            h.remove()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="HF model id or path (omit with --tiny)")
    ap.add_argument("--tiny", action="store_true", help="repo tiny random LM (CPU smoke)")
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--split", default="train_sft")
    ap.add_argument("--n-per-skill", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--lr-schedule", default="cosine", choices=("cosine", "constant"))
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--no-sort-batch-by-length", action="store_true")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--lora", action="store_true", help="LoRA adapters (requires peft)")
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lora-alpha", type=int, default=None)
    ap.add_argument("--profile", action="store_true", help="torch profiler trace of a few steps (labpt.profiling)")
    ap.add_argument("--nvtx", action="store_true", help="NVTX labels for Nsight Systems (CUDA only)")
    args = ap.parse_args(argv)
    if not args.tiny and not args.model:
        ap.error("--model is required unless --tiny")
    if args.lora and not peft_available():
        ap.error("--lora needs peft, which is not installed; run full fine-tuning or pip install peft")

    import os

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    from posttrain.sft import train_sft

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load_policy(args)
    examples = load_chat_examples(args.data, args.skills, args.split, tok, args.n_per_skill, args.seed)
    print(f"sft examples: {len(examples)} from {args.skills}", flush=True)
    profiler = None
    if args.profile:
        from labpt.profiling import make_torch_profiler

        profiler = make_torch_profiler(out / "profile")
        profiler.__enter__()
    meta = {"stage": "sft", "model": args.model or "tiny", "skills": args.skills, "n_examples": len(examples),
            "steps": args.steps, "batch_size": args.batch_size, "micro_batch_size": args.micro_batch_size,
            "lr": args.lr, "warmup_ratio": args.warmup_ratio, "lr_schedule": args.lr_schedule,
            "max_grad_norm": args.max_grad_norm, "sort_batch_by_length": not args.no_sort_batch_by_length,
            "max_length": args.max_length, "lora": args.lora, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "seed": args.seed,
            "device": str(next(model.parameters()).device)}
    logger = SFTTelemetry(out / "steps.jsonl", examples, tok, batch_size=args.batch_size, seed=args.seed,
                          max_length=args.max_length, lr=args.lr, steps=args.steps, warmup_ratio=args.warmup_ratio,
                          lr_schedule=args.lr_schedule, profiler=profiler, run_meta=meta)
    use_nvtx = bool(args.nvtx)
    if use_nvtx and args.profile:
        print("warning: disabling --nvtx because --profile (Kineto) conflicts with emit_nvtx", file=sys.stderr, flush=True)
        use_nvtx = False
    t0 = time.time()
    try:
        with nvtx_context(model, use_nvtx):
            res = train_sft(
                examples, steps=args.steps, batch_size=args.batch_size, micro_batch_size=args.micro_batch_size,
                lr=args.lr, warmup_ratio=args.warmup_ratio, lr_schedule=args.lr_schedule,
                max_grad_norm=args.max_grad_norm, sort_batch_by_length=not args.no_sort_batch_by_length,
                use_lora=args.lora, lora_r=args.lora_r, lora_alpha=args.lora_alpha, seed=args.seed, max_length=args.max_length,
                model=model, tokenizer=tok, checkpoint_path=str(out / "trainer.pt"), logger=logger,
            )
    finally:
        if profiler is not None:
            profiler.__exit__(None, None, None)
        logger.out.close()
    hf_dir = save_hf(res["model"], tok, out / "hf", adapter_dir=out / "adapter" if args.lora else None)
    summary = {**meta, "final_loss": res["final_loss"], "first_loss": res["losses"][0], "wall_s": round(time.time() - t0, 1),
               "trainable_params": res["trainable"], "n_parameters": res["n_parameters"], "hf_dir": str(hf_dir)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"sft done: loss {summary['first_loss']:.4f} -> {summary['final_loss']:.4f} in {summary['wall_s']}s; hf -> {hf_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
