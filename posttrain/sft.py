"""SFT: masked cross-entropy on the completion. Optional LoRA.

Why the prompt is masked, and token-level vs sequence-level loss, are in
the docstring of posttrain.losses.sft_nll and in
docs/posttrain/losses_and_gradients.md.
"""
from __future__ import annotations

import argparse
import math
import random

import torch

from posttrain.batching import collate, encode_example, maybe_lora, model_device, trainable_count
from posttrain.checkpoint import save_checkpoint
from posttrain.losses import sft_nll
from posttrain.metrics import StepLogger, StepRecord, grad_norm, grad_norms_by_group

TOY_SFT = [
    {"prompt": "Heat the sample to", "completion": " 37 C for 10 min."},
    {"prompt": "Spin the tube at", "completion": " 3000 rpm for 5 min."},
    {"prompt": "Wash the cells with", "completion": " PBS twice."},
    {"prompt": "Incubate the plate at", "completion": " 37 C overnight."},
]


def _scheduled_lr(step: int, steps: int, lr: float, schedule: str, warmup_ratio: float, min_lr_ratio: float) -> float:
    if schedule == "constant" and warmup_ratio <= 0.0:
        return lr
    warmup_steps = max(0, int(round(steps * warmup_ratio)))
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (0.1 + 0.9 * (step + 1) / warmup_steps)
    if schedule != "cosine":
        return lr
    denom = max(1, steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_sft(
    examples: list[dict],
    *,
    steps: int = 20,
    batch_size: int = 2,
    micro_batch_size: int | None = None,
    lr: float = 1e-3,
    warmup_ratio: float = 0.0,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.1,
    max_grad_norm: float | None = None,
    sort_batch_by_length: bool = False,
    token_level: bool = True,
    use_lora: bool = False,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    seed: int = 0,
    max_length: int = 48,
    model=None,
    tokenizer=None,
    checkpoint_path: str | None = None,
    logger: StepLogger | None = None,
) -> dict:
    if not examples:
        raise ValueError("train_sft requires at least one example")
    if model is None or tokenizer is None:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(seed=seed)
    model = maybe_lora(model, use_lora, r=lora_r, lora_alpha=lora_alpha)
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr)
    logger = logger or StepLogger()
    losses = []
    bs = max(1, min(int(batch_size), len(examples)))
    mbs = bs if micro_batch_size is None else max(1, min(int(micro_batch_size), bs))
    n_ex = len(examples)
    epoch_orders: dict[int, list[int]] = {}

    def _idx_at(pos: int) -> int:
        epoch, rem = divmod(pos, n_ex)
        if epoch not in epoch_orders:
            order = list(range(n_ex))
            random.Random(f"sft:{seed}:{epoch}").shuffle(order)
            epoch_orders[epoch] = order
        return epoch_orders[epoch][rem]

    for step in range(steps):
        step_lr = _scheduled_lr(step, steps, lr, lr_schedule, warmup_ratio, min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = step_lr
        batch_rows = [examples[_idx_at(step * bs + i)] for i in range(bs)]
        pairs = [encode_example(tokenizer, r["prompt"], r["completion"], max_length) for r in batch_rows]
        if sort_batch_by_length and mbs < bs:
            pairs.sort(key=lambda p: len(p[0]), reverse=True)
        opt.zero_grad(set_to_none=True)
        if mbs >= bs:
            batch = collate(tokenizer, pairs, device=model_device(model))
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            loss = sft_nll(out.logits, batch["input_ids"], batch["completion_mask"], token_level=token_level)
            if not torch.isfinite(loss):
                raise RuntimeError(f"SFT loss is not finite at step {step}: {loss}")
            loss.backward()
            step_loss = float(loss.detach())
        else:
            if token_level:
                weights = [sum(cm[1:]) for _, cm in pairs]
            else:
                weights = [1 if sum(cm[1:]) > 0 else 0 for _, cm in pairs]
            total_w = float(sum(weights)) or 1.0
            step_loss = 0.0
            for m0 in range(0, bs, mbs):
                mb_pairs = pairs[m0:m0 + mbs]
                mb_w = float(sum(weights[m0:m0 + mbs]))
                if mb_w <= 0.0:
                    continue
                batch = collate(tokenizer, mb_pairs, device=model_device(model))
                out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                mb_loss = sft_nll(out.logits, batch["input_ids"], batch["completion_mask"], token_level=token_level)
                if not torch.isfinite(mb_loss):
                    raise RuntimeError(f"SFT loss is not finite at step {step}: {mb_loss}")
                scale = mb_w / total_w
                (mb_loss * scale).backward()
                step_loss += float(mb_loss.detach()) * scale
        g = grad_norm(model.parameters())
        groups = grad_norms_by_group(model)
        if max_grad_norm is not None and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        opt.step()
        losses.append(step_loss)
        logger.add(StepRecord(
            step=step, method="sft", loss=losses[-1],
            loss_parts={"nll": losses[-1]},
            grad_norm=g, grad_norm_by_group=groups,
            kl_coef=None, status="ran",
        ))
        print(f"sft step {step} loss {losses[-1]:.4f} grad_norm {g:.4f} finite True", flush=True)
    if checkpoint_path:
        save_checkpoint(checkpoint_path, model, opt, steps, extra={"method": "sft", "token_level": token_level})
    n_train, n_all = trainable_count(model)
    return {
        "losses": losses,
        "final_loss": losses[-1],
        "model": model,
        "tokenizer": tokenizer,
        "optimizer": opt,
        "logger": logger,
        "trainable": n_train,
        "n_parameters": n_all,
        "status": "ran",
    }


def smoke() -> dict:
    """A few Adam steps on the tiny model. This is a code check, not a result."""
    out = train_sft(TOY_SFT, steps=2, lr=1e-3, seed=0, checkpoint_path=None)
    print(f"sft smoke done steps 2 final_loss {out['final_loss']:.4f}", flush=True)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="SFT on completion tokens only.")
    p.add_argument("--smoke", action="store_true", help="CPU tiny model, toy data, 2 steps.")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args(argv)
    # This entry point only runs the tiny CPU model. A real SFT job is the Colab script.
    out = train_sft(TOY_SFT, steps=args.steps, use_lora=args.lora, seed=0)
    print(
        f"sft smoke done steps {args.steps} final_loss {out['final_loss']:.4f} "
        "(tiny CPU model, not a lab result)",
        flush=True,
    )


if __name__ == "__main__":
    main()
