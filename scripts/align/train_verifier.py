"""LoRA SFT of a small causal LM as a 4-way (source step, IR step) verifier.

The loss is on the single label word after the prompt. Profiling is built in
and written next to the adapter: throughput (samples/s, tokens/s), a per-step
time breakdown (data, forward, backward, optimizer), peak memory (CUDA or
process RSS), GPU utilization sampled from nvidia-smi when CUDA is present,
and a torch.profiler trace for a few steps.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import torch

from labpt.align.small_verifier import LABELS, format_prompt


def load_pairs(path: str, per_label: int, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in open(path)]
    rng = random.Random(seed)
    by = {lab: [r for r in rows if r["label"] == lab] for lab in LABELS}
    out = []
    for lab, rs in by.items():
        rng.shuffle(rs)
        out.extend(rs[:per_label] if per_label > 0 else rs)
    rng.shuffle(out)
    return out


class GpuSampler(threading.Thread):
    def __init__(self, period: float = 1.0):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop_flag = period, [], False

    def run(self) -> None:
        while not self.stop_flag:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                u, m = out.stdout.strip().splitlines()[0].split(",")
                self.samples.append((float(u), float(m)))
            except Exception:
                pass
            time.sleep(self.period)


def evaluate(model, tok, rows, label_ids, device, bs: int = 16) -> dict:
    model.eval()
    tok.padding_side = "left"
    preds = []
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(rows), bs):
            chunk = rows[k:k + bs]
            enc = tok([format_prompt(r["source"], r["ir"]) for r in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=384).to(device)
            logits = model(**enc).logits[:, -1, :]
            sub = logits[:, label_ids]
            preds.extend(LABELS[int(i)] for i in sub.argmax(-1))
    dt = time.time() - t0
    gold = [r["label"] for r in rows]
    per = {}
    for lab in LABELS:
        tp = sum(1 for g, p in zip(gold, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, preds) if g == lab and p != lab)
        per[lab] = {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
                    "n": sum(1 for g in gold if g == lab)}
    by_mut: dict = {}
    for r, p in zip(rows, preds):
        d = by_mut.setdefault(r.get("mutation", "?"), [0, 0])
        d[0] += int(p == r["label"])
        d[1] += 1
    model.train()
    return {"accuracy": sum(g == p for g, p in zip(gold, preds)) / max(1, len(gold)), "per_label": per,
            "acc_by_mutation": {k: v[0] / v[1] for k, v in by_mut.items()}, "n": len(rows),
            "ms_per_pair": 1000 * dt / max(1, len(rows)), "preds": preds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="/workspace/protocol_align/data/pairs_bio_train.jsonl")
    ap.add_argument("--val", default="/workspace/protocol_align/data/pairs_bio_test.jsonl")
    ap.add_argument("--out", default="/workspace/protocol_align/runs/verifier")
    ap.add_argument("--per-label", type=int, default=1000)
    ap.add_argument("--val-per-label", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile-steps", default="3,6")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    label_ids = [tok(" " + lab, add_special_tokens=False).input_ids[0] for lab in LABELS]
    train = load_pairs(args.train, args.per_label, args.seed)
    val = load_pairs(args.val, args.val_per_label, args.seed + 1)
    base_eval = evaluate(model, tok, val, label_ids, device) if os.environ.get("BASE_EVAL", "1") == "1" else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    gpu = GpuSampler() if device == "cuda" else None
    if gpu:
        gpu.start()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    p0, p1 = (int(x) for x in args.profile_steps.split(","))
    prof = None
    times = {"data": [], "forward": [], "backward": [], "optimizer": [], "step": []}
    n_tok = n_samp = 0
    losses = []
    tok.padding_side = "left"
    t_start = time.time()
    model.train()
    for step in range(args.max_steps):
        if step == p0:
            acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if device == "cuda" else [])
            prof = torch.profiler.profile(activities=acts, record_shapes=False, profile_memory=True)
            prof.__enter__()
        ts = time.perf_counter()
        batch = [train[(step * args.bs + k) % len(train)] for k in range(args.bs)]
        enc = tok([format_prompt(r["source"], r["ir"]) for r in batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len).to(device)
        target = torch.tensor([label_ids[LABELS.index(r["label"])] for r in batch], device=device)
        td = time.perf_counter()
        logits = model(**enc).logits[:, -1, :].float()
        loss = torch.nn.functional.cross_entropy(logits, target)
        if device == "cuda":
            torch.cuda.synchronize()
        tf = time.perf_counter()
        loss.backward()
        if device == "cuda":
            torch.cuda.synchronize()
        tb = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        to = time.perf_counter()
        for k, v in (("data", td - ts), ("forward", tf - td), ("backward", tb - tf), ("optimizer", to - tb),
                     ("step", to - ts)):
            times[k].append(v)
        n_tok += int(enc["attention_mask"].sum())
        n_samp += len(batch)
        losses.append(float(loss))
        if prof is not None and step == p1:
            prof.__exit__(None, None, None)
            prof.export_chrome_trace(str(out / "torch_trace.json"))
            (out / "profiler_table.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
            prof = None
        if step % 20 == 0:
            print(f"step {step} loss {statistics.mean(losses[-20:]):.4f} step_s {times['step'][-1]:.2f}", flush=True)
    wall = time.time() - t_start
    if gpu:
        gpu.stop_flag = True
    model.save_pretrained(str(out / "adapter"))
    ev = evaluate(model, tok, val, label_ids, device)
    preds = ev.pop("preds")
    if base_eval:
        base_eval.pop("preds")
    peak = (torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    profile = {"device": device, "torch": torch.__version__, "threads": torch.get_num_threads(), "model": args.model,
               "steps": args.max_steps, "batch_size": args.bs, "wall_s": wall,
               "samples_per_s": n_samp / wall, "tokens_per_s": n_tok / wall,
               "step_time_breakdown_s": {k: {"mean": statistics.mean(v), "p50": statistics.median(v)} for k, v in times.items()},
               "peak_memory_mb": peak, "peak_memory_kind": "cuda_allocated" if device == "cuda" else "process_rss",
               "gpu_util": ({"mean_util_pct": statistics.mean(s[0] for s in gpu.samples),
                             "max_mem_used_mb": max(s[1] for s in gpu.samples), "n_samples": len(gpu.samples)}
                            if gpu and gpu.samples else None),
               "loss_first20": statistics.mean(losses[:20]), "loss_last20": statistics.mean(losses[-20:])}
    (out / "profile.json").write_text(json.dumps(profile, indent=1))
    (out / "eval.json").write_text(json.dumps({"base": base_eval, "trained": ev, "train_label_counts":
                                               Counter(r["label"] for r in train), "args": vars(args)}, indent=1))
    with open(out / "val_preds.jsonl", "w") as f:
        for r, p in zip(val, preds):
            f.write(json.dumps({**r, "pred": p}) + "\n")
    print(json.dumps({"profile": profile, "base_acc": base_eval and base_eval["accuracy"], "acc": ev["accuracy"]}, indent=1))


if __name__ == "__main__":
    main()
