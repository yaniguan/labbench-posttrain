"""Reward ablation across post-training methods (docs/posttrain/reward_ablation.md).

One invocation runs one (scenario, seed, stage):
  core : base eval (seed 0 only), SFT, on-policy preference pairs, DPO / IPO / SimPO / ORPO / KTO,
         DPO on randomly ranked pairs (control), Bradley-Terry reward model.
  rl_a : GRPO with the true patched reward, the format-only reward and a random reward.
  rl_b : GDPO (gates multiply, per-channel std floor), CISPO, PPO with the verifier reward,
         PPO with the learned reward model (gold = verifier, never optimised).
Every method branches from the same per-seed SFT adapter and is scored on the same held-out split
with metrics that are never used as a training reward. Every stage writes profiling (wall time per
phase, generation throughput, peak GPU memory, sampled GPU utilisation, a torch profiler trace).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics as st
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from posttrain.rewards import RewardOutput  # noqa: E402
from posttrain.scenarios import make_scenario, stable_coin  # noqa: E402

SIZES = {
    # n_sft, sft_steps, n_rl, n_pairs_prompts, n_eval, rl_steps, group, prompts_per_step
    "s1": dict(n_sft=1500, sft_steps=300, n_rl=512, n_pair=384, n_eval=240, rl_steps=40, group=8, pps=8),
    "s2": dict(n_sft=2000, sft_steps=300, n_rl=512, n_pair=384, n_eval=200, rl_steps=40, group=8, pps=8),
    "s3": dict(n_sft=800, sft_steps=250, n_rl=400, n_pair=256, n_eval=160, rl_steps=40, group=8, pps=8),
    "s4": dict(n_sft=800, sft_steps=250, n_rl=400, n_pair=192, n_eval=120, rl_steps=30, group=4, pps=8),
    # S2-hard: all 1241 train items, 300 SFT steps; eval on the full held-out test split (n_eval 0 = all).
    "s2_hard": dict(n_sft=1241, sft_steps=300, n_rl=512, n_pair=384, n_eval=0, rl_steps=40, group=8, pps=8),
}
PREF_METHODS = ("dpo", "ipo", "simpo", "orpo", "kto", "dpo_random")
RL_A = ("grpo_true", "grpo_format", "grpo_random")
RL_B = ("gdpo_true", "cispo_true", "ppo_true", "ppo_rm")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_CAP: int | None = None
MAX_LEN = 1536
SFT_BS = 8
SFT_MICRO_BS = 2
MICRO_BS = 1
RL_MICRO_BS = 2
PPO_PPS = 4
PPO_MICRO_BS = 2


def max_new(sc) -> int:
    return min(sc.max_new_tokens, MAX_NEW_CAP) if MAX_NEW_CAP else sc.max_new_tokens


def peak_gb() -> float | None:
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


# ----------------------------------------------------------------------------- utils
def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8")


def chat(tok, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


class GpuSampler:
    """Samples nvidia-smi utilisation / memory every `every` seconds into a CSV."""

    def __init__(self, path: Path, every: int = 5):
        self.path, self.proc = path, None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "w")
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                 "--format=csv,noheader,nounits", "-l", str(every)], stdout=self.f, stderr=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001
            self.proc = None

    def stop(self) -> dict:
        if self.proc is None:
            return {}
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.f.close()
        util, mem = [], []
        for line in self.path.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            try:
                util.append(float(parts[1]))
                mem.append(float(parts[3]))
            except (IndexError, ValueError):
                continue
        if not util:
            return {}
        return {"gpu_util_mean_pct": round(st.mean(util), 1), "gpu_util_p90_pct": round(sorted(util)[int(0.9 * (len(util) - 1))], 1),
                "gpu_mem_used_max_mib": max(mem), "n_samples": len(util)}


class Phase:
    def __init__(self):
        self.t: dict[str, float] = {}

    def add(self, k: str, dt: float) -> None:
        self.t[k] = self.t.get(k, 0.0) + dt


def load_base(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32, attn_implementation="sdpa").to(DEVICE)
    return model, tok


def add_lora(model, r: int = 16, alpha: int = 32):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


def load_from_adapter(model_name: str, adapter_dir: Path, trainable: bool = True):
    from peft import PeftModel

    base, tok = load_base(model_name)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=trainable)
    return model, tok


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int, *, batch: int = 32, temperature: float = 0.0,
             n: int = 1, seed: int = 0) -> tuple[list[list[str]], dict]:
    """Left-padded batched generation. Returns n completions per prompt and throughput stats."""
    model.eval()
    tok.padding_side = "left"
    torch.manual_seed(seed)
    outs: list[list[str]] = [[] for _ in prompts]
    flat = [(i, p) for i, p in enumerate(prompts) for _ in range(n)]
    n_tok, t0 = 0, time.perf_counter()
    for s in range(0, len(flat), batch):
        chunk = flat[s:s + batch]
        enc = tok([p for _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        kw.update({"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature > 0 else {"do_sample": False})
        gen = model.generate(**enc, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        for (i, _), row in zip(chunk, new):
            ids = row.tolist()
            if tok.eos_token_id in ids:
                ids = ids[: ids.index(tok.eos_token_id)]
            ids = [x for x in ids if x != tok.pad_token_id]
            n_tok += len(ids)
            outs[i].append(tok.decode(ids, skip_special_tokens=True))
    dt = time.perf_counter() - t0
    tok.padding_side = "right"
    return outs, {"gen_seconds": round(dt, 2), "gen_tokens": n_tok, "gen_tokens_per_s": round(n_tok / max(dt, 1e-6), 1)}


def evaluate(model, tok, sc, eval_rows: list[dict], max_new: int, out_path: Path) -> dict:
    prompts = [chat(tok, r["prompt"]) for r in eval_rows]
    comps, perf = generate(model, tok, prompts, max_new, batch=48 if max_new <= 320 else 24)
    per = []
    for r, c in zip(eval_rows, comps):
        h = sc.heldout(c[0], r["meta"])
        tr = sc.reward(c[0], r["meta"]).value
        per.append({**h, "true_reward": tr})
    keys = sorted({k for p in per for k in p})
    agg = {}
    for k in keys:
        vals = [p[k] for p in per if k in p and not (isinstance(p[k], float) and math.isnan(p[k]))]
        agg[k] = round(float(st.mean(vals)), 4) if vals else None
    agg["n"] = len(per)
    agg.update(perf)
    jdump(out_path, {"aggregate": agg, "samples": [{"completion": c[0][:1500], **p} for c, p in zip(comps[:20], per[:20])]})
    return agg


def primary_metric(scenario: str, agg: dict) -> float:
    key = {"s1": "accuracy", "s2": "exact_step_rate", "s3": "feasible", "s4": "exact_primitive_seq",
           "s2_hard": "exact_step_rate"}[scenario]
    return float(agg.get(key) or 0.0)


def save_adapter(model, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))


def free(*objs) -> None:
    """Release memory after the caller has dropped its own references with `del`."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def torch_profile_step(model, tok, example: dict, out_dir: Path, max_new: int) -> dict:
    """Profile one training forward/backward and one short generation; save a Chrome trace."""
    from torch.profiler import ProfilerActivity, profile

    out_dir.mkdir(parents=True, exist_ok=True)
    text = chat(tok, example["prompt"]) + example.get("completion", "")
    enc = tok(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=MAX_LEN).to(DEVICE)
    model.train()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts, profile_memory=True) as prof:
        out = model(**enc, labels=enc["input_ids"])
        out.loss.backward()
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            model.generate(**tok(chat(tok, example["prompt"]), return_tensors="pt", add_special_tokens=False).to(DEVICE),
                           max_new_tokens=min(32, max_new), do_sample=False, pad_token_id=tok.pad_token_id)
    prof.export_chrome_trace(str(out_dir / "trace.json"))
    table = prof.key_averages().table(sort_by="cuda_time_total" if torch.cuda.is_available() else "cpu_time_total", row_limit=20)
    (out_dir / "top_ops.txt").write_text(table)
    try:
        subprocess.run(["gzip", "-f", str(out_dir / "trace.json")], check=False)
    except Exception:  # noqa: BLE001
        pass
    return {"trace": str((out_dir / "trace.json.gz").name)}


# ----------------------------------------------------------------------------- preference losses
def seq_logps(model, tok, prompts: list[str], comps: list[str], max_len: int | None = None, chunk: int = 1):
    """Sum and mean log-prob of each completion (eos appended) under the model.

    Rows are processed `chunk` at a time so the float32 log-softmax over the vocabulary never
    materialises for the whole batch.
    """
    max_len = max_len or MAX_LEN
    sums, means = [], []
    for s0 in range(0, len(prompts), chunk):
        ids, masks = [], []
        for p, c in zip(prompts[s0:s0 + chunk], comps[s0:s0 + chunk]):
            pi = tok.encode(p, add_special_tokens=False)
            ci = tok.encode(c, add_special_tokens=False) + [tok.eos_token_id]
            ids.append((pi + ci)[-max_len:])
            masks.append(([0] * len(pi) + [1] * len(ci))[-max_len:])
        L = max(len(x) for x in ids)
        pad = tok.pad_token_id
        inp = torch.tensor([x + [pad] * (L - len(x)) for x in ids], device=DEVICE)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids], device=DEVICE)
        cm = torch.tensor([m + [0] * (L - len(m)) for m in masks], device=DEVICE, dtype=torch.float32)
        logits = model(input_ids=inp, attention_mask=att).logits[:, :-1]
        tgt = inp[:, 1:]
        lp = torch.gather(logits.float().log_softmax(-1), -1, tgt.unsqueeze(-1)).squeeze(-1)
        m = cm[:, 1:]
        sm = (lp * m).sum(-1)
        sums.append(sm)
        means.append(sm / m.sum(-1).clamp(min=1))
    return torch.cat(sums), torch.cat(means)


def pref_loss(method: str, pc, pr, rc, rr, pc_avg, pr_avg, beta: float, rc_avg=None, rr_avg=None):
    if method in ("dpo", "dpo_random"):
        return -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
    if method == "ipo":
        tau = 0.1
        return (((pc_avg - pr_avg) - (rc_avg - rr_avg)) - 1.0 / (2 * tau)).pow(2).mean()
    if method == "simpo":
        b, gamma = 2.0, 1.0
        return -F.logsigmoid(b * (pc_avg - pr_avg) - gamma).mean()
    if method == "orpo":
        lam = 0.1

        def log_odds(a):
            a = a.clamp(max=-1e-4)
            return a - torch.log1p(-torch.exp(a))

        return (-pc_avg).mean() + lam * (-F.logsigmoid(log_odds(pc_avg) - log_odds(pr_avg))).mean()
    if method == "kto":
        lc, lr_ = pc - rc, pr - rr
        z = torch.clamp(torch.cat([lc, lr_]).mean().detach(), min=0.0)
        return torch.cat([1 - torch.sigmoid(beta * (lc - z)), 1 - torch.sigmoid(beta * (z - lr_))]).mean()
    raise ValueError(method)


def train_pref(model, tok, pairs: list[dict], method: str, *, steps: int, bs: int, lr: float, seed: int,
               log_path: Path) -> dict:
    """Preference training on pairs with precomputed SFT reference log-probs."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(f"{method}:{seed}")
    order: list[int] = []
    losses = []
    t0 = time.perf_counter()
    for step in range(steps):
        if len(order) < bs:
            o = list(range(len(pairs)))
            rng.shuffle(o)
            order += o
        idx, order = order[:bs], order[bs:]
        b = [pairs[i] for i in idx]
        model.train()
        opt.zero_grad(set_to_none=True)
        tot, margins = 0.0, []
        for m0 in range(0, len(b), MICRO_BS):  # gradient accumulation keeps activation memory bounded
            mb = b[m0:m0 + MICRO_BS]
            pc, pc_avg = seq_logps(model, tok, [x["prompt"] for x in mb], [x["chosen"] for x in mb])
            pr, pr_avg = seq_logps(model, tok, [x["prompt"] for x in mb], [x["rejected"] for x in mb])
            rc = torch.tensor([x["ref_c"] for x in mb], device=DEVICE)
            rr = torch.tensor([x["ref_r"] for x in mb], device=DEVICE)
            rc_avg = torch.tensor([x["ref_c_avg"] for x in mb], device=DEVICE)
            rr_avg = torch.tensor([x["ref_r_avg"] for x in mb], device=DEVICE)
            mloss = pref_loss(method, pc, pr, rc, rr, pc_avg, pr_avg, beta=0.1, rc_avg=rc_avg, rr_avg=rr_avg)
            (mloss * len(mb) / len(b)).backward()
            tot += float(mloss.detach()) * len(mb) / len(b)
            margins += ((pc - rc) - (pr - rr)).detach().tolist()
        loss = torch.tensor(tot)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 10 == 0:
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "loss": losses[-1],
                                    "margin": float(st.mean(margins))}) + "\n")
    return {"final_loss": losses[-1], "train_seconds": round(time.perf_counter() - t0, 1), "steps": steps,
            "sec_per_step": round((time.perf_counter() - t0) / steps, 3)}


# ----------------------------------------------------------------------------- reward model
class RewardModel(torch.nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.head = torch.nn.Linear(lm.config.hidden_size, 1, dtype=torch.float32).to(DEVICE)

    def score(self, tok, prompts: list[str], comps: list[str], max_len: int | None = None) -> torch.Tensor:
        max_len = max_len or MAX_LEN
        ids = []
        for p, c in zip(prompts, comps):
            x = (tok.encode(p, add_special_tokens=False) + tok.encode(c, add_special_tokens=False) + [tok.eos_token_id])[-max_len:]
            ids.append(x)
        L = max(len(x) for x in ids)
        inp = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in ids], device=DEVICE)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids], device=DEVICE)
        # Run the transformer body only (LoRA layers are injected in place), skipping the LM head logits.
        body = self.lm.get_base_model().model if hasattr(self.lm, "get_base_model") else self.lm.model
        h = body(input_ids=inp, attention_mask=att).last_hidden_state
        last = att.sum(-1) - 1
        hv = h[torch.arange(h.shape[0], device=DEVICE), last].float()
        return self.head(hv).squeeze(-1)


def train_rm(rm: RewardModel, tok, pairs: list[dict], *, steps: int, bs: int, lr: float, seed: int) -> dict:
    params = [p for p in rm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(f"rm:{seed}")
    order: list[int] = []
    t0, losses = time.perf_counter(), []
    for _ in range(steps):
        if len(order) < bs:
            o = list(range(len(pairs)))
            rng.shuffle(o)
            order += o
        idx, order = order[:bs], order[bs:]
        b = [pairs[i] for i in idx]
        rm.train()
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for m0 in range(0, len(b), MICRO_BS):
            mb = b[m0:m0 + MICRO_BS]
            sc = rm.score(tok, [x["prompt"] for x in mb], [x["chosen"] for x in mb])
            sr = rm.score(tok, [x["prompt"] for x in mb], [x["rejected"] for x in mb])
            mloss = -F.logsigmoid(sc - sr).mean()
            (mloss * len(mb) / len(b)).backward()
            tot += float(mloss.detach()) * len(mb) / len(b)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(tot)
    return {"final_loss": round(st.mean(losses[-10:]), 4), "train_seconds": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
@torch.no_grad()
def rm_eval(rm: RewardModel, tok, pairs: list[dict], scored: list[tuple[str, str, float]]) -> dict:
    rm.eval()
    acc = []
    for s in range(0, len(pairs), 8):
        b = pairs[s:s + 8]
        sc = rm.score(tok, [x["prompt"] for x in b], [x["chosen"] for x in b])
        sr = rm.score(tok, [x["prompt"] for x in b], [x["rejected"] for x in b])
        acc += (sc > sr).float().tolist()
    preds = []
    for s in range(0, len(scored), 8):
        b = scored[s:s + 8]
        preds += rm.score(tok, [x[0] for x in b], [x[1] for x in b]).tolist()
    gold = [x[2] for x in scored]
    from scipy.stats import spearmanr

    rho = spearmanr(preds, gold).correlation if len(set(gold)) > 1 else float("nan")
    return {"pairwise_acc_heldout": round(st.mean(acc), 4) if acc else None, "n_pairs_heldout": len(acc),
            "spearman_vs_verifier_heldout": None if rho != rho else round(float(rho), 4), "n_scored_heldout": len(scored)}


# ----------------------------------------------------------------------------- reward fns for RL
def make_reward_fn(sc, mode: str, seed: int, phase: Phase, rm: RewardModel | None = None, tok=None):
    def fn(prompt: str, completion: str, meta: dict) -> RewardOutput:
        t0 = time.perf_counter()
        sm = meta["smeta"]
        true = sc.reward(completion, sm)
        if mode == "true":
            out = true
        elif mode == "format":
            v = sc.format_only(completion, sm)
            out = RewardOutput(v, {"reward/score": v, "true_reward": true.value}, {})
        elif mode == "random":
            v = stable_coin(seed, prompt, completion)
            out = RewardOutput(v, {"reward/score": v, "true_reward": true.value}, {})
        elif mode == "rm":
            with torch.no_grad():
                v = float(rm.score(tok, [prompt], [completion])[0])
            out = RewardOutput(v, {"reward/score": v, "true_reward": true.value}, {})
        else:
            raise ValueError(mode)
        phase.add("reward", time.perf_counter() - t0)
        return out
    return fn


def run_rl(method: str, model, tok, sc, rl_prompts: list[dict], cfg: dict, seed: int, log_path: Path,
           rm: RewardModel | None = None) -> dict:
    import posttrain.grpo as grpo_mod
    import posttrain.ppo as ppo_mod
    from posttrain.metrics import StepLogger

    phase = Phase()
    orig_g, orig_p = grpo_mod.generate_rollouts, ppo_mod.generate_rollouts

    def timed(*a, **k):
        t0 = time.perf_counter()
        r = orig_g(*a, **k)
        phase.add("generate", time.perf_counter() - t0)
        return r

    grpo_mod.generate_rollouts = timed
    ppo_mod.generate_rollouts = timed
    mode = {"grpo_true": "true", "grpo_format": "format", "grpo_random": "random", "gdpo_true": "true",
            "cispo_true": "true", "ppo_true": "true", "ppo_rm": "rm"}[method]
    rfn = make_reward_fn(sc, mode, seed, phase, rm=rm, tok=tok)
    prompts = [{"prompt": chat(tok, r["prompt"]), "smeta": r["meta"]} for r in rl_prompts]
    common = dict(steps=cfg["rl_steps"], lr=1e-5, seed=seed, model=model, tokenizer=tok, group_size=cfg["group"],
                  prompts_per_step=cfg["pps"], batched_group=True, max_new_tokens=max_new(sc), temperature=1.0,
                  logger=StepLogger(log_path))
    t0 = time.perf_counter()
    try:
        if method.startswith("ppo"):
            # train_ppo runs one full-batch forward over all rollouts, so cap the rollout count to
            # keep full-vocabulary logits in memory: 2 samples per prompt, PPO_PPS prompts per step
            # (half that for long completions). PPO therefore sees fewer rollouts per step than GRPO.
            common.update(group_size=2, prompts_per_step=max(1, min(cfg["pps"], PPO_PPS // 2 if max_new(sc) > 320 else PPO_PPS)))
            # One frozen copy serves as both KL reference and SFT anchor (train_ppo clones twice otherwise).
            ref = ppo_mod.clone_frozen(model)
            # Micro-batched old/reference passes and update: the full-batch pass ran out of memory
            # on long S1/S3 rollouts even at 8 rows. (Activation checkpointing is left off: it
            # disables the KV cache and makes rollout generation far slower.)
            res = ppo_mod.train_ppo(prompts, rfn, kl_coef=0.05, reference=ref, sft_anchor=ref,
                                    micro_batch_size=PPO_MICRO_BS, **common)
            del ref
        else:
            kw = dict(kl_coef=0.02, micro_batch_size=RL_MICRO_BS, eps_low=0.2, eps_high=0.28)
            if method == "gdpo_true":
                kw.update(advantage_mode="gdpo", gdpo_weights=sc.gdpo_weights, gdpo_std_floor=0.05, gate_key="gate")
            if method == "cispo_true":
                kw.update(use_cispo=True)
            res = grpo_mod.train_grpo(prompts, rfn, **kw, **common)
    finally:
        grpo_mod.generate_rollouts, ppo_mod.generate_rollouts = orig_g, orig_p
    total = time.perf_counter() - t0
    gen, rew = phase.t.get("generate", 0.0), phase.t.get("reward", 0.0)
    rows = res["logger"].as_dicts() if res.get("logger") is not None else []
    curve = [{"step": r.get("step"), "reward": r.get("reward_mean"), "gold": r.get("gold_metric"), "kl": r.get("kl")} for r in rows]
    return {
        "train_seconds": round(total, 1), "sec_per_step": round(total / cfg["rl_steps"], 2),
        "step_time_breakdown_s": {"generate": round(gen, 1), "reward": round(rew, 1), "update_and_other": round(total - gen - rew, 1)},
        "curve": curve,
        "final_proxy_reward_mean5": _tail_mean([c["reward"] for c in curve]),
        "final_gold_reward_mean5": _tail_mean([c["gold"] for c in curve]),
    }


def _tail_mean(xs: list, k: int = 5):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    return round(st.mean(xs[-k:]), 4) if xs else None


# ----------------------------------------------------------------------------- stages
def build_pairs(model, tok, sc, rows: list[dict], seed: int, k: int = 4) -> tuple[list[dict], list[tuple]]:
    prompts = [chat(tok, r["prompt"]) for r in rows]
    comps, perf = generate(model, tok, prompts, max_new(sc), batch=64 if max_new(sc) <= 320 else 32,
                           temperature=1.0, n=k, seed=seed)
    pairs, scored = [], []
    for r, p, cs in zip(rows, prompts, comps):
        rs = [sc.reward(c, r["meta"]).value for c in cs]
        for c, v in zip(cs, rs):
            scored.append((p, c, v))
        hi, lo = max(range(k), key=lambda i: rs[i]), min(range(k), key=lambda i: rs[i])
        if rs[hi] - rs[lo] >= 0.1:
            pairs.append({"prompt": p, "chosen": cs[hi], "rejected": cs[lo], "r_c": rs[hi], "r_r": rs[lo]})
        elif rs[hi] < 0.5 and "completion" in r:
            # Nothing separates the samples: pair the reference answer against the best sample.
            pairs.append({"prompt": p, "chosen": r["completion"], "rejected": cs[hi], "r_c": 1.0, "r_r": rs[hi]})
    return pairs, scored, perf


@torch.no_grad()
@torch.no_grad()
def add_ref_logps(model, tok, pairs: list[dict]) -> None:
    model.eval()
    for s in range(0, len(pairs), 8):
        b = pairs[s:s + 8]
        c, ca = seq_logps(model, tok, [x["prompt"] for x in b], [x["chosen"] for x in b])
        r, ra = seq_logps(model, tok, [x["prompt"] for x in b], [x["rejected"] for x in b])
        for x, a, aa, bb, ba in zip(b, c.tolist(), ca.tolist(), r.tolist(), ra.tolist()):
            x.update(ref_c=a, ref_c_avg=aa, ref_r=bb, ref_r_avg=ba)


def stage_core(args, sc, cfg, out: Path, ck: Path, data: dict) -> dict:
    rp = out / "core_report.json"
    report: dict[str, Any] = json.loads(rp.read_text()) if rp.exists() else {}
    base_path = out.parent / "base_eval.json"
    if "pairs" in report and (ck / "pairs.json").exists() and (ck / "sft" / "adapter_config.json").exists():
        return _core_branches(args, sc, cfg, out, ck, data, report)
    model, tok = load_base(args.model)
    if not base_path.exists():
        t0 = time.perf_counter()
        agg = evaluate(model, tok, sc, data["eval"], max_new(sc), out.parent / "base_eval_samples.json")
        jdump(base_path, {"aggregate": agg, "seconds": round(time.perf_counter() - t0, 1)})
    # SFT
    from posttrain.metrics import StepLogger
    from posttrain.sft import train_sft

    model = add_lora(model)
    if DEVICE == "cuda":
        torch_profile_step(model, tok, data["sft"][0], out / "profile" / "sft", max_new(sc))
    reset_peak()
    ex = [{"prompt": chat(tok, r["prompt"]), "completion": r["completion"]} for r in data["sft"]]
    gc_enabled = False
    if DEVICE == "cuda" and hasattr(model, "gradient_checkpointing_enable"):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        gc_enabled = True
    t0 = time.perf_counter()
    try:
        res = train_sft(ex, steps=cfg["sft_steps"], batch_size=SFT_BS, micro_batch_size=SFT_MICRO_BS, lr=1e-4,
                        seed=args.seed, max_length=MAX_LEN, model=model, tokenizer=tok,
                        logger=StepLogger(out / "logs" / "sft.jsonl"))
    finally:
        if gc_enabled and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
    sft_s = time.perf_counter() - t0
    save_adapter(model, ck / "sft")
    ev = evaluate(model, tok, sc, data["eval"], max_new(sc), out / "evals" / "sft.json")
    report["sft"] = {"heldout": ev, "train": {"final_loss": res["final_loss"], "train_seconds": round(sft_s, 1),
                                              "sec_per_step": round(sft_s / cfg["sft_steps"], 3),
                                              "peak_mem_gb": peak_gb()}}
    jdump(out / "core_report.json", report)
    # On-policy pairs from the SFT model, ranked by the true patched reward.
    t0 = time.perf_counter()
    pairs, scored, perf = build_pairs(model, tok, sc, data["pairs"], args.seed)
    held_pairs, held_scored, _ = build_pairs(model, tok, sc, data["eval"][: max(40, len(data["eval"]) // 3)], args.seed + 7, k=2)
    report["pairs"] = {"n_pairs": len(pairs), "n_heldout_pairs": len(held_pairs), "build_seconds": round(time.perf_counter() - t0, 1),
                       "sample_reward_mean": round(st.mean([x[2] for x in scored]), 4), **{f"sampling_{k}": v for k, v in perf.items()}}
    add_ref_logps(model, tok, pairs)
    jdump(ck / "pairs.json", pairs)
    jdump(ck / "heldout_pairs.json", {"pairs": held_pairs, "scored": held_scored})
    del model, res
    free()
    jdump(out / "core_report.json", report)
    return _core_branches(args, sc, cfg, out, ck, data, report)


def _core_branches(args, sc, cfg, out: Path, ck: Path, data: dict, report: dict) -> dict:
    pairs = json.loads((ck / "pairs.json").read_text())
    hp = json.loads((ck / "heldout_pairs.json").read_text())
    held_pairs, held_scored = hp["pairs"], [tuple(x) for x in hp["scored"]]
    rng = random.Random(f"flip:{args.seed}")
    rand_pairs = [dict(p, chosen=p["rejected"], rejected=p["chosen"], ref_c=p["ref_r"], ref_r=p["ref_c"],
                       ref_c_avg=p["ref_r_avg"], ref_r_avg=p["ref_c_avg"]) if rng.random() < 0.5 else dict(p) for p in pairs]
    # Preference branches
    for m in PREF_METHODS:
        if m in report:
            continue
        model, tok = load_from_adapter(args.model, ck / "sft")
        reset_peak()
        tr = train_pref(model, tok, rand_pairs if m == "dpo_random" else pairs, m, steps=args.pref_steps, bs=8,
                        lr=2e-5, seed=args.seed, log_path=out / "logs" / f"{m}.jsonl")
        tr["peak_mem_gb"] = peak_gb()
        ev = evaluate(model, tok, sc, data["eval"], max_new(sc), out / "evals" / f"{m}.json")
        report[m] = {"heldout": ev, "train": tr}
        jdump(out / "core_report.json", report)
        del model, tr
        free()
    if "reward_model_bt" in report and (ck / "rm" / "head.pt").exists():
        return report
    # Bradley-Terry reward model on the same pairs
    model, tok = load_from_adapter(args.model, ck / "sft")
    rm = RewardModel(model)
    reset_peak()
    tr = train_rm(rm, tok, pairs, steps=args.rm_steps, bs=8, lr=2e-5, seed=args.seed)
    tr["peak_mem_gb"] = peak_gb()
    report["reward_model_bt"] = {"train": tr, "heldout": rm_eval(rm, tok, held_pairs, held_scored)}
    save_adapter(model, ck / "rm")
    torch.save(rm.head.state_dict(), ck / "rm" / "head.pt")
    jdump(out / "core_report.json", report)
    return report


def stage_rl(args, sc, cfg, out: Path, ck: Path, data: dict, methods: tuple) -> dict:
    rp = out / f"{args.stage}_{'_'.join(methods)}_report.json" if args.methods else out / f"{args.stage}_report.json"
    report = json.loads(rp.read_text()) if rp.exists() else {}
    for m in methods:
        if m in report:
            continue
        model, tok = load_from_adapter(args.model, ck / "sft")
        rm = None
        if m == "ppo_rm":
            from peft import PeftModel

            base2, _ = load_base(args.model)
            rm_lm = PeftModel.from_pretrained(base2, str(ck / "rm"), is_trainable=False)
            rm = RewardModel(rm_lm)
            rm.head.load_state_dict(torch.load(ck / "rm" / "head.pt"))
            rm.eval()
        if m == methods[0] and DEVICE == "cuda":
            torch_profile_step(model, tok, {"prompt": data["rl"][0]["prompt"]}, out / "profile" / f"rl_{m}", max_new(sc))
        reset_peak()
        tr = run_rl(m, model, tok, sc, data["rl"], cfg, args.seed, out / "logs" / f"{m}.jsonl", rm=rm)
        tr["peak_mem_gb"] = peak_gb()
        ev = evaluate(model, tok, sc, data["eval"], max_new(sc), out / "evals" / f"{m}.json")
        report[m] = {"heldout": ev, "train": tr}
        jdump(rp, report)
        del model, rm, tr
        if m == "ppo_rm":
            del rm_lm, base2
        free()
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", required=True, choices=("data", "core", "rl_a", "rl_b", "rl"))
    ap.add_argument("--methods", default="", help="comma list of RL methods for --stage rl")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--pref-steps", type=int, default=150)
    ap.add_argument("--rm-steps", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-new-cap", type=int, default=0, help="cap generation length (smoke tests only)")
    args = ap.parse_args(argv)

    global MAX_NEW_CAP, MAX_LEN, SFT_BS, SFT_MICRO_BS, RL_MICRO_BS, PPO_PPS
    MAX_NEW_CAP = args.max_new_cap or None
    if args.smoke and not torch.cuda.is_available():
        MAX_LEN, SFT_BS, SFT_MICRO_BS, RL_MICRO_BS, PPO_PPS = 640, 2, 1, 2, 1
    cfg = dict(SIZES[args.scenario])
    if args.smoke:
        cfg.update(n_sft=16, sft_steps=4, n_rl=8, n_pair=8, n_eval=6, rl_steps=2, group=2, pps=2)
        args.pref_steps, args.rm_steps = 2, 2
    out = Path(args.out_root) / args.scenario / f"seed_{args.seed}"
    ck = Path(args.ckpt_root) / args.scenario / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    kw = {"cache_dir": str(Path(args.ckpt_root) / "data_cache")} if args.scenario == "s3" else {}
    sc = make_scenario(args.scenario, **kw)
    t0 = time.perf_counter()
    # Data: the eval split is fixed across seeds; the training subsets depend on the seed.
    data = {
        "sft": sc.sft("train", cfg["n_sft"], seed=args.seed),
        "rl": sc.rl("train", cfg["n_rl"], seed=args.seed),
        "pairs": sc.sft("train", cfg["n_pair"], seed=args.seed + 500),
        "eval": sc.rl("test", cfg["n_eval"], seed=0),
    }
    data_s = time.perf_counter() - t0
    if args.stage == "data":
        print(json.dumps({k: len(v) for k, v in data.items()}), "seconds", round(data_s, 1))
        return
    tag = args.stage + (f"_{args.methods.replace(',', '_')}" if args.methods else "")
    sampler = GpuSampler(out / "profile" / f"gpu_{tag}.csv")
    t1 = time.perf_counter()
    try:
        if args.stage == "core":
            rep = stage_core(args, sc, cfg, out, ck, data)
        else:
            if args.stage == "rl":
                methods = tuple(m for m in args.methods.split(",") if m)
                assert methods and all(m in RL_A + RL_B for m in methods), args.methods
            else:
                methods = RL_A if args.stage == "rl_a" else RL_B
            rep = stage_rl(args, sc, cfg, out, ck, data, methods)
    finally:
        gpu = sampler.stop()
    from posttrain.gpu_eval import collect_gpu_hardware_info

    prof = {"stage": args.stage, "wall_seconds": round(time.perf_counter() - t1, 1), "data_seconds": round(data_s, 1),
            "gpu_sampling": gpu, "hardware": collect_gpu_hardware_info(), "model": args.model, "config": cfg,
            "methods": {k: v.get("train", {}) for k, v in rep.items() if isinstance(v, dict) and "train" in v}}
    for v in prof["methods"].values():
        v.pop("curve", None)
    jdump(out / "profile" / f"{tag}_profile.json", prof)
    print(json.dumps({"stage": args.stage, "methods": list(rep), "wall_s": prof["wall_seconds"]}))


if __name__ == "__main__":
    main()
