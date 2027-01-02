"""CPU smoke for the LabDojo bridge: verified demos -> SFT -> GRPO on the tiny model, with profiling.

Usage (from the repo root, LabDojo located by LABDOJO_ROOT or an install of the pinned commit):
    LABDOJO_ROOT=/path/to/LabDojo .venv/bin/python scripts/labdojo_smoke.py \
        [--out outputs/labdojo/smoke] [--summary results/labdojo/cpu_smoke_summary.json]

This checks that the pieces connect. The tiny random model is not expected to solve any
LabDojo task, so GRPO rewards near 0 are the expected outcome, not a result.
Profiling uses src/labpt/profiling.py StepTimer; GPU fields are null on CPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from labpt.profiling import StepTimer  # noqa: E402
from posttrain import labdojo_bridge as lb  # noqa: E402
from posttrain.batching import clone_frozen  # noqa: E402
from posttrain.grpo import train_grpo  # noqa: E402
from posttrain.metrics import StepLogger  # noqa: E402
from posttrain.sft import train_sft  # noqa: E402
from posttrain.tiny import build_tiny_lm  # noqa: E402


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


class PhaseTimer(StepTimer):
    """StepTimer whose breakdown accumulates time per phase within a step."""

    def start(self):
        super().start()
        self.phase, self.tokens = "other", 0

    def enter(self, phase):
        now = time.perf_counter()
        self.parts[self.phase] = round(self.parts.get(self.phase, 0.0) + now - self.tl, 5)
        self.tl, self.phase = now, phase


class TimedLogger(StepLogger):
    """Closes one StepTimer step each time the trainer logs a step."""

    def __init__(self, timer: PhaseTimer, items_per_step: int):
        super().__init__()
        self.timer, self.items = timer, items_per_step

    def add(self, row):
        self.timer.enter("other")
        dt = time.perf_counter() - self.timer.t0
        self.timer.end(self.items, train_tokens=self.timer.tokens,
                       train_tokens_per_s=round(self.timer.tokens / dt, 1), cpu_peak_rss_mb=_rss_mb())
        super().add(row)
        self.timer.start()


def _hook(model, timer: PhaseTimer):
    """Attribute policy forward time to grad / no-grad phases and count trained tokens."""

    def pre(_mod, args, kwargs):
        grad = torch.is_grad_enabled()
        timer.enter("policy_forward_grad" if grad else "policy_forward_no_grad")
        ids = kwargs.get("input_ids", args[0] if args else None)
        if grad and ids is not None:
            timer.tokens += int(ids.numel())

    def post(_mod, _args, _kwargs, _out):
        timer.enter("other")

    return [model.register_forward_pre_hook(pre, with_kwargs=True),
            model.register_forward_hook(post, with_kwargs=True)]


def _profile_summary(timer: PhaseTimer) -> dict:
    s = timer.close()
    rows = timer.rows[1:] or timer.rows
    phases = sorted({k for r in rows for k in r["breakdown_s"]})
    s["mean_breakdown_s"] = {k: round(sum(r["breakdown_s"].get(k, 0.0) for r in rows) / len(rows), 5) for k in phases}
    s["mean_train_tokens_per_s"] = round(sum(r["train_tokens_per_s"] for r in rows) / len(rows), 1)
    s["cpu_peak_rss_mb"] = _rss_mb()
    s["steps_excluded_as_warmup"] = 1 if len(timer.rows) > 1 else 0
    return s


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="outputs/labdojo/smoke")
    p.add_argument("--summary", default=None, help="also write a small summary JSON here")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--dispatch-teacher-scenarios", type=int, default=8)
    p.add_argument("--sft-steps", type=int, default=300)
    p.add_argument("--sft-lr", type=float, default=3e-3)
    p.add_argument("--grpo-steps", type=int, default=4)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=24)
    args = p.parse_args(argv)

    status = lb.labdojo_status()
    if not status["available"]:
        print(f"LabDojo unavailable: {status['reason']}", flush=True)
        return 2
    torch.manual_seed(0)
    torch.set_num_threads(4)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; pass a new --out")
    out.mkdir(parents=True, exist_ok=True)
    tasks = list(lb.shipped_tasks())
    print("LabDojo", status["version"], status["commit"], "tasks", tasks, flush=True)

    t0 = time.perf_counter()
    manifest = lb.generate_demonstrations(out / "demos", tasks=tasks, seeds=args.seeds,
                                          dispatch_teacher_scenarios=args.dispatch_teacher_scenarios)
    demo_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    reverified = lb.verify_demonstrations(out / "demos")
    reverify_s = time.perf_counter() - t0
    rows = lb.load_sft_rows(out / "demos" / "sft.jsonl")
    examples = lb.to_posttrain_examples(rows)
    print("demos", manifest["totals"], "reverified", reverified, flush=True)

    # Tamper check on real sealed records: edit the outcome or the last action, score through verify_reward.
    scorer = lb.LabDojoVerifiedReward()
    records = [json.loads(x) for x in (out / "demos" / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    tamper = {"records": 0, "rejected": 0}
    for item in records:
        spec = lb._load().EpisodeSpec(item["task"], item["seed"], lang="en", max_turns=item["max_turns"])
        for edit in ("outcome", "action"):
            rec = copy.deepcopy(item["record"])
            if edit == "outcome":
                rec["report"]["strict_pass"] = not rec["report"]["strict_pass"]
            else:
                rec["training"]["turns"][-1]["decision"] = {"submit": {}}
            tamper["records"] += 1
            tamper["rejected"] += scorer.score_record(rec, spec) is None

    model, tok = build_tiny_lm(seed=0, n_positions=args.context)
    sft_timer = PhaseTimer(out / "sft", name="labdojo_sft")
    handles = _hook(model, sft_timer)
    sft_timer.start()
    t0 = time.perf_counter()
    sft = train_sft(examples, steps=args.sft_steps, batch_size=2, lr=args.sft_lr, seed=0, max_length=args.context,
                    model=model, tokenizer=tok, logger=TimedLogger(sft_timer, 2))
    sft_wall = time.perf_counter() - t0
    for h in handles:
        h.remove()
    sft_prof = _profile_summary(sft_timer)

    max_prompt = args.context - args.max_new_tokens
    prompts_all = lb.build_grpo_prompts(tasks, args.seeds)
    prompts = [q for q in prompts_all if len(tok.encode(q["prompt"], add_special_tokens=False)) <= max_prompt]
    reward = lb.LabDojoVerifiedReward()
    policy = sft["model"]
    reference, anchor = clone_frozen(policy), clone_frozen(policy)
    grpo_timer = PhaseTimer(out / "grpo", name="labdojo_grpo")

    def timed_reward(prompt, completion, meta):
        grpo_timer.enter("reward_replay_verify")
        try:
            return reward(prompt, completion, meta)
        finally:
            grpo_timer.enter("other")

    handles = _hook(policy, grpo_timer)
    grpo_timer.start()
    t0 = time.perf_counter()
    grpo = train_grpo(prompts, timed_reward, model=policy, tokenizer=tok, reference=reference, sft_anchor=anchor,
                      steps=args.grpo_steps, group_size=2, prompts_per_step=2, max_new_tokens=args.max_new_tokens,
                      seed=0, logger=TimedLogger(grpo_timer, 4))
    grpo_wall = time.perf_counter() - t0
    for h in handles:
        h.remove()
    grpo_prof = _profile_summary(grpo_timer)
    grpo_rows = grpo["logger"].as_dicts()

    summary = {
        "what": "CPU smoke of the LabDojo bridge on the tiny random GPT-2 (posttrain.tiny). Not a model result.",
        "labdojo": {k: status[k] for k in ("version", "commit", "commit_matches_pin", "via", "license")},
        "tasks": tasks,
        "seeds": args.seeds,
        "host": {"python": platform.python_version(), "torch": torch.__version__,
                 "cuda_available": torch.cuda.is_available(), "threads": torch.get_num_threads()},
        "demonstrations": {"totals": manifest["totals"], "per_task": manifest["per_task"],
                           "dispatch_teacher_rows": (manifest["dispatch_teachers"] or {}).get("rows", 0),
                           "dispatch_teacher_labdojo_counts": {k: v for k, v in ((manifest["dispatch_teachers"] or {})
                                                               .get("labdojo_summary") or {}).items()
                                                               if k in ("verified", "failed", "redundant", "duplicate", "selected")},
                           "reverified": reverified, "generate_s": round(demo_s, 3), "reverify_s": round(reverify_s, 3)},
        "tamper_check": tamper,
        "sft": {"trainer": "posttrain.sft.train_sft", "examples": len(examples), "steps": args.sft_steps,
                "batch_size": 2, "lr": args.sft_lr, "max_length": args.context, "losses": [round(x, 4) for x in sft["losses"]],
                "wall_s": round(sft_wall, 3), "profile": sft_prof},
        "grpo": {"trainer": "posttrain.grpo.train_grpo", "prompts_built": len(prompts_all), "prompts_used": len(prompts),
                 "steps": args.grpo_steps, "group_size": 2, "prompts_per_step": 2, "max_new_tokens": args.max_new_tokens,
                 "losses": [round(x, 6) for x in grpo["losses"]],
                 "reward_mean_per_step": [r["reward_mean"] for r in grpo_rows],
                 "zero_variance_group_fraction_per_step": [r["zero_variance_group_fraction"] for r in grpo_rows],
                 "reward_counts": reward.counts, "reference_unchanged": grpo["reference_unchanged"],
                 "wall_s": round(grpo_wall, 3), "profile": grpo_prof},
    }
    text = json.dumps(summary, indent=1, sort_keys=True) + "\n"
    (out / "summary.json").write_text(text, encoding="utf-8")
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
