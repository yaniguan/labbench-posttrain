"""Regenerate protocol2actions answers for existing checkpoints and score them under v1, v2 and v3.

Same protocol as scripts/eval_llm.py (first --n test items, chat template, greedy, --max_new tokens),
so the v1 column reproduces the archived number and the v3 column is the patched rescore.
Raw generations are saved next to the scores. Read-only with respect to the checkpoints.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from labpt import rewards  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", default=[], help="label=path; use label=none for the base model")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max_new", type=int, default=192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = [json.loads(line) for line in open(REPO_ROOT / "data/v0/tasks/sft_test.jsonl") if '"protocol2actions"' in line]
    rows = [r for r in rows if r["task"] == "protocol2actions"][: a.n]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    report = {"model": a.model, "n": len(rows), "max_new": a.max_new, "checkpoints": {}}
    for spec in a.adapter:
        label, path = spec.split("=", 1)
        model = base
        if path != "none":
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, path)
        model.eval()
        gens, t0 = [], time.time()
        for i in range(0, len(rows), 8):
            b = rows[i:i + 8]
            texts = [tok.apply_chat_template(e["prompt"], tokenize=False, add_generation_prompt=True) for e in b]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            gens += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        m: dict[str, list[float]] = {k: [] for k in ("v1_total", "v2_total_x2", "v3_total_x2", "v3_gate", "v3_param_precision",
                                                      "v2_param_precision", "exact_match", "exact_step_rate", "old_schema_valid")}
        for e, g in zip(rows, gens):
            ans = e["answer"]
            v2 = rewards.ordered_action_reward(g, ans)
            v3 = rewards.ordered_action_reward_v3(g, ans)
            m["v1_total"].append(rewards.total_reward(g, "protocol2actions", ans, {}))
            m["v2_total_x2"].append(2 * v2["total"])
            m["v3_total_x2"].append(2 * v3["total"])
            m["v3_gate"].append(v3["gate"])
            m["v3_param_precision"].append(v3["param_precision"])
            m["v2_param_precision"].append(v2["param_precision"])
            m["exact_match"].append(float(rewards.parse_json(g) == json.loads(ans)))
            m["exact_step_rate"].append(rewards.protocol2actions_exact_step_rate(g, ans))
            m["old_schema_valid"].append(rewards.schema_valid_actions(g))
        report["checkpoints"][label] = {
            "adapter": Path(path).name if path != "none" else None,
            "scores": {k: round(st.mean(v), 4) for k, v in m.items()},
            "seconds": round(time.time() - t0, 1),
            "generations": gens,
        }
        if path != "none":
            model = model.unload() if hasattr(model, "unload") else base
            base = model
        print(label, json.dumps(report["checkpoints"][label]["scores"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
