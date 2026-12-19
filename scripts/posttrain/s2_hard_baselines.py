"""CPU baselines on S2-hard and on the old S2 test split.

Baselines (no learned model):
  rule_parser   labpt.protocol_parser.parse_procedure on the protocol text
  format_copy   the single most frequent gold answer in the S2-hard train split, for every item
  first_step    the first gold step of the most frequent train answer, repeated (format only)
For S2-hard the S2H metrics are used (exact step rate, field F1, ...). For the old S2 test split
the S2 exact step rate is used, with the rule parser and the most frequent S2 train answer.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from labpt.protocol_parser import parse_procedure  # noqa: E402
from labpt.rewards import protocol2actions_exact_step_rate  # noqa: E402
from posttrain.s2_hard_ir import score  # noqa: E402


def rule(text: str) -> str:
    acts = parse_procedure(text, max_steps=10_000)
    return json.dumps([{"action": a.action, "params": dict(a.params)} for a in acts], ensure_ascii=False)


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else None


def main() -> None:
    hard = {sp: [json.loads(l) for l in open(REPO / "data" / "s2_hard" / f"sft_{sp}.jsonl")] for sp in ("train", "test")}
    freq = Counter(r["answer"] for r in hard["train"]).most_common(1)[0]
    template = freq[0]
    out = {"format_copy_answer": template, "format_copy_train_count": freq[1]}
    res = defaultdict(lambda: defaultdict(list))
    per_stratum = defaultdict(lambda: defaultdict(list))
    cf = defaultdict(list)
    for r in hard["test"]:
        src, gold = r["meta"]["source_text"], r["answer"]
        preds = {"rule_parser": rule(src), "format_copy": template,
                 "gold_copy": gold}
        for name, p in preds.items():
            s = score(p, gold)
            for k in ("exact_step_rate", "exact_match", "field_f1", "action_f1", "gate", "total"):
                res[name][k].append(s[k])
            for st in r["meta"]["strata"]:
                per_stratum[name][st].append(s["exact_step_rate"])
        c = r["meta"].get("counterfactual")
        if c:
            # a prediction that ignores the changed quantity: the gold of the original text
            s_same = score(gold, c["answer"])
            cf["stale_gold_exact_step_rate"].append(s_same["exact_step_rate"])
            cf["stale_gold_field_f1"].append(s_same["field_f1"])
    out["s2_hard_test_n"] = len(hard["test"])
    out["s2_hard"] = {n: {k: mean(v) for k, v in d.items()} for n, d in res.items()}
    out["s2_hard_exact_step_by_stratum"] = {n: {st: [mean(v), len(v)] for st, v in d.items()} for n, d in per_stratum.items()}
    out["s2_hard_counterfactual"] = {k: [mean(v), len(v)] for k, v in cf.items()}

    s2 = {}
    tr = [json.loads(l) for l in open(REPO / "data" / "v0" / "tasks" / "sft_train.jsonl")]
    tr = [r for r in tr if r.get("task") == "protocol2actions"]
    s2_template = Counter(r["answer"] for r in tr).most_common(1)[0][0]
    te = [json.loads(l) for l in open(REPO / "data" / "v0" / "tasks" / "sft_test.jsonl")]
    te = [r for r in te if r.get("task") == "protocol2actions"]
    rr, ff = [], []
    for r in te:
        user = next(m["content"] for m in r["prompt"] if m["role"] == "user")
        body = user.split("\n\n", 1)[-1]
        rr.append(protocol2actions_exact_step_rate(rule(body), r["answer"]))
        ff.append(protocol2actions_exact_step_rate(s2_template, r["answer"]))
    s2 = {"n": len(te), "rule_parser_exact_step": mean(rr), "format_copy_exact_step": mean(ff),
          "format_copy_answer": s2_template}
    out["old_s2_test"] = s2
    dst = REPO / "results" / "posttrain" / "s2_hard"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "baselines.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
