"""Evaluate the deterministic layer on held-out mutations and real protocols.

Reports per-mutation recall (mutant flagged), label accuracy (the expected
label appears among the issues), precision over a clean+mutant mix, the false
deny rate on clean pairs, and latency. It also runs the checker on IRs from
the repo's own rule parser (parse_procedure) over the same real protocols, as
an independent-builder drift measurement.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from labpt.align import aligned_reward, alignment_score, from_actions, from_dict
from labpt.protocol_parser import parse_procedure


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/protocol_align/data/ir_bio_test.jsonl")
    ap.add_argument("--out", default="/workspace/protocol_align/results/deterministic_eval.json")
    ap.add_argument("--parser-drift", action="store_true")
    args = ap.parse_args()
    recs = [json.loads(line) for line in open(args.data)]
    flagged = Counter()
    labelled = Counter()
    n = Counter()
    lat = []
    rewards = defaultdict(list)
    examples = defaultdict(list)
    for r in recs:
        ir = from_dict(r["ir"])
        t0 = time.perf_counter()
        sc = alignment_score(r["source"], ir)
        rw = aligned_reward(r["source"], ir, score=sc)
        lat.append((time.perf_counter() - t0) * 1000)
        k = r["mutation"]
        n[k] += 1
        rewards[k].append(rw.total)
        is_flag = not sc.faithful
        flagged[k] += int(is_flag)
        labs = {i[1] for i in sc.details["issues"]}
        if k == "swap_order":
            ok = not sc.order_ok
        elif k == "truncate":
            ok = sc.vacuous or "missing" in labs
        else:
            ok = r["expected"] in labs if k != "clean" else not is_flag
        labelled[k] += int(ok)
        if (k == "clean" and is_flag) or (k != "clean" and not is_flag):
            if len(examples[k]) < 5:
                examples[k].append({"protocol_id": r["protocol_id"], "note": r.get("note"),
                                    "issues": sc.details["issues"][:4]})
    clean_flag = flagged["clean"]
    per = {}
    for k in sorted(n):
        if k == "clean":
            continue
        tp = flagged[k]
        fp = clean_flag  # clean records flagged
        per[k] = {"n": n[k], "recall": tp / n[k], "label_acc": labelled[k] / n[k],
                  "precision_vs_clean": tp / (tp + fp) if tp + fp else 1.0,
                  "mean_reward": statistics.mean(rewards[k])}
    res = {"data": args.data, "n_records": len(recs), "clean": {"n": n["clean"], "false_deny": clean_flag,
           "false_deny_rate": clean_flag / max(1, n["clean"]), "mean_reward": statistics.mean(rewards["clean"])},
           "per_mutation": per, "latency_ms": {"mean": statistics.mean(lat), "p50": statistics.median(lat),
                                               "p95": sorted(lat)[int(0.95 * len(lat)) - 1]},
           "misses": examples}
    if args.parser_drift:
        drift = Counter()
        cats = Counter()
        tot = 0
        for r in recs:
            if r["mutation"] != "clean":
                continue
            tot += 1
            ir = from_actions(parse_procedure(r["source"], max_steps=10_000))
            sc = alignment_score(r["source"], ir)
            drift["flagged"] += int(not sc.faithful)
            for kind, lab, *_ in sc.details["issues"]:
                cats[f"{kind}:{lab}"] += 1
        res["parse_procedure_drift"] = {"protocols": tot, "flagged": drift["flagged"],
                                        "issue_counts": dict(cats.most_common(12))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "misses"}, indent=1))


if __name__ == "__main__":
    main()
