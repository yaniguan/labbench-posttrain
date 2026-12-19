"""Frontier-model labels on a sample of pairs, and agreement with the other layers.

Two samples from the held-out split:
  mutation: balanced pairs from the mutation set (labels known by construction);
  parser:   real pairs where the IR step comes from an independent builder
            (labpt.protocol_parser.parse_procedure), matched to source steps by
            the alignment checker. These have no construction label.
For each pair it records the deterministic verdict, the small verifier verdict
(if an adapter is given) and the frontier verdict, then reports agreement,
per-label confusion, and cost (seconds per call).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from labpt.align import adjudicate, align, from_actions, verify_pair
from labpt.align.ir import IRStep, render_step
from labpt.align.small_verifier import LABELS
from labpt.protocol_parser import parse_procedure


def parser_pairs(ir_path: str, n: int, seed: int) -> list[dict]:
    recs = [json.loads(line) for line in open(ir_path)]
    recs = [r for r in recs if r["mutation"] == "clean"]
    rng = random.Random(seed)
    rng.shuffle(recs)
    out = []
    for r in recs:
        ir = from_actions(parse_procedure(r["source"], max_steps=10_000))
        al = align(r["source"], ir)
        for i, j in sorted(al.match.items()):
            s = al.src_steps[i]
            out.append({"protocol_id": r["protocol_id"], "source": s.text.strip(),
                        "ir": render_step(ir.steps[j], 0), "label": None, "mutation": "parser",
                        "_step": ir.steps[j].to_dict()})
        if len(out) >= 4 * n:
            break
    rng.shuffle(out)
    return out[:n]


def mutation_pairs(path: str, n: int, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in open(path)]
    rng = random.Random(seed)
    out = []
    for lab in LABELS:
        rs = [r for r in rows if r["label"] == lab]
        rng.shuffle(rs)
        out.extend(rs[: n // 4])
    return out


def det_label(r: dict) -> str:
    from labpt.align.ir import from_dict
    if r.get("_step"):
        step = from_dict({"steps": [r["_step"]]}).steps[0]
    else:
        step = _parse_rendered(r["ir"])
    if step is None:
        return "missing"
    return verify_pair(r["source"], step).label


def _parse_rendered(text: str):
    """Rebuild an IRStep from the rendered form used in the pair files."""
    import re

    from labpt.align.holes import Hole
    from labpt.align.units import Quantity
    if text.strip() == "(none)":
        return None
    parts = [p.strip() for p in text.split("|")]
    op = parts[0].split(":", 1)[1].strip()
    st = IRStep(op)
    for p in parts[1:]:
        k, v = p.split("=", 1)
        if k == "quantities":
            for q in v.split("; "):
                m = re.fullmatch(r"(?:\[(\S+), (\S+)\]|(\S+)) (\S+)", q.strip())
                if not m:
                    continue
                lo = float(m.group(1) or m.group(3))
                hi = float(m.group(2) or m.group(3))
                unit = m.group(4)
                dim = {"nL": "volume", "s": "duration", "mCel": "temperature", "mg": "mass", "mM": "concentration",
                       "mg/mL": "concentration", "%": "concentration", "x": "concentration", "rpm": "speed",
                       "xg": "speed", "1": "count"}.get(unit, "count")
                bound = "point" if lo == hi else ("lower" if hi == float("inf") else "range")
                st.quantities.append(Quantity(dim, unit, lo, hi, bound))  # type: ignore[arg-type]
        elif k == "targets":
            st.targets = [x.strip() for x in v.split(",")]
        elif k == "reagents":
            st.reagents = [x.strip() for x in v.split(",")]
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="/workspace/protocol_align/data/pairs_bio_test.jsonl")
    ap.add_argument("--ir", default="/workspace/protocol_align/data/ir_bio_test.jsonl")
    ap.add_argument("--n-mutation", type=int, default=100)
    ap.add_argument("--n-parser", type=int, default=100)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="/workspace/protocol_align/frontier_cache")
    ap.add_argument("--out", default="/workspace/protocol_align/results/frontier_agreement.json")
    args = ap.parse_args()
    rows = mutation_pairs(args.pairs, args.n_mutation, 7) + parser_pairs(args.ir, args.n_parser, 7)
    for r in rows:
        r["det"] = det_label(r)
    if args.adapter:
        from labpt.align.small_verifier import SmallVerifier
        sv = SmallVerifier(adapter=args.adapter)
        for k in range(0, len(rows), 16):
            for r, v in zip(rows[k:k + 16], sv.batch([(x["source"], x["ir"]) for x in rows[k:k + 16]])):
                r["small"] = v.label
                r["small_conf"] = v.confidence

    def one(r):
        return adjudicate([(r["source"], r["ir"])], cache_dir=args.cache)[0]

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, rows))
    secs = []
    for r, a in zip(rows, res):
        r["frontier"] = a.label
        r["frontier_reason"] = a.reason
        if not a.cached:
            secs.append(a.seconds)
    rep = {}
    for sample in ("mutation", "parser"):
        rs = [r for r in rows if (r["mutation"] == "parser") == (sample == "parser") and r["frontier"]]
        d = {"n": len(rs), "frontier_failed": sum(1 for r in rows if (r["mutation"] == "parser") == (sample == "parser")
                                                  and not r["frontier"])}
        if sample == "mutation":
            d["frontier_vs_construction"] = sum(r["frontier"] == r["label"] for r in rs) / max(1, len(rs))
            d["det_vs_construction"] = sum(r["det"] == r["label"] for r in rs) / max(1, len(rs))
            if args.adapter:
                d["small_vs_construction"] = sum(r["small"] == r["label"] for r in rs) / max(1, len(rs))
        d["det_vs_frontier"] = sum(r["det"] == r["frontier"] for r in rs) / max(1, len(rs))
        d["det_vs_frontier_binary"] = sum((r["det"] == "entailed") == (r["frontier"] == "entailed") for r in rs) / max(1, len(rs))
        if args.adapter:
            d["small_vs_frontier"] = sum(r["small"] == r["frontier"] for r in rs) / max(1, len(rs))
            d["small_vs_frontier_binary"] = sum((r["small"] == "entailed") == (r["frontier"] == "entailed") for r in rs) / max(1, len(rs))
        d["confusion_det_frontier"] = Counter(f"{r['det']}->{r['frontier']}" for r in rs).most_common()
        rep[sample] = d
    rep["frontier_seconds_per_call"] = {"mean": statistics.mean(secs), "p50": statistics.median(secs),
                                        "n_calls": len(secs)} if secs else None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    with open(Path(args.out).with_suffix(".rows.jsonl"), "w") as f:
        for r in rows:
            r.pop("_step", None)
            f.write(json.dumps(r) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
