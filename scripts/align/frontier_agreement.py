"""Frontier-model labels on a sample of pairs, and agreement with the other layers.

Two samples from the held-out split:
  mutation: balanced pairs from the mutation set (labels known by construction);
  parser:   real pairs where the IR step comes from an independent builder
            (labpt.protocol_parser.parse_procedure), matched to source steps by
            the alignment checker. These have no construction label.
For each pair it records the deterministic verdict, the small verifier verdict
(if an adapter is given) and the frontier verdict, then reports agreement,
per-label confusion, coverage, failure reasons, and cost (seconds per call).

Safeguards (#101):
  - Never silently drop failed calls to emit fake ratios on tiny n: any frontier
    ratio computed on fewer than --min-scored pairs (default 30) is written as null.
  - Record per-tier n_attempted, n (scored), frontier_failed, coverage,
    failure_rate, failure_reasons, Wilson 95% CIs, and status.
  - Fail non-zero when any tier exceeds --max-failure-rate (default 0.20) or falls
    below --min-scored, unless --allow-high-failure-rate is explicitly passed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from labpt.align import adjudicate, align, deterministic_pair_label, from_actions
from labpt.align.adjudicate import classify_failure_reason
from labpt.align.ir import render_step
from labpt.align.small_verifier import LABELS
from labpt.protocol_parser import parse_procedure

DEFAULT_MIN_SCORED = 30
DEFAULT_MAX_FAILURE_RATE = 0.20


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Optional[list[float]]:
    """Two-sided Wilson 95% confidence interval for k/n, or None when n == 0."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def parser_pairs(ir_path: str, n: int, seed: int) -> list[dict]:
    recs = [json.loads(line) for line in open(ir_path, encoding="utf-8")]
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
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rng = random.Random(seed)
    out = []
    for lab in LABELS:
        rs = [r for r in rows if r["label"] == lab]
        rng.shuffle(rs)
        out.extend(rs[: n // 4])
    return out


def det_label(r: dict) -> str:
    return deterministic_pair_label(r, include_holes=False)


def summarize_frontier_audit(
    rows: list[dict],
    *,
    has_adapter: bool = False,
    min_scored: int = DEFAULT_MIN_SCORED,
    max_failure_rate: float = DEFAULT_MAX_FAILURE_RATE,
    secs: Optional[list[float]] = None,
) -> dict:
    """Summarize frontier audit results with strict coverage & min_scored guards (#101)."""
    rep: dict = {
        "min_scored": min_scored,
        "max_failure_rate": max_failure_rate,
    }
    failing_tiers: list[str] = []
    for sample in ("mutation", "parser"):
        tier_rows = [r for r in rows if (r.get("mutation") == "parser") == (sample == "parser")]
        rs = [r for r in tier_rows if r.get("frontier") in LABELS]
        failed = [r for r in tier_rows if r.get("frontier") not in LABELS]
        n_attempted = len(tier_rows)
        n_scored = len(rs)
        n_failed = len(failed)
        coverage = n_scored / n_attempted if n_attempted else 0.0
        failure_rate = n_failed / n_attempted if n_attempted else 0.0
        reasons = Counter(
            r.get("frontier_failure_reason") or classify_failure_reason(r.get("frontier_reason", ""))
            for r in failed
        )
        enough = n_scored >= min_scored
        rate_ok = (n_attempted > 0) and (failure_rate <= max_failure_rate)
        tier_ok = enough and rate_ok
        if n_attempted > 0 and not tier_ok:
            failing_tiers.append(sample)

        def _ratio(k: int) -> Optional[float]:
            return (k / n_scored) if enough else None

        def _ci(k: int) -> Optional[list[float]]:
            return wilson_ci(k, n_scored) if enough else None

        d: dict = {
            "n_attempted": n_attempted,
            "n": n_scored,
            "frontier_failed": n_failed,
            "coverage": round(coverage, 4),
            "failure_rate": round(failure_rate, 4),
            "failure_reasons": dict(sorted(reasons.items())),
            "status": "ok" if tier_ok else "insufficient_coverage",
        }
        if sample == "mutation":
            k_fc = sum(1 for r in rs if r["frontier"] == r["label"])
            k_dc = sum(1 for r in rs if r["det"] == r["label"])
            d["frontier_vs_construction"] = _ratio(k_fc)
            d["frontier_vs_construction_ci95"] = _ci(k_fc)
            d["det_vs_construction"] = _ratio(k_dc)
            d["det_vs_construction_all_attempted"] = (
                sum(1 for r in tier_rows if r["det"] == r["label"]) / n_attempted if n_attempted else None
            )
            if has_adapter:
                k_sc = sum(1 for r in rs if r.get("small") == r["label"])
                d["small_vs_construction"] = _ratio(k_sc)
        k_df = sum(1 for r in rs if r["det"] == r["frontier"])
        k_dfb = sum(1 for r in rs if (r["det"] == "entailed") == (r["frontier"] == "entailed"))
        d["det_vs_frontier"] = _ratio(k_df)
        d["det_vs_frontier_ci95"] = _ci(k_df)
        d["det_vs_frontier_binary"] = _ratio(k_dfb)
        d["det_vs_frontier_binary_ci95"] = _ci(k_dfb)
        if has_adapter:
            k_sf = sum(1 for r in rs if r.get("small") == r["frontier"])
            k_sfb = sum(1 for r in rs if (r.get("small") == "entailed") == (r["frontier"] == "entailed"))
            d["small_vs_frontier"] = _ratio(k_sf)
            d["small_vs_frontier_binary"] = _ratio(k_sfb)
        d["confusion_det_frontier"] = Counter(f"{r['det']}->{r['frontier']}" for r in rs).most_common()
        rep[sample] = d

    rep["audit_status"] = "ok" if not failing_tiers else "insufficient_coverage"
    rep["failing_tiers"] = failing_tiers
    rep["frontier_seconds_per_call"] = (
        {"mean": statistics.mean(secs), "p50": statistics.median(secs), "n_calls": len(secs)} if secs else None
    )
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="/workspace/protocol_align/data/pairs_bio_test.jsonl")
    ap.add_argument("--ir", default="/workspace/protocol_align/data/ir_bio_test.jsonl")
    ap.add_argument("--n-mutation", type=int, default=100)
    ap.add_argument("--n-parser", type=int, default=100)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=2, help="Retries for transient frontier call failures")
    ap.add_argument("--min-scored", type=int, default=DEFAULT_MIN_SCORED,
                    help="Minimum scored pairs required before emitting ratios (otherwise null)")
    ap.add_argument("--max-failure-rate", type=float, default=DEFAULT_MAX_FAILURE_RATE,
                    help="Fail non-zero if any tier exceeds this failure rate")
    ap.add_argument("--allow-high-failure-rate", action="store_true",
                    help="Write report and exit 0 even when coverage/failure thresholds fail")
    ap.add_argument("--cache", default="/workspace/protocol_align/frontier_cache")
    ap.add_argument("--out", default="/workspace/protocol_align/results/frontier_agreement.json")
    args = ap.parse_args(argv)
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
        return adjudicate([(r["source"], r["ir"])], cache_dir=args.cache, retries=args.retries)[0]

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, rows))
    secs = []
    for r, a in zip(rows, res):
        r["frontier"] = a.label
        r["frontier_reason"] = a.reason
        r["frontier_failure_reason"] = a.failure_reason
        if not a.cached:
            secs.append(a.seconds)

    rep = summarize_frontier_audit(
        rows,
        has_adapter=bool(args.adapter),
        min_scored=args.min_scored,
        max_failure_rate=args.max_failure_rate,
        secs=secs,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    with open(Path(args.out).with_suffix(".rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            r.pop("_step", None)
            f.write(json.dumps(r) + "\n")
    print(json.dumps(rep, indent=1))
    if rep["audit_status"] != "ok" and not args.allow_high_failure_rate:
        raise SystemExit(
            f"Frontier audit failed coverage/failure-rate guard on tiers {rep['failing_tiers']} "
            f"(min_scored={args.min_scored}, max_failure_rate={args.max_failure_rate})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
