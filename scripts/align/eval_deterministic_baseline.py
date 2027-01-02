"""Reproducible CPU evaluation of the tier-1 deterministic alignment baseline (#100).

Evaluates `evaluate_deterministic_pairs` on the identical sampling scheme used by
`scripts/align/train_verifier.py` (`load_pairs(path, per_label=..., seed=seed+1)`),
and optionally builds deduplicated bio pairs directly from committed `data/s2_hard/`
protocols when external `pairs_bio_test.jsonl` is unavailable locally.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from labpt.align import evaluate_deterministic_pairs  # noqa: E402
from scripts.align.build_mutation_set import _load_s2_hard_protocols, build_dataset  # noqa: E402
from scripts.align.train_verifier import load_pairs  # noqa: E402


def score_pairs_by_seed(
    pairs_path: Path,
    *,
    seeds: list[int],
    per_label: int = 500,
) -> dict:
    by_seed = {}
    for s in seeds:
        sample = load_pairs(str(pairs_path), per_label=per_label, seed=s + 1)
        by_seed[str(s)] = {
            "sample_seed": s + 1,
            "deterministic_legacy_no_holes": evaluate_deterministic_pairs(sample, include_holes=False),
            "deterministic_with_holes": evaluate_deterministic_pairs(sample, include_holes=True),
        }
    return by_seed


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default="", help="Path to pairs_bio_{val,test}.jsonl")
    ap.add_argument("--from-s2-hard-dir", default="", help="Build bio pairs on CPU from data/s2_hard if --pairs is omitted")
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--per-label", type=int, default=500)
    ap.add_argument("--out", default="results/align/deterministic_tier1_baseline.json")
    args = ap.parse_args(argv)

    dedup_summary = None
    source_desc = args.pairs
    if args.pairs:
        pairs_path = Path(args.pairs)
        by_seed = score_pairs_by_seed(pairs_path, seeds=args.seeds, per_label=args.per_label)
    elif args.from_s2_hard_dir:
        source_desc = f"s2_hard_rebuilt:{args.from_s2_hard_dir}:{args.split}"
        with tempfile.TemporaryDirectory() as td:
            rows = _load_s2_hard_protocols(Path(args.from_s2_hard_dir))
            summary = build_dataset(rows, Path(td), domains="bio")
            dedup_summary = {
                "selected_protocols": summary["selected_protocols"],
                "used_protocols": summary["used_protocols"],
                "pair_records": summary["pair_records"],
                "cross_split_exact_pair_dedup": summary["cross_split_exact_pair_dedup"],
            }
            pairs_path = Path(td) / f"pairs_bio_{args.split}.jsonl"
            by_seed = score_pairs_by_seed(pairs_path, seeds=args.seeds, per_label=args.per_label)
    else:
        raise SystemExit("Pass either --pairs or --from-s2-hard-dir")

    report = {
        "source": source_desc,
        "per_label": args.per_label,
        "seeds": args.seeds,
        "build_summary": dedup_summary,
        "by_seed": by_seed,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
