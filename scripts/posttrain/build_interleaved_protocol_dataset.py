"""Build a density-filtered, interleaved, cu_seqlens-packed protocol training corpus.

Example:
    python scripts/posttrain/build_interleaved_protocol_dataset.py \
        --protocols data/protocols.jsonl --out-dir runs/protocol_corpus \
        --tokenizer Qwen/Qwen3-1.7B --max-seq-len 4096 --group-size 3 --deck-slots 6

Input JSONL rows need ``steps`` (list of strings / step dicts) or ``text``; ``protocol_id``
or ``id`` is used as the document key. ``--tokenizer hash`` uses a deterministic
tokenizer-free encoder for dry runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posttrain.protocol_trajectory_dataset import build_training_corpus, hashing_encoder, hf_encoder, write_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--protocols", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default="hash")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--group-size", type=int, default=3)
    ap.add_argument("--deck-slots", type=int, default=6)
    ap.add_argument("--max-trajectories", type=int, default=None)
    ap.add_argument("--min-density-score", type=float, default=40.0)
    ap.add_argument("--drop-flags", default="filler_heavy", help="comma-separated density flags to drop")
    ap.add_argument("--grouping", choices=("duration_balanced", "random"), default="duration_balanced")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rows = []
    with open(a.protocols, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if a.limit and len(rows) >= a.limit:
                break
    if a.tokenizer == "hash":
        enc, pad = hashing_encoder(), 0
    else:
        enc, pad = hf_encoder(a.tokenizer)
    corpus = build_training_corpus(
        rows, encoder=enc, pad_token_id=pad, max_seq_len=a.max_seq_len, group_size=a.group_size,
        deck_slots=a.deck_slots, max_trajectories=a.max_trajectories, min_density_score=a.min_density_score,
        drop_flags=tuple(x for x in a.drop_flags.split(",") if x), seed=a.seed, grouping=a.grouping,
    )
    paths = write_corpus(corpus, a.out_dir)
    print(json.dumps({"report": corpus["report"], "paths": paths}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
