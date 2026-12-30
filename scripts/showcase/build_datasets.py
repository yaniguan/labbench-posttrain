"""Build the showcase datasets: data/showcase/<skill>/<split>.jsonl plus manifest.json.

Every row holds the generator item, the zero-shot chat ``messages``, and the
SFT ``reference`` completion (oracle for skills 1-2; teacher for skill 3 when it
strict-passes or scores >= 0.85, else oracle; ``reference_source`` records which).
Each row passes the public-prompt check before it is written.

    PYTHONPATH=.:src python scripts/showcase/build_datasets.py                 # full defaults
    PYTHONPATH=.:src python scripts/showcase/build_datasets.py --scale 0.05    # small build
    PYTHONPATH=.:src python scripts/showcase/build_datasets.py --skills design --sizes train_sft=3000
    PYTHONPATH=.:src python scripts/showcase/build_datasets.py --dedupe-only --skills protocol recovery

After the build, rows whose leakage keys (datasets.LEAKAGE_KEYS) collide with an earlier
split in the order dev, test_id, test_ood, train_sft, train_grpo are dropped, so train
rows never shadow eval rows; the manifest records how many.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from labpt.showcase.common.budget import approx_token_count
from labpt.showcase.datasets import (
    DEFAULT_SIZES,
    LEAKAGE_KEYS,
    SKILLS,
    SPLITS,
    build_row,
    leakage_key,
    read_jsonl,
    sha256_file,
    split_path,
    write_jsonl,
)



def _work(task: tuple[str, str, int]) -> dict:
    skill, split, index = task
    return build_row(skill, split, index)


def _pct(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {"p50": float(np.percentile(arr, 50)), "p99": float(np.percentile(arr, 99)), "max": float(arr.max())}


def parse_sizes(args: argparse.Namespace) -> dict[str, int]:
    sizes = {s: max(1, int(round(n * args.scale))) for s, n in DEFAULT_SIZES.items()}
    for spec in args.sizes or []:
        key, _, val = spec.partition("=")
        if key not in SPLITS or not val:
            raise SystemExit(f"bad --sizes entry {spec!r}; use split=N with split in {SPLITS}")
        sizes[key] = int(val)
    return sizes


def build(data_dir: Path, skills: list[str], splits: list[str], sizes: dict[str, int], workers: int, chunksize: int) -> dict:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"skills": {}}
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for skill in skills:
            entry = manifest["skills"].setdefault(skill, {})
            for split in splits:
                n = sizes[split]
                t0 = time.time()
                tasks = [(skill, split, i) for i in range(n)]
                rows = []
                for k, row in enumerate(pool.imap(_work, tasks, chunksize=chunksize), 1):
                    rows.append(row)
                    if k % max(1, n // 5) == 0:
                        print(f"  {skill}/{split}: {k}/{n} ({time.time() - t0:.0f}s)", flush=True)
                path = split_path(data_dir, skill, split)
                write_jsonl(path, rows)
                dt = time.time() - t0
                prompt_tok = [approx_token_count("\n".join(m["content"] for m in r["messages"])) for r in rows]
                ref_tok = [approx_token_count(r["reference"]) for r in rows]
                entry[split] = {
                    "n": len(rows),
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "generation_s": round(dt, 2),
                    "workers": workers,
                    "reference_source": dict(Counter(r["reference_source"] for r in rows)),
                    "reference_strict_rate": float(np.mean([r["reference_check"]["strict_pass"] for r in rows])),
                    "reference_mean_total": float(np.mean([r["reference_check"]["total"] for r in rows])),
                    "prompt_chars": _pct([sum(len(m["content"]) for m in r["messages"]) for r in rows]),
                    "prompt_tokens_approx": _pct(prompt_tok),
                    "reference_tokens_approx": _pct(ref_tok),
                }
                print(f"{skill}/{split}: {len(rows)} rows in {dt:.1f}s -> {path}", flush=True)
                manifest["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


DEDUPE_ORDER = ("dev", "test_id", "test_ood", "train_sft", "train_grpo")


def dedupe_splits(data_dir: Path, skills: list[str]) -> dict:
    """Make the leakage keys (``LEAKAGE_KEYS``: prompt hash and scenario signature) disjoint across splits.

    Splits are visited in ``DEDUPE_ORDER``; each drops the rows whose keys already occur in an earlier
    split, so eval splits win over train splits and dev / test_id win over test_ood. The manifest
    records the removed counts per split.
    """
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"skills": {}}
    for skill in skills:
        paths = {s: split_path(data_dir, skill, s) for s in SPLITS}
        if not all(p.exists() for p in paths.values()):
            print(f"{skill}: skip dedupe, missing splits", flush=True)
            continue
        seen: dict[str, set[str]] = {k: set() for k in LEAKAGE_KEYS[skill]}
        entry = manifest["skills"].setdefault(skill, {})
        for split in DEDUPE_ORDER:
            rows = read_jsonl(paths[split])
            keep = []
            for r in rows:
                keys = {k: leakage_key(r, k) for k in seen}
                if not any(v in seen[k] for k, v in keys.items()):
                    keep.append(r)
                    for k, v in keys.items():
                        seen[k].add(v)
            removed = len(rows) - len(keep)
            if removed:
                write_jsonl(paths[split], keep)
            e = entry.setdefault(split, {})
            e["n"] = len(keep)
            e["dedupe_removed"] = int(e.get("dedupe_removed", 0)) + removed
            e["sha256"] = sha256_file(paths[split])
            e["bytes"] = paths[split].stat().st_size
            print(f"{skill}/{split}: removed {removed} rows that collide with an earlier split; {len(keep)} kept", flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every default split size")
    ap.add_argument("--sizes", nargs="*", help="per-split overrides, e.g. train_sft=3000 dev=200")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--chunksize", type=int, default=8)
    ap.add_argument("--dedupe-only", action="store_true", help="only make prompt hashes and scenario signatures disjoint across splits")
    ap.add_argument("--no-dedupe", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    if not args.dedupe_only:
        sizes = parse_sizes(args)
        print(f"sizes: {sizes}", flush=True)
        build(Path(args.out), args.skills, args.splits, sizes, args.workers, args.chunksize)
    if not args.no_dedupe:
        dedupe_splits(Path(args.out), args.skills)
    print(f"done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
