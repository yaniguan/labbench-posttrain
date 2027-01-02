"""Build (source, IR, mutation, label) records from real protocols.

Input: a protocols.jsonl with protocol_id, domain, origin_type and steps (a
list or the repr of a list), or --from-s2-hard-dir pointing at data/s2_hard.
Real bio protocols are the real_benchmark rows in molecular_biology,
cell_culture, biochemistry_assay and other. Clean IRs come from the
deterministic builder; negatives come from the mutation operators.
Splits are by protocol id hash (80/10/10), so no protocol crosses splits, and
exact (source, ir) pairs are deduplicated across splits (train > val > test)
with dropped counts recorded in summary_<domains>.json (#100).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

from labpt.align import build_ir
from labpt.align.ir import render_step
from labpt.align.mutations import MUTATION_TYPES, mutate

BIO = {"molecular_biology", "cell_culture", "biochemistry_assay", "other"}
PAIR_LEVEL = {"unit_swap", "scale_amount", "wrong_target", "relabel_resource", "invent_number", "drop_hole"}


def steps_text(raw) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    try:
        v = ast.literal_eval(raw)
        if isinstance(v, list):
            return [str(x) for x in v]
    except (ValueError, SyntaxError):
        pass
    return [str(raw)]


def source_text(steps: list[str]) -> str:
    out = []
    for k, s in enumerate(steps, 1):
        s = s.strip()
        if not s[:3].rstrip(".").isdigit():
            s = f"{k}. {s}"
        out.append(s)
    return "\n".join(out)


def split_of(pid: str) -> str:
    h = int(hashlib.sha1(pid.encode()).hexdigest()[:8], 16) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")


def deduplicate_cross_split_pairs(
    pair_rows: dict[str, list[dict]],
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Remove exact (source, ir) pairs from val/test that appear in earlier splits (train > val > test)."""
    train_rows = list(pair_rows.get("train", []))
    train_keys = {(r["source"], r["ir"]) for r in train_rows}

    val_kept: list[dict] = []
    dropped_val_in_train = 0
    for r in pair_rows.get("val", []):
        if (r["source"], r["ir"]) in train_keys:
            dropped_val_in_train += 1
        else:
            val_kept.append(r)
    val_keys = {(r["source"], r["ir"]) for r in val_kept}

    test_kept: list[dict] = []
    dropped_test_in_train = 0
    dropped_test_in_val = 0
    for r in pair_rows.get("test", []):
        key = (r["source"], r["ir"])
        if key in train_keys:
            dropped_test_in_train += 1
        elif key in val_keys:
            dropped_test_in_val += 1
        else:
            test_kept.append(r)
    test_keys = {(r["source"], r["ir"]) for r in test_kept}

    remaining = len(train_keys & val_keys) + len(train_keys & test_keys) + len(val_keys & test_keys)
    assert remaining == 0, f"cross-split duplicates remain after dedup: {remaining}"
    stats = {
        "dropped_val_in_train": dropped_val_in_train,
        "dropped_test_in_train": dropped_test_in_train,
        "dropped_test_in_val": dropped_test_in_val,
        "dropped_total": dropped_val_in_train + dropped_test_in_train + dropped_test_in_val,
        "remaining_cross_split_duplicates": remaining,
    }
    return {"train": train_rows, "val": val_kept, "test": test_kept}, stats


def _load_s2_hard_protocols(s2_hard_dir: Path) -> list[dict]:
    """Load real biology protocols from committed data/s2_hard/sft_{train,val,test}.jsonl."""
    rows = []
    seen = set()
    for sp in ("train", "val", "test"):
        p = s2_hard_dir / f"sft_{sp}.jsonl"
        if not p.is_file():
            continue
        for line in open(p, encoding="utf-8"):
            it = json.loads(line)
            meta = it["meta"]
            pid = meta["id"]
            if pid in seen:
                continue
            seen.add(pid)
            rows.append({
                "protocol_id": pid,
                "domain": meta["family"],
                "origin_type": "real_benchmark",
                "steps": meta["source_text"].splitlines(),
            })
    return rows


def build_dataset(sel: list[dict], out: Path, domains: str = "bio") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"ir_{domains}_{s}.jsonl", "w", encoding="utf-8") for s in ("train", "val", "test")}
    raw_pairs: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    counts: Counter = Counter()
    n_used = 0
    for r in sel:
        pid = r["protocol_id"]
        src = source_text(steps_text(r["steps"]))
        ir = build_ir(src)
        if len(ir.steps) < 2:
            counts["skipped_lt2_steps"] += 1
            continue
        n_used += 1
        sp = split_of(pid)
        base = {"protocol_id": pid, "domain": r["domain"], "split": sp, "source": src}
        files[sp].write(json.dumps({**base, "mutation": "clean", "expected": "entailed", "step": None,
                                    "ir": ir.to_dict()}) + "\n")
        counts[(sp, "clean")] += 1
        for k, st in enumerate(ir.steps):
            if st.src is None:
                continue
            raw_pairs[sp].append({
                "protocol_id": pid,
                "source": src[st.src[0]:st.src[1]],
                "ir": render_step(st, 0, [h for h in ir.holes if h.step == k]),
                "label": "entailed",
                "mutation": "clean",
            })
        seed = int(hashlib.sha1(pid.encode()).hexdigest()[:6], 16)
        for kind in MUTATION_TYPES:
            m = mutate(ir, kind, seed)
            if m is None:
                counts[(sp, kind, "n/a")] += 1
                continue
            files[sp].write(json.dumps({**base, "mutation": kind, "expected": m.expected, "step": m.step,
                                        "note": m.note, "ir": m.ir.to_dict()}) + "\n")
            counts[(sp, kind)] += 1
            if kind in PAIR_LEVEL and m.step is not None and m.step < len(ir.steps):
                gold = ir.steps[m.step]
                if gold.src is None:
                    continue
                mut_step = m.ir.steps[m.step] if m.step < len(m.ir.steps) else None
                holes = [h for h in m.ir.holes if h.step == m.step]
                raw_pairs[sp].append({
                    "protocol_id": pid,
                    "source": src[gold.src[0]:gold.src[1]],
                    "ir": render_step(mut_step, 0, holes) if mut_step else "(none)",
                    "label": m.expected,
                    "mutation": kind,
                })
    for f in files.values():
        f.close()

    dedup_pairs, dedup_stats = deduplicate_cross_split_pairs(raw_pairs)
    pcounts: Counter = Counter()
    for sp in ("train", "val", "test"):
        with open(out / f"pairs_{domains}_{sp}.jsonl", "w", encoding="utf-8") as pf:
            for row in dedup_pairs[sp]:
                pf.write(json.dumps(row) + "\n")
                pcounts[(sp, row["label"])] += 1

    summary = {
        "selected_protocols": len(sel),
        "used_protocols": n_used,
        "ir_records": {"|".join(map(str, k)) if isinstance(k, tuple) else k: v for k, v in sorted(counts.items(), key=str)},
        "pair_records": {"|".join(k): v for k, v in sorted(pcounts.items())},
        "cross_split_exact_pair_dedup": dedup_stats,
    }
    (out / f"summary_{domains}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="/workspace/autolab_protocols_dataset/protocols.jsonl")
    ap.add_argument("--from-s2-hard-dir", default="", help="Optional: build from committed data/s2_hard/*.jsonl instead of --protocols")
    ap.add_argument("--out", default="/workspace/protocol_align/data")
    ap.add_argument("--domains", default="bio", choices=["bio", "chem", "all"])
    args = ap.parse_args(argv)
    if args.from_s2_hard_dir:
        rows = _load_s2_hard_protocols(Path(args.from_s2_hard_dir))
    else:
        rows = [json.loads(line) for line in open(args.protocols, encoding="utf-8")]
    sel = []
    for r in rows:
        if r.get("origin_type") != "real_benchmark":
            continue
        if args.domains == "bio" and r["domain"] not in BIO:
            continue
        if args.domains == "chem" and r["domain"] != "chemistry_synthesis":
            continue
        sel.append(r)
    summary = build_dataset(sel, Path(args.out), domains=args.domains)
    print(json.dumps({
        "selected": summary["selected_protocols"],
        "used": summary["used_protocols"],
        "pairs": sum(summary["pair_records"].values()),
        "cross_split_exact_pair_dedup": summary["cross_split_exact_pair_dedup"],
    }, indent=1))


if __name__ == "__main__":
    main()
