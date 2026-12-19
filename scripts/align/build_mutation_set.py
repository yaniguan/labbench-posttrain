"""Build (source, IR, mutation, label) records from real protocols.

Input: a protocols.jsonl with protocol_id, domain, origin_type and steps (a
list or the repr of a list). Real bio protocols are the real_benchmark rows in
molecular_biology, cell_culture, biochemistry_assay and other. Clean IRs come
from the deterministic builder; negatives come from the mutation operators.
Splits are by protocol id hash (80/10/10), so no protocol crosses splits.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="/workspace/autolab_protocols_dataset/protocols.jsonl")
    ap.add_argument("--out", default="/workspace/protocol_align/data")
    ap.add_argument("--domains", default="bio", choices=["bio", "chem", "all"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(args.protocols)]
    sel = []
    for r in rows:
        if r.get("origin_type") != "real_benchmark":
            continue
        if args.domains == "bio" and r["domain"] not in BIO:
            continue
        if args.domains == "chem" and r["domain"] != "chemistry_synthesis":
            continue
        sel.append(r)
    files = {s: open(out / f"ir_{args.domains}_{s}.jsonl", "w") for s in ("train", "val", "test")}
    pfiles = {s: open(out / f"pairs_{args.domains}_{s}.jsonl", "w") for s in ("train", "val", "test")}
    counts: Counter = Counter()
    pcounts: Counter = Counter()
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
            pfiles[sp].write(json.dumps({"protocol_id": pid, "source": src[st.src[0]:st.src[1]],
                                         "ir": render_step(st, 0, [h for h in ir.holes if h.step == k]),
                                         "label": "entailed", "mutation": "clean"}) + "\n")
            pcounts[(sp, "entailed")] += 1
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
                pfiles[sp].write(json.dumps({"protocol_id": pid, "source": src[gold.src[0]:gold.src[1]],
                                             "ir": render_step(mut_step, 0, holes) if mut_step else "(none)",
                                             "label": m.expected, "mutation": kind}) + "\n")
                pcounts[(sp, m.expected)] += 1
    for f in list(files.values()) + list(pfiles.values()):
        f.close()
    summary = {"selected_protocols": len(sel), "used_protocols": n_used,
               "ir_records": {"|".join(map(str, k)) if isinstance(k, tuple) else k: v for k, v in sorted(counts.items(), key=str)},
               "pair_records": {"|".join(k): v for k, v in sorted(pcounts.items())}}
    (out / f"summary_{args.domains}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"selected": len(sel), "used": n_used,
                      "pairs": sum(pcounts.values()), "ir_records": sum(v for k, v in counts.items()
                                                                       if isinstance(k, tuple) and len(k) == 2)}))


if __name__ == "__main__":
    main()
