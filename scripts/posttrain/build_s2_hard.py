"""Build the S2-hard split with the deterministic S2H-IR v1 builder (posttrain/s2_hard_ir.py).

Sources are real biology protocols (real_benchmark rows in molecular_biology, cell_culture,
biochemistry_assay, other). Gold IR is rule-built; no model labels.

Split (held out by protocol family, not by item):
  test  = biochemistry_assay + cell_culture   (families never seen in S2-hard train)
  train = molecular_biology + other           (hash bucket < 9 of 10)
  val   = molecular_biology + other           (hash bucket 9)
Test items whose protocol text shares a 13-gram with the S2 SFT training prompts, or with the
S2-hard train prompts, are dropped (counts reported). Strata are assigned by deterministic text
rules and a counterfactual subset changes one quantity in the source and rebuilds the gold.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from posttrain.s2_hard_ir import PROMPT_HEADER, build_ir, dumps_ir, schema_valid_s2h  # noqa: E402

BIO = {"molecular_biology", "cell_culture", "biochemistry_assay", "other"}
TEST_FAMILIES = {"biochemistry_assay", "cell_culture"}
SYSTEM = "You are a careful lab-automation assistant. Answer with JSON only."

TACIT = re.compile(r"\b(appropriat\w*|as needed|if necessary|optional\w*|suitable|adequate\w*|gently|briefly|thoroughly|carefully|slowly|a few|some)\b", re.I)
SHORTHAND = re.compile(r"\b(overnight|on ice|ice[- ]cold|room temperature|RT|o/n)\b")
UNITVAR = re.compile(r"(\b\d+(\.\d+)?\s*(h|hr|hrs|hours?)\b[^\n]*\b\d+(\.\d+)?\s*(min|minutes?)\b|\bml\b[^\n]*(\u00b5l|\u03bcl|ul)\b|(\u00b5l|\u03bcl|ul)\b[^\n]*\bml\b|\bx\s*g\b[^\n]*\brpm\b|\brpm\b[^\n]*\bx\s*g\b|\b\d+(\.\d+)?\s*[-\u2013]\s*\d+(\.\d+)?\s*(min|h|hours?|s)\b)", re.I)
IMPLICIT = re.compile(r"\b(pellet|supernatant|mixture|suspension|lysate|eluate|flow[- ]through)\b", re.I)
DISTRACT = re.compile(r"(\bcat(alog)?\.?\s*(no|#)|\blot\b|#\d{3,}|\b\d+(\.\d+)?\s*(%|kda|bp|kb)\b|\b\d+(\.\d+)?\s*m?l\s+(tube|flask|plate|dish))", re.I)
BRANCH = re.compile(r"\b(after|before|until|once|following|prior to|meanwhile|in parallel|simultaneously)\b", re.I)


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
    clean = [re.sub(r"^\s*\d+\s*[.)]\s*", "", s.strip()) for s in steps]
    return "\n".join(f"{k}. {s}" for k, s in enumerate([c for c in clean if c], 1))


def bucket(pid: str) -> int:
    return int(hashlib.sha1(("s2hard:" + pid).encode()).hexdigest()[:8], 16) % 10


def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def strata_of(src: str, gold: list[dict]) -> list[str]:
    s = []
    if TACIT.search(src) or any(v is None for g in gold for v in g["params"].values()):
        s.append("tacit")
    if SHORTHAND.search(src):
        s.append("shorthand")
    if UNITVAR.search(src):
        s.append("unit_variety")
    verbs = [g["action"] for g in gold]
    if len(verbs) != len(set(verbs)):
        s.append("repeated_steps")
    if len(gold) > 24:
        s.append("long")
    if IMPLICIT.search(src):
        s.append("implicit_target")
    if BRANCH.search(src):
        s.append("branch_timing")
    if DISTRACT.search(src):
        s.append("distractor_numbers")
    return s or ["plain"]


CF_RULES = (
    (re.compile(r"\b(\d+)(\s*(?:min|minutes)\b)"), lambda m: str(int(m.group(1)) * 2) + m.group(2)),
    (re.compile(r"\b(\d+)(\s*(?:\u00b0|\u00ba)\s*C\b)"), lambda m: str(int(m.group(1)) + 10) + m.group(2)),
    (re.compile(r"\b(\d+)(\s*(?:\u00b5l|\u03bcl|ul)\b)", re.I), lambda m: str(int(m.group(1)) * 2) + m.group(2)),
)


def counterfactual(src: str, gold: list[dict]):
    for rx, fn in CF_RULES:
        m = rx.search(src)
        if not m:
            continue
        new_src = src[:m.start()] + fn(m) + src[m.end():]
        new_gold, _ = build_ir(new_src)
        if new_gold != gold and schema_valid_s2h(new_gold) == 1.0:
            return new_src, new_gold, m.group(0)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="/workspace/autolab_protocols_dataset/protocols.jsonl")
    ap.add_argument("--s2-train", default=str(REPO / "data" / "v0" / "tasks" / "sft_train.jsonl"))
    ap.add_argument("--out", default=str(REPO / "data" / "s2_hard"))
    ap.add_argument(
        "--rebuild-existing",
        action="store_true",
        help="Rebuild gold IR, strata, counterfactuals and summary.json in place from existing sft_{train,val,test}.jsonl source_text.",
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.rebuild_existing:
        prev_summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        rows = {}
        changed = Counter()
        for sp in ("train", "val", "test"):
            rebuilt = []
            for line in open(out / f"sft_{sp}.jsonl"):
                it = json.loads(line)
                src = it["meta"]["source_text"]
                gold, _ = build_ir(src)
                assert schema_valid_s2h(gold) == 1.0, f"schema invalid after rebuild: {it['meta']['id']}"
                new_ans = dumps_ir(gold)
                if new_ans != it["answer"]:
                    changed[sp] += 1
                it["answer"] = new_ans
                it["meta"]["n_steps"] = len(gold)
                it["meta"]["strata"] = strata_of(src, gold)
                if sp == "test":
                    cf = counterfactual(src, gold)
                    if cf:
                        it["meta"]["counterfactual"] = {"source_text": cf[0], "answer": dumps_ir(cf[1]), "changed": cf[2]}
                    else:
                        it["meta"].pop("counterfactual", None)
                rebuilt.append(it)
            rows[sp] = rebuilt
        for sp, rs in rows.items():
            with open(out / f"sft_{sp}.jsonl", "w") as f:
                for it in rs:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
        test = rows["test"]
        summ = {
            "stats": prev_summ.get("stats", {}),
            "counts": {k: len(v) for k, v in rows.items()},
            "test_families": dict(Counter(it["meta"]["family"] for it in test)),
            "train_families": dict(Counter(it["meta"]["family"] for it in rows["train"])),
            "test_strata": dict(Counter(s for it in test for s in it["meta"]["strata"])),
            "test_counterfactual_pairs": sum(1 for it in test if "counterfactual" in it["meta"]),
            "test_gold_steps": {
                "mean": sum(it["meta"]["n_steps"] for it in test) / max(1, len(test)),
                "max": max((it["meta"]["n_steps"] for it in test), default=0),
                "gt24": sum(1 for it in test if it["meta"]["n_steps"] > 24),
            },
            "test_overlap13_s2train_remaining": sum(1 for it in test if it["meta"]["overlap13_s2train"]),
        }
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps({"rebuilt_changed_items": dict(changed), "summary": summ}, indent=1))
        return

    s2_ng: set = set()
    for line in open(args.s2_train):
        r = json.loads(line)
        if r.get("task") == "protocol2actions":
            s2_ng |= ngrams(next(m["content"] for m in r["prompt"] if m["role"] == "user").split("\n\n", 1)[-1])

    stats = Counter()
    cand = []
    seen = set()
    for line in open(args.protocols):
        r = json.loads(line)
        if r.get("domain") not in BIO or r.get("origin_type") != "real_benchmark":
            continue
        stats["bio_real"] += 1
        src = source_text(steps_text(r["steps"]))
        h = hashlib.sha1(src.encode()).hexdigest()
        if h in seen:
            stats["dup_source"] += 1
            continue
        seen.add(h)
        gold, _ = build_ir(src)
        if len(gold) < 2:
            stats["lt2_gold_steps"] += 1
            continue
        if schema_valid_s2h(gold) == 0.0:
            stats["gold_schema_invalid"] += 1
            continue
        cand.append((r["protocol_id"], r["domain"], src, gold))

    train_ng: set = set()
    for pid, fam, src, gold in cand:
        if fam not in TEST_FAMILIES and bucket(pid) < 9:
            train_ng |= ngrams(src)

    rows = {"train": [], "val": [], "test": []}
    for pid, fam, src, gold in cand:
        if fam in TEST_FAMILIES:
            sp = "test"
        else:
            sp = "train" if bucket(pid) < 9 else "val"
        ov_s2 = bool(ngrams(src) & s2_ng)
        ov_tr = sp == "test" and bool(ngrams(src) & train_ng)
        if sp == "test" and (ov_s2 or ov_tr):
            stats["test_dropped_overlap_s2train" if ov_s2 else "test_dropped_overlap_s2hard_train"] += 1
            continue
        item = {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT_HEADER + "\n\n" + src}],
                "answer": dumps_ir(gold), "task": "protocol2actions_s2hard", "split": sp,
                "meta": {"id": pid, "family": fam, "source_text": src, "n_steps": len(gold),
                         "strata": strata_of(src, gold), "overlap13_s2train": ov_s2}}
        if sp == "test":
            cf = counterfactual(src, gold)
            if cf:
                item["meta"]["counterfactual"] = {"source_text": cf[0], "answer": dumps_ir(cf[1]), "changed": cf[2]}
        rows[sp].append(item)

    for sp, rs in rows.items():
        with open(out / f"sft_{sp}.jsonl", "w") as f:
            for it in rs:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    test = rows["test"]
    summ = {"stats": dict(stats), "counts": {k: len(v) for k, v in rows.items()},
            "test_families": dict(Counter(it["meta"]["family"] for it in test)),
            "train_families": dict(Counter(it["meta"]["family"] for it in rows["train"])),
            "test_strata": dict(Counter(s for it in test for s in it["meta"]["strata"])),
            "test_counterfactual_pairs": sum(1 for it in test if "counterfactual" in it["meta"]),
            "test_gold_steps": {"mean": sum(it["meta"]["n_steps"] for it in test) / max(1, len(test)),
                                "max": max((it["meta"]["n_steps"] for it in test), default=0),
                                "gt24": sum(1 for it in test if it["meta"]["n_steps"] > 24)},
            "test_overlap13_s2train_remaining": sum(1 for it in test if it["meta"]["overlap13_s2train"])}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
