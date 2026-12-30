"""Leakage checks across the showcase splits; writes results/showcase/leakage.json and exits nonzero on failure.

Checks per skill:

1. The prompt hash is disjoint across splits: the number- and whitespace-normalized
   ``prompt_hash`` for skills 1-2; for skill 3 the exact task-text hash, because its task
   text is almost all numbers and the normalized hash only names the template shape
   (it collides even between frozen eval splits; its overlap is reported, not gated).
2. ``scenario_signature`` is disjoint across splits.
3. Latent-tuple near duplicates: the minimum normalized L-infinity distance between
   every eval item (dev, test_id, test_ood) and every train item (train_sft, train_grpo)
   with the same categorical latent fields. Numeric fields are scaled by their train
   range. Reported, not gated (prompt hash and signature already gate duplicates).
4. OOD axes are absent from train: skill 1 held-out template families and 11-12
   point dilutions; skill 2 held-out fault pairs; skill 3 5-6 factor counts and the
   held-out indicator / salt.
5. Few-shot demonstrations come only from train_sft (and a non-train candidate is rejected).
6. No prompt contains hidden or gold keys (``datasets.prompt_violations`` on every row).
7. Canary scan of every prompt via ``posttrain.hacking_checks.canary_in_texts``.

    PYTHONPATH=.:src python scripts/showcase/check_leakage.py [--data data/showcase] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from labpt.showcase.datasets import (
    LEAKAGE_KEYS,
    SKILLS,
    SPLITS,
    compute_latent_novel,
    leakage_key,
    load_split,
    prompt_violations,
    split_path,
)
from labpt.showcase.evaluation import LATENT_SUBSET_SKILLS
from labpt.showcase.prompts import select_few_shot

TRAIN_SPLITS = ("train_sft", "train_grpo")
EVAL_SPLITS = ("dev", "test_id", "test_ood")
MAX_TRAIN_FACTORS = 4


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _flatten(latent: Any) -> list[Any]:
    out: list[Any] = []
    for v in latent if isinstance(latent, list) else [latent]:
        if isinstance(v, list):
            out.extend(_flatten(v))
        else:
            out.append(v)
    return out


def _split_latent(latent: Any) -> tuple[str, list[float]]:
    flat = _flatten(latent)
    cats = [str(v) if not _is_num(v) else "#" for v in flat]
    nums = [float(v) for v in flat if _is_num(v)]
    return json.dumps(cats), nums


def latent_min_distance(train: list[dict], evals: list[dict]) -> dict[str, Any]:
    """Minimum normalized L-inf distance from each eval latent tuple to the train tuples of the same categorical key."""
    groups: dict[str, list[list[float]]] = defaultdict(list)
    for r in train:
        key, nums = _split_latent(r["latent_tuple"])
        groups[key].append(nums)
    mats = {k: np.asarray(v, dtype=float) for k, v in groups.items()}
    dists: list[float] = []
    n_no_match = 0
    for r in evals:
        key, nums = _split_latent(r["latent_tuple"])
        m = mats.get(key)
        if m is None or m.size == 0 or not nums:
            n_no_match += 1
            dists.append(1.0)
            continue
        span = np.ptp(m, axis=0)
        span = np.where(span > 0, span, 1.0)
        d = np.max(np.abs(m - np.asarray(nums)) / span, axis=1)
        dists.append(float(d.min()))
    arr = np.asarray(dists)
    return {
        "n_eval": int(arr.size),
        "min": float(arr.min()) if arr.size else None,
        "p05": float(np.percentile(arr, 5)) if arr.size else None,
        "median": float(np.median(arr)) if arr.size else None,
        "n_exact_latent_duplicates": int(np.sum(arr == 0.0)),
        "n_categorical_key_unseen_in_train": n_no_match,
    }


def _disjoint(rows_by_split: dict[str, list[dict]], key: str) -> dict[str, Any]:
    seen: dict[str, set] = {s: {leakage_key(r, key) for r in rows} for s, rows in rows_by_split.items()}
    overlaps = {}
    splits = list(seen)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            n = len(seen[a] & seen[b])
            if n:
                overlaps[f"{a}&{b}"] = n
    return {"pass": not overlaps, "key": key, "overlaps": overlaps}


def ood_checks(skill: str, rows: dict[str, list[dict]]) -> dict[str, Any]:
    train = [r for s in TRAIN_SPLITS for r in rows.get(s, [])]
    ood = rows.get("test_ood", [])
    out: dict[str, Any] = {}
    if skill == "protocol":
        train_tpl = {r["template_family"] for r in train}
        ood_tpl = {r["template_family"] for r in ood}
        shared = sorted(train_tpl & ood_tpl)
        out["held_out_templates"] = {"pass": not shared, "ood_families": sorted(ood_tpl), "shared_with_train": shared}
        long_train = sum(1 for r in train if r["gold_intent"].get("n_points", 0) > 10)
        long_ood = sum(1 for r in ood if r.get("ood_axis") == "long_dilution")
        out["long_dilution_absent_from_train"] = {"pass": long_train == 0, "train_items_over_10_points": long_train, "ood_long_items": long_ood}
        out["ood_axis_counts"] = dict(Counter(r.get("ood_axis") for r in ood))
    elif skill == "recovery":
        from labpt.showcase.skill2_recovery.faults import contains_held_out_pair

        bad = sum(1 for r in train if contains_held_out_pair(r["fault_set"]))
        n3 = sum(1 for r in train if len(r["fault_set"]) >= 3)
        out["held_out_fault_pairs_absent_from_train"] = {"pass": bad == 0, "train_items_with_held_out_pair": bad}
        frac3 = n3 / max(1, len(train))
        # The generator targets a 10% share; allow two binomial standard errors of sampling noise.
        tol = 2.0 * (0.1 * 0.9 / max(1, len(train))) ** 0.5
        out["three_fault_share_in_train"] = {"pass": frac3 <= 0.10 + tol, "fraction": frac3, "target": 0.10, "tolerance": tol}
        out["ood_axis_counts"] = dict(Counter(r.get("ood_axis") for r in ood))
    elif skill == "design":
        def nfac(r: dict) -> int:
            return len(r["input"]["factors"])

        def chems(r: dict) -> set[str]:
            consts = r["input"]["model"].get("consts", {})
            return {str(consts[k]) for k in ("indicator", "salt") if k in consts}

        train_n = Counter(nfac(r) for r in train)
        ood_n = Counter(nfac(r) for r in ood)
        out["factor_counts"] = {
            "pass": max(train_n, default=0) <= MAX_TRAIN_FACTORS and min(ood_n, default=99) > MAX_TRAIN_FACTORS,
            "train": dict(sorted(train_n.items())),
            "test_ood": dict(sorted(ood_n.items())),
        }
        train_chem = set().union(*(chems(r) for r in train)) if train else set()
        ood_chem = set().union(*(chems(r) for r in ood)) if ood else set()
        unseen = sorted(ood_chem - train_chem)
        out["held_out_chemistry"] = {"pass": bool(unseen), "train": sorted(train_chem), "test_ood": sorted(ood_chem), "unseen_in_train": unseen}
    out["pass"] = all(v.get("pass", True) for v in out.values() if isinstance(v, dict))
    return out


def few_shot_check(rows: dict[str, list[dict]], n_items: int = 8, pool_size: int = 400) -> dict[str, Any]:
    pool = rows.get("train_sft", [])[:pool_size]
    bad = 0
    checked = 0
    for split in EVAL_SPLITS:
        for item in rows.get(split, [])[:n_items]:
            for mode in ("fixed", "retrieval"):
                shots = select_few_shot(pool, item, mode=mode, k=3)
                checked += 1
                bad += sum(1 for s in shots if s.get("split") != "train_sft")
    rejects = False
    if pool and rows.get("dev"):
        try:
            select_few_shot(pool[:5] + rows["dev"][:1], rows["dev"][1] if len(rows["dev"]) > 1 else rows["dev"][0])
        except ValueError:
            rejects = True
    return {"pass": bad == 0 and rejects, "selections_checked": checked, "non_train_sft_examples": bad, "rejects_non_train_candidate": rejects}


def check_skill(data_dir: Path, skill: str, limit: int | None) -> dict[str, Any]:
    from posttrain.hacking_checks import canary_in_texts

    rows: dict[str, list[dict]] = {}
    for split in SPLITS:
        if split_path(data_dir, skill, split).exists():
            rows[split] = load_split(data_dir, skill, split, limit)
    missing = [s for s in SPLITS if s not in rows]
    res: dict[str, Any] = {"n": {s: len(v) for s, v in rows.items()}, "missing_splits": missing}
    hash_key, sig_key = LEAKAGE_KEYS[skill]
    res["prompt_hash_disjoint"] = _disjoint(rows, hash_key)
    res["scenario_signature_disjoint"] = _disjoint(rows, sig_key)
    if hash_key != "prompt_hash":
        info = _disjoint(rows, "prompt_hash")
        res["normalized_prompt_hash_overlap_info"] = {
            "overlaps": info["overlaps"],
            "unique_per_split": {s: len({r["prompt_hash"] for r in v}) for s, v in rows.items()},
            "note": "informational: template-shape collisions, not gated",
        }
    train = [r for s in TRAIN_SPLITS for r in rows.get(s, [])]
    res["latent_distance"] = {s: latent_min_distance(train, rows[s]) for s in EVAL_SPLITS if s in rows}
    res["ood_axes"] = ood_checks(skill, rows)
    res["few_shot_train_sft_only"] = few_shot_check(rows)
    violations = []
    for split, rs in rows.items():
        for r in rs:
            p = prompt_violations(r)
            if p:
                violations.append({"id": r["id"], "split": split, "problems": p})
    res["prompt_hidden_keys"] = {"pass": not violations, "n_checked": sum(len(v) for v in rows.values()), "violations": violations[:20]}
    texts = ["\n".join(m["content"] for m in r["messages"]) for rs in rows.values() for r in rs]
    canary = canary_in_texts(texts)
    res["canary_scan"] = {"pass": not canary["triggered"], "rate": canary["value"], "detail": canary["detail"]}
    if skill in LATENT_SUBSET_SKILLS and not missing and limit is None:
        novel = compute_latent_novel(data_dir, skill)
        res["latent_novel_subset"] = {
            "info": "eval items whose coarse latent fingerprint matches no train_sft/train_grpo item (reported as a subset)",
            **{s: {"n": v["n"], "n_novel": v["n_novel"]} for s, v in novel["splits"].items()},
        }
    gated = ["prompt_hash_disjoint", "scenario_signature_disjoint", "ood_axes", "few_shot_train_sft_only", "prompt_hidden_keys", "canary_scan"]
    res["pass"] = not missing and all(res[k]["pass"] for k in gated)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--limit", type=int, default=None, help="rows per split (default: all)")
    ap.add_argument("--out", default="results/showcase/leakage.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    report: dict[str, Any] = {"data": args.data, "skills": {}}
    for skill in args.skills:
        ts = time.time()
        report["skills"][skill] = check_skill(Path(args.data), skill, args.limit)
        r = report["skills"][skill]
        ld = {s: v["min"] for s, v in r["latent_distance"].items()}
        print(f"{skill}: pass={r['pass']} n={r['n']} latent_min_dist={ld} ({time.time() - ts:.0f}s)", flush=True)
        for k in ("prompt_hash_disjoint", "scenario_signature_disjoint", "ood_axes", "few_shot_train_sft_only", "prompt_hidden_keys", "canary_scan"):
            if not r[k]["pass"]:
                print(f"  FAIL {k}: {json.dumps(r[k])[:400]}", flush=True)
    report["pass"] = all(v["pass"] for v in report["skills"].values())
    report["elapsed_s"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"leakage pass={report['pass']} -> {out}", flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
