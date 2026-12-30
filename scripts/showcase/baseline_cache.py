"""Reuse precomputed baselines when the data, the scoring code, and the stage settings are unchanged.

Stages: ``cpu_baselines`` (oracle, teacher, heuristic arms), ``base_baselines`` (base model),
``large_baselines`` and ``large_baselines_optional`` (larger models), as in run_lambda.sh.

``stamp`` writes ``<results>/baseline_provenance.json``: the sha256 of data/showcase/manifest.json
(which holds the sha256 of every split file), a sha256 over the scoring and prompt code
(``src/labpt/showcase/**/*.py`` except the generation engine and training telemetry, see
``CODE_EXCLUDE``), the stage settings from the pilot config, and for every stage its arms with the
generation engine that produced each LLM arm. ``--code-rev`` hashes the code at a git revision
instead of the working tree (to stamp results pulled from a run of that revision).

``restore --from DIR --stage S`` reuses stage ``S`` from ``DIR`` only if all of these hold:
- DIR has a provenance stamp whose data hash, code hash, and stage settings equal the current ones;
- every arm of the stage has its JSONL file with as many records as its summary entry, the record
  ids are the current split's ids (the first ``n`` items when the stage uses a subset), no record
  carries a verifier exception, and re-scoring records with the current verifiers reproduces the
  stored totals (all LLM records; the first ``--rescore-cpu`` records of each CPU arm);
- LLM arms name the engine that produced them (``vllm``, ``hf``, or ``legacy_hf``).
It then copies the JSONL files, merges the summary entries (tagged ``reused_from``) and, for LLM
stages, the token budgets. Exit 0 when reused, 2 when the stage must run (reasons are printed).

The generation engine is excluded from the code hash on purpose: the engine fix changes which engine
runs, not prompts, budgets, decoding settings, or scoring, and every LLM arm records its engine.
run_lambda.sh still reuses GPU baselines only when the operator lists them in ``REUSE_STAGES``.

    PYTHONPATH=.:src python scripts/showcase/baseline_cache.py stamp --results results/showcase
    PYTHONPATH=.:src python scripts/showcase/baseline_cache.py check --from results/showcase_prev --stage cpu_baselines
    PYTHONPATH=.:src python scripts/showcase/baseline_cache.py restore --from results/showcase_prev --stage cpu_baselines
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("cpu_baselines", "base_baselines", "large_baselines", "large_baselines_optional")
CODE_ROOT = "src/labpt/showcase"
# Not part of what a baseline measures: generation engines and training-time telemetry.
CODE_EXCLUDE = ("src/labpt/showcase/gen_engine.py", "src/labpt/showcase/telemetry.py", "src/labpt/showcase/training.py")
LLM_ENGINES = ("vllm", "hf", "legacy_hf")
PROVENANCE = "baseline_provenance.json"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code_files_worktree() -> dict[str, bytes]:
    return {str(p.relative_to(ROOT)): p.read_bytes() for p in sorted((ROOT / CODE_ROOT).rglob("*.py"))
            if "__pycache__" not in p.parts and str(p.relative_to(ROOT)) not in CODE_EXCLUDE}


def _code_files_git(rev: str) -> dict[str, bytes]:
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, CODE_ROOT], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split()
    return {n: subprocess.run(["git", "show", f"{rev}:{n}"], cwd=ROOT, check=True, capture_output=True).stdout
            for n in sorted(names) if n.endswith(".py") and n not in CODE_EXCLUDE}


def code_fingerprint(rev: str | None = None) -> dict[str, Any]:
    files = _code_files_git(rev) if rev else _code_files_worktree()
    per_file = {n: _sha(b) for n, b in files.items()}
    return {"sha256": _sha(json.dumps(per_file, sort_keys=True).encode()), "files": per_file, "rev": rev}


def data_fingerprint(data: str | Path) -> dict[str, Any]:
    """sha256 of manifest.json, and whether every split file on disk matches the manifest."""
    data = ROOT / data if not Path(data).is_absolute() else Path(data)
    man_path = data / "manifest.json"
    man = json.loads(man_path.read_text())
    bad = []
    for skill, splits in man["skills"].items():
        for split, e in splits.items():
            if isinstance(e, dict) and "sha256" in e:
                p = ROOT / e["path"]
                if not p.exists() or _sha(p.read_bytes()) != e["sha256"]:
                    bad.append(f"{skill}/{split}")
    return {"manifest_sha256": _sha(man_path.read_bytes()), "files_match_manifest": not bad, "mismatched": bad}


def stage_settings(cfg: dict[str, Any], stage: str) -> dict[str, Any]:
    common = {"data": cfg["data"], "skills": list(cfg["skills"])}
    if stage == "cpu_baselines":
        return common
    if stage == "base_baselines":
        return {**common, "model": cfg["model"], "base_eval": cfg["base_eval"]}
    lb = dict(cfg["larger_baselines"])
    models = lb.pop("models") if stage == "large_baselines" else lb.pop("optional_models", [])
    lb.pop("optional_models", None)
    lb.pop("models", None)
    return {**common, "models": list(models), "larger_baselines": lb}


def stage_of(entry: dict[str, Any], arm: str, cfg: dict[str, Any]) -> str | None:
    if entry.get("arm_type") == "cpu":
        return "cpu_baselines"
    model = entry.get("model")
    if model == cfg["model"] and arm.startswith("base_"):
        return "base_baselines"
    if model in cfg["larger_baselines"]["models"]:
        return "large_baselines"
    if model in cfg["larger_baselines"].get("optional_models", []):
        return "large_baselines_optional"
    return None


def engine_of(entry: dict[str, Any]) -> str | None:
    eng = entry.get("engine")
    return entry.get("engine_used") or (eng.get("used") or eng.get("active") if isinstance(eng, dict) else None)


def stage_arms(summary: dict[str, Any], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in STAGES}
    for skill, splits in summary.items():
        for split, arms in splits.items():
            for arm, entry in arms.items():
                st = stage_of(entry, arm, cfg)
                if st:
                    rec = {"skill": skill, "split": split, "arm": arm}
                    if entry.get("arm_type") == "llm":
                        rec["engine"] = engine_of(entry)
                    out[st].append(rec)
    return out


def stamp(results: Path, cfg: dict[str, Any], code_rev: str | None, commit: str | None, note: str | None) -> dict[str, Any]:
    summary = json.loads((results / "baselines_summary.json").read_text())
    env = json.loads((results / "env.json").read_text()) if (results / "env.json").exists() else None
    prov = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "note": note,
        "data": data_fingerprint(cfg["data"]), "code": code_fingerprint(code_rev), "env": env,
        "stages": {s: {"settings": stage_settings(cfg, s), "arms": arms} for s, arms in stage_arms(summary, cfg).items()},
    }
    (results / PROVENANCE).write_text(json.dumps(prov, indent=1) + "\n")
    return prov


# --------------------------------------------------------------------------- validation


def _split_ids(data: str, skill: str, split: str) -> list[str]:
    path = ROOT / data / skill / f"{split}.jsonl"
    return [json.loads(x)["id"] for x in path.read_text().splitlines() if x.strip()]


def _items(data: str, skill: str, split: str) -> dict[str, dict[str, Any]]:
    path = ROOT / data / skill / f"{split}.jsonl"
    return {r["id"]: r for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())}


def validate_arm(src: Path, cfg: dict[str, Any], skill: str, split: str, arm: str, entry: dict[str, Any],
                 rescore: int | None) -> list[str]:
    """Problems with one stored arm (empty when it can be reused)."""
    from labpt.showcase.env import verify_item

    path = src / "baselines" / skill / split / f"{arm}.jsonl"
    if not path.exists():
        return [f"{skill}/{split}/{arm}: missing {path}"]
    try:
        recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except json.JSONDecodeError as exc:
        return [f"{skill}/{split}/{arm}: unreadable JSONL ({exc})"]
    problems = []
    expect = entry.get("n_samples") or entry.get("n_items")
    if len(recs) != expect:
        problems.append(f"{skill}/{split}/{arm}: {len(recs)} records, summary says {expect}")
    ids = _split_ids(cfg["data"], skill, split)
    rec_ids = list(dict.fromkeys(r.get("id") for r in recs))
    n_items = entry.get("n_items") or len(rec_ids)
    if rec_ids != ids[:n_items] and set(rec_ids) != set(ids[:n_items]):
        problems.append(f"{skill}/{split}/{arm}: record ids are not the first {n_items} items of the current split")
    for r in recs:
        if any(k not in r for k in ("id", "total", "strict_pass", "parsed")):
            problems.append(f"{skill}/{split}/{arm}: record without id/total/strict_pass/parsed")
            break
        if str(r.get("error") or "").startswith("verifier exception"):
            problems.append(f"{skill}/{split}/{arm}: verifier exception in {r['id']}")
            break
    is_llm = entry.get("arm_type") == "llm"
    if is_llm:
        eng = engine_of(entry)
        if eng not in LLM_ENGINES:
            problems.append(f"{skill}/{split}/{arm}: generation engine not recorded ({eng!r})")
        if any(not isinstance(r.get("output"), str) for r in recs):
            problems.append(f"{skill}/{split}/{arm}: record without generated text")
    if problems:
        return problems
    items = _items(cfg["data"], skill, split)
    todo = recs if is_llm else recs[: (rescore if rescore is not None else len(recs))]
    for r in todo:
        if "output" not in r:
            problems.append(f"{skill}/{split}/{arm}: no output stored for {r['id']}; cannot re-score")
            break
        v = verify_item(items[r["id"]], r["output"])
        if abs(float(v["total"]) - float(r["total"])) > 1e-9 or bool(v["strict_pass"]) != bool(r["strict_pass"]):
            problems.append(f"{skill}/{split}/{arm}: re-scoring {r['id']} gives total {v['total']:.6f}, stored {r['total']:.6f}")
            break
    return problems


def check(src: Path, stage: str, cfg: dict[str, Any], rescore_cpu: int | None) -> tuple[list[str], dict[str, Any]]:
    prov_path = src / PROVENANCE
    if not prov_path.exists():
        return [f"no {PROVENANCE} in {src} (stamp it with: baseline_cache.py stamp --results {src} --code-rev <rev>)"], {}
    prov = json.loads(prov_path.read_text())
    problems = []
    data = data_fingerprint(cfg["data"])
    if not data["files_match_manifest"]:
        problems.append(f"current dataset files do not match manifest.json: {data['mismatched']}")
    if prov["data"]["manifest_sha256"] != data["manifest_sha256"]:
        problems.append("dataset manifest changed since the baselines were computed")
    code = code_fingerprint()
    if prov["code"]["sha256"] != code["sha256"]:
        old, new = prov["code"]["files"], code["files"]
        changed = sorted(n for n in set(old) | set(new) if old.get(n) != new.get(n))
        problems.append(f"scoring/prompt code changed: {changed}")
    st = prov["stages"].get(stage)
    if not st or not st["arms"]:
        problems.append(f"no arms recorded for stage {stage}")
        return problems, prov
    if st["settings"] != stage_settings(cfg, stage):
        problems.append(f"stage settings changed: was {st['settings']}, now {stage_settings(cfg, stage)}")
    if problems:
        return problems, prov
    summary = json.loads((src / "baselines_summary.json").read_text())
    for a in st["arms"]:
        entry = summary.get(a["skill"], {}).get(a["split"], {}).get(a["arm"])
        if entry is None:
            problems.append(f"{a['skill']}/{a['split']}/{a['arm']}: missing from baselines_summary.json")
            continue
        problems += validate_arm(src, cfg, a["skill"], a["split"], a["arm"], entry, rescore_cpu)
    return problems, prov


def restore(src: Path, dst: Path, stage: str, cfg: dict[str, Any], prov: dict[str, Any]) -> dict[str, Any]:
    summary = json.loads((src / "baselines_summary.json").read_text())
    dst_sum_path = dst / "baselines_summary.json"
    dst_sum = json.loads(dst_sum_path.read_text()) if dst_sum_path.exists() else {}
    tag = {"source": str(src), "stamp_created": prov.get("created"), "commit": prov.get("commit"), "restored": time.strftime("%Y-%m-%dT%H:%M:%S")}
    arms = prov["stages"][stage]["arms"]
    for a in arms:
        rel = Path("baselines") / a["skill"] / a["split"] / f"{a['arm']}.jsonl"
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        if (src / rel).resolve() != (dst / rel).resolve():
            shutil.copyfile(src / rel, dst / rel)
        entry = dict(summary[a["skill"]][a["split"]][a["arm"]], reused_from=tag)
        dst_sum.setdefault(a["skill"], {}).setdefault(a["split"], {})[a["arm"]] = entry
    dst_sum_path.write_text(json.dumps(dst_sum, indent=1, default=str))
    if stage != "cpu_baselines" and (src / "token_budgets.json").exists():
        models = [stage_settings(cfg, stage)["model"]] if stage == "base_baselines" else stage_settings(cfg, stage)["models"]
        sb = json.loads((src / "token_budgets.json").read_text())
        db_path = dst / "token_budgets.json"
        db = json.loads(db_path.read_text()) if db_path.exists() else {}
        for skill, per_model in sb.items():
            for m in models:
                if m in per_model:
                    db.setdefault(skill, {})[m] = per_model[m]
        db_path.write_text(json.dumps(db, indent=1))
    engines = sorted({a.get("engine") for a in arms if a.get("engine")})
    return {"stage": stage, "reused": True, "n_arms": len(arms), "engines": engines, **tag}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("stamp", help="write baseline_provenance.json for a results directory")
    a.add_argument("--results", type=Path, default=Path("results/showcase"))
    a.add_argument("--code-rev", help="hash the code at this git revision (results pulled from a run of that revision)")
    a.add_argument("--commit", help="revision recorded in the stamp (default: --code-rev or HEAD)")
    a.add_argument("--note")
    for name in ("check", "restore"):
        b = sub.add_parser(name)
        b.add_argument("--from", dest="src", type=Path, required=True, help="results directory with precomputed baselines")
        b.add_argument("--to", dest="dst", type=Path, default=Path("results/showcase"))
        b.add_argument("--stage", required=True, choices=STAGES)
        b.add_argument("--rescore-cpu", type=int, default=50, help="records re-scored per CPU arm (LLM arms: all)")
    for p in sub.choices.values():
        p.add_argument("--config", default="configs/showcase/pilot.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    if args.cmd == "stamp":
        commit = args.commit or args.code_rev or subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                                                text=True).stdout.strip() or None
        prov = stamp(args.results, cfg, args.code_rev, commit, args.note)
        print(json.dumps({s: {"arms": len(v["arms"]), "engines": sorted({str(a.get("engine")) for a in v["arms"] if "engine" in a})}
                          for s, v in prov["stages"].items()}))
        return 0
    problems, prov = check(args.src, args.stage, cfg, args.rescore_cpu)
    if problems:
        print(f"{args.stage}: not reusable from {args.src}", flush=True)
        for p in problems:
            print(f"  - {p}", flush=True)
        return 2
    if args.cmd == "check":
        print(f"{args.stage}: reusable from {args.src}", flush=True)
        return 0
    info = restore(args.src, args.dst, args.stage, cfg, prov)
    print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
