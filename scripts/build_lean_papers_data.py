"""Build proof-completion tasks from google-deepmind/formal-papers-<period> checkouts.

Nothing from the corpus is committed to this repo: run this script to fetch and build locally.
License: formalizations are Apache-2.0; each source paper's own license is recorded per row
(`source_license`) from the work's formalization.yaml. Keep that field if you redistribute.

Selection (so a Mathlib-only Lake project can check every task, no PaperLib build needed):
  * the Lean file imports only `Mathlib.*` modules;
  * the file has no `axiom` declarations and no `sorry`;
  * the target is a top-level `theorem`/`lemma` whose statement and proof are separated by a
    depth-0 `:=` (equation-compiler style theorems are skipped).

Split is by work (paper), via sha256(work_id): 80% train / 10% val / 10% test, so no paper
contributes to more than one split.

Usage:
  python scripts/build_lean_papers_data.py --fetch 2026 --cache-dir ~/.cache/formal-papers \
      --out data/lean_papers
  python scripts/build_lean_papers_data.py --source-dir /path/to/formal-papers-2026 --out data/lean_papers
  # optional: compile the reference proofs of N tasks per split to confirm they check
  LEAN_CHECK_PROJECT=/path/to/mathlib_project python scripts/build_lean_papers_data.py ... --verify 20
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bioenvs.lean_check import checker_from_env, full_target, sha256  # noqa: E402

IMPORT_RE = re.compile(r"^(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?(\S+)", re.M)
THM_RE = re.compile(r"^((?:@\[[^\]]*\]\s*)*(?:(?:private|protected|nonrec)\s+)*(?:theorem|lemma)\s+([^\s(:{\[⦃]+))")
CMD_START_RE = re.compile(r"^[^\s\-]")  # a top-level command starts at column 0 (not a comment line)
OPEN_BR, CLOSE_BR = "([{⟨⦃", ")]}⟩⦄"


def split_point(decl: str) -> int | None:
    """Index of the depth-0 ':=' separating statement from proof, skipping comments and strings."""
    depth, i, n, pending_binders = 0, 0, len(decl), 0
    while i < n:
        c = decl[i]
        if decl.startswith("--", i):
            j = decl.find("\n", i)
            i = n if j < 0 else j
            continue
        if decl.startswith("/-", i):
            j = decl.find("-/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == '"':
            j = i + 1
            while j < n and decl[j] != '"':
                j += 2 if decl[j] == "\\" else 1
            i = j + 1
            continue
        if c in OPEN_BR:
            depth += 1
        elif c in CLOSE_BR:
            depth -= 1
        elif decl.startswith(":=", i) and depth == 0:
            if pending_binders:  # this ':=' belongs to a `let`/`have` inside the statement
                pending_binders -= 1
                i += 2
                continue
            return i
        elif depth == 0 and (c.isalpha()) and (i == 0 or not (decl[i - 1].isalnum() or decl[i - 1] in "_.'")):
            m = re.match(r"(let|have|haveI|letI)\b", decl[i:i + 6])
            if m:
                pending_binders += 1
                i += len(m.group(1))
                continue
        i += 1
    return None


def extract_tasks(text: str) -> list[dict]:
    lines = text.splitlines(keepends=True)
    starts = [i for i, ln in enumerate(lines) if CMD_START_RE.match(ln)]
    tasks = []
    for k, i in enumerate(starts):
        m = THM_RE.match(lines[i])
        if not m:
            continue
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        # docstring directly above (a `/-- ... -/` block that is itself a column-0 command start)
        doc_start = i
        if k > 0 and lines[starts[k - 1]].startswith("/--"):
            blk = "".join(lines[starts[k - 1]:i])
            if blk.rstrip().endswith("-/"):
                doc_start = starts[k - 1]
        decl = "".join(lines[i:end]).rstrip()
        sp = split_point(decl)
        if sp is None:
            continue
        header = decl[: sp + 2]
        body = decl[sp + 2:].strip("\n")
        if not body.strip() or "sorry" in body:
            continue
        tasks.append({
            "name": m.group(2),
            "docstring": "".join(lines[doc_start:i]).strip(),
            "header": header,
            "reference_proof": body,
            "context_end_line": doc_start,
            "start_line": i + 1,
        })
    return tasks


def current_namespace(context: str) -> str:
    stack: list[tuple[str, str]] = []
    for ln in context.splitlines():
        m = re.match(r"^namespace\s+(\S+)", ln)
        if m:
            stack.append(("namespace", m.group(1)))
            continue
        m = re.match(r"^(?:@\[[^\]]*\]\s*)?(?:(?:public|private|noncomputable)\s+)*section\b\s*(\S*)", ln)
        if m:
            stack.append(("section", m.group(1)))
            continue
        m = re.match(r"^end\b\s*(\S*)", ln)
        if m and stack:
            stack.pop()
    return ".".join(name for kind, name in stack if kind == "namespace" and name)


def context_of(row: dict, contexts: dict[str, str]) -> str:
    """The file text that precedes the target theorem (contexts are stored once per file)."""
    return contexts[row["context_id"]][: row["context_chars"]]


def split_of(work_id: str) -> str:
    h = int(hashlib.sha256(work_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def yaml_field(text: str, key: str) -> str:
    m = re.search(rf"^\s*{key}:\s*\"?([^\"\n]+)\"?\s*$", text, re.M)
    return m.group(1).strip() if m else ""


def fetch_period(year: str, cache_dir: Path) -> Path:
    """Shallow, blob-filtered sparse clone of the Lean files and metadata only."""
    dest = cache_dir / f"formal-papers-{year}"
    url = f"https://github.com/google-deepmind/formal-papers-{year}"
    if not dest.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)],
                       check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone",
                        "**/formalization.yaml", "**/Papers/**/*.lean", "LICENSE"], check=True)
    return dest


def build(source: Path, max_ref_chars: int) -> tuple[list[dict], dict[str, str], dict]:
    rows: list[dict] = []
    contexts: dict[str, str] = {}
    stats = {"works": 0, "mathlib_only_files": 0, "skipped_axiom_or_sorry": 0, "theorems": 0}
    for yml in sorted(glob.glob(str(source / "**" / "formalization.yaml"), recursive=True)):
        work_dir = Path(yml).parent
        if work_dir == source:
            continue
        stats["works"] += 1
        work_id = str(work_dir.relative_to(source))
        meta = Path(yml).read_text(encoding="utf-8", errors="ignore")
        for f in sorted(glob.glob(str(work_dir / "Papers" / "**" / "*.lean"), recursive=True)):
            text = Path(f).read_text(encoding="utf-8", errors="ignore")
            imps = IMPORT_RE.findall(text)
            if not imps or not all(x.startswith("Mathlib") for x in imps):
                continue
            stats["mathlib_only_files"] += 1
            if re.search(r"^(?:private\s+)?axiom\s", text, re.M) or re.search(r"\bsorry\b", text):
                stats["skipped_axiom_or_sorry"] += 1
                continue
            lines = text.splitlines(keepends=True)
            for t in extract_tasks(text):
                if len(t["reference_proof"]) > max_ref_chars:
                    continue
                context = "".join(lines[: t["context_end_line"]])
                cid = sha256(text)[:16]
                contexts[cid] = text
                ns = current_namespace(context)
                rel = str(Path(f).relative_to(source))
                rows.append({
                    "id": f"{work_id}:{rel.split('/')[-1]}:{t['start_line']}",
                    "work_id": work_id,
                    "file": rel,
                    "split": split_of(work_id),
                    "target": t["name"],
                    "namespace": ns,
                    "docstring": t["docstring"],
                    "header": t["header"],
                    "statement_sha256": sha256(t["header"]),
                    "reference_proof": t["reference_proof"],
                    "reference_chars": len(t["reference_proof"]),
                    "context_id": cid,
                    "context_chars": len(context),
                    "title": yaml_field(meta, "title"),
                    "arxiv": yaml_field(meta, "arxiv"),
                    "source_license": yaml_field(meta, "license_url") or yaml_field(meta, "license"),
                })
                stats["theorems"] += 1
    return rows, contexts, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--source-dir", type=Path)
    g.add_argument("--fetch", help="period, e.g. 2026, 2025, 1990s")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "formal-papers")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "lean_papers")
    ap.add_argument("--max-ref-chars", type=int, default=1500,
                    help="drop tasks whose reference proof is longer (difficulty proxy)")
    ap.add_argument("--verify", type=int, default=0, help="compile reference proofs of N random tasks per split (-1 = all)")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    source = a.source_dir if a.source_dir else fetch_period(a.fetch, a.cache_dir)
    rows, contexts, stats = build(source, a.max_ref_chars)
    by_split = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    works_by_split = {s: len({r["work_id"] for r in rows if r["split"] == s}) for s in by_split}
    summary = {"source": str(source), **stats, "tasks": len(rows), "tasks_by_split": by_split,
               "works_by_split": works_by_split}
    if a.verify:
        # Compile each reference proof with the full two-stage checker. A verified row gets the
        # trusted type hash, which later lets the env reject any candidate whose statement changed.
        checker = checker_from_env()
        if checker is None:
            raise SystemExit("--verify needs LEAN_CHECK_PROJECT or LEAN_CHECK_CMD")
        checker.timeout = a.timeout
        ver = {}
        for split in ("train", "val", "test"):
            sub = [r for r in rows if r["split"] == split]
            sub = sub if a.verify < 0 else random.Random(0).sample(sub, min(a.verify, len(sub)))
            def one(r):
                return checker.check(context_of(r, contexts), r["header"], r["reference_proof"],
                                     full_target(r["namespace"], r["target"]),
                                     r["statement_sha256"])
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                res = list(pool.map(one, sub))
            for r, x in zip(sub, res):
                r["verified"] = bool(x.ok)
                if x.ok and x.type_hash:
                    r["type_hash"] = x.type_hash
            secs = sorted(x.seconds for x in res)
            ver[split] = {"n": len(res), "ok": sum(x.ok for x in res),
                          "compiled": sum(x.compiled for x in res),
                          "guard_rejected": sum(not x.guard_ok for x in res),
                          "timeouts": sum(x.timed_out for x in res),
                          "median_seconds": round(secs[len(secs) // 2], 2) if secs else None,
                          "mean_seconds": round(sum(secs) / max(1, len(secs)), 2),
                          "reasons": sorted({x.reason[:160] for x in res if not x.ok})[:10]}
            print(split, json.dumps(ver[split]), flush=True)
        summary["reference_verification"] = ver
    a.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with open(a.out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                if r["split"] == split:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "contexts.json").write_text(json.dumps(contexts), encoding="utf-8")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
