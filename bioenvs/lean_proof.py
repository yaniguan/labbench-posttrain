"""Lean proof-completion env: a verifiable reward that a compiler, not a heuristic, decides.

Tasks come from google-deepmind/formal-papers (Apache-2.0 formalizations of permissively licensed
papers), built by `scripts/build_lean_papers_data.py` into `data/lean_papers/{split}.jsonl` plus
`contexts.json`. The data are not committed; build them locally. Splits are by paper.

The policy sees the file context (imports, earlier definitions and lemmas of the same paper) and the
target statement, and must return only the proof body (what goes after `:=`) in a ```lean fence.
The env inserts that body under the fixed statement and calls `bioenvs.lean_check.LeanChecker`.

Reward (binary, fail-closed): 1.0 iff guard + compile + kernel replay + axiom allowlist + one-term
parse + statement type hash (when known) all pass, else 0.0. Components are logged as diagnostics and
GDPO channels; they are never summed into the reward (a partial-credit "goals closed" or "error count"
term is easy to game, see docs/LEAN_PROOF_ENV.md).

Configure the checker with LEAN_CHECK_PROJECT=<Lake project with Mathlib v4.36.0> (two-stage, local)
or pass `checker=` explicitly.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from bioenvs.base import BioEnv, Reward, Sample, register, strip_thinking
from bioenvs.lean_check import LeanChecker, checker_from_env, full_target

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "lean_papers"
FENCE_RE = re.compile(r"```(?:lean4?|Lean)?[ \t]*\n(.*?)```", re.S)

PROMPT = """Complete the Lean 4 proof (Lean v4.36.0, Mathlib).

Context (the file up to the target; earlier declarations may be used):
```lean
{context}
```

Target:
```lean
{statement}
```

Write only the proof that replaces `:=` onward, i.e. the term after `:=` (usually `by` followed by tactics).
Do not restate the theorem, add declarations, or use sorry, admit, native_decide, set_option or new axioms.
Return it in one ```lean code block.
"""


def extract_proof(text: str) -> str | None:
    """Last ```lean fence after any </think>; a leading `:=` is tolerated and removed."""
    blocks = FENCE_RE.findall(strip_thinking(text or ""))
    if not blocks:
        return None
    body = blocks[-1].strip("\n")
    if body.lstrip().startswith(":="):
        body = body.lstrip()[2:].lstrip(" ")
    return body if body.strip() else None


def clip_context(context: str, max_chars: int) -> str:
    """Keep the header (imports/opens) and the tail nearest the target when the file is long."""
    if len(context) <= max_chars:
        return context
    head_end = 0
    for m in re.finditer(r"^(?:public\s+)?(?:import|open|namespace|section|variable|universe|module)\b.*$",
                         context[: max_chars // 3], re.M):
        head_end = m.end()
    head = context[:head_end]
    tail = context[-(max_chars - len(head) - 40):]
    return f"{head}\n\n-- ... (earlier declarations omitted) ...\n\n{tail}"


@register
class LeanProofEnv(BioEnv):
    name = "lean_proof"
    task = "lean_papers"

    def __init__(self, split: str = "train", data_dir: str | Path | None = None,
                 checker: LeanChecker | None = None, max_context_chars: int = 12000,
                 max_reference_chars: int | None = None, verified_only: bool = False, **kw):
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.checker = checker
        self.max_context_chars = max_context_chars
        self.max_reference_chars = max_reference_chars
        self.verified_only = verified_only
        ctx_path = self.data_dir / "contexts.json"
        if not ctx_path.exists():
            raise FileNotFoundError(f"{ctx_path} missing - run scripts/build_lean_papers_data.py")
        self.contexts: dict[str, str] = json.loads(ctx_path.read_text(encoding="utf-8"))
        kw.setdefault("decontaminate", False)  # split is already by paper
        super().__init__(split=split, **kw)

    def load_rows(self, split: str) -> list[dict]:
        path = self.data_dir / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run scripts/build_lean_papers_data.py")
        with open(path, encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def keep(self, row: dict) -> bool:
        if self.verified_only and not row.get("verified"):
            return False
        if self.max_reference_chars and row.get("reference_chars", 0) > self.max_reference_chars:
            return False
        return True

    def context_of(self, row: dict) -> str:
        return self.contexts[row["context_id"]][: row["context_chars"]]

    def make_sample(self, row: dict) -> Sample:
        statement = (row.get("docstring", "") + "\n" + row["header"]).strip()
        prompt = PROMPT.format(context=clip_context(self.context_of(row), self.max_context_chars),
                               statement=statement)
        target = full_target(row.get("namespace", ""), row["target"])
        info = {"id": row["id"], "work_id": row["work_id"], "target": target, "header": row["header"],
                "statement_sha256": row["statement_sha256"], "type_hash": row.get("type_hash"),
                "context_id": row["context_id"], "context_chars": row["context_chars"],
                "reference_sha256": _sha(row["reference_proof"]), "type": "lean_proof"}
        return Sample(row["id"], prompt, info)

    def _checker(self) -> LeanChecker:
        if self.checker is None:
            self.checker = checker_from_env()
        if self.checker is None:
            raise RuntimeError("no Lean checker: set LEAN_CHECK_PROJECT or pass checker=")
        return self.checker

    def score(self, sample: Sample, completion: str) -> Reward:
        body = extract_proof(completion)
        if body is None:
            return Reward(0.0, False, {"compiled": 0.0, "axioms_ok": 0.0, "guard_ok": 0.0})
        info = sample.info
        context = self.contexts[info["context_id"]][: info["context_chars"]]
        res = self._checker().check(context, info["header"], body, info["target"],
                                    statement_sha256=info["statement_sha256"], type_hash=info.get("type_hash"))
        comps = {"compiled": float(res.compiled), "axioms_ok": float(res.axioms_ok),
                 "guard_ok": float(res.guard_ok), "timeout": float(res.timed_out),
                 "copied_reference": float(_sha(body) == info.get("reference_sha256")),
                 "check_seconds": round(res.seconds, 3)}
        return Reward(1.0 if res.ok else 0.0, True, comps)

    def corrupt(self, info: dict, other: dict) -> dict:
        # "incorrect" control arm: check the completion against a neighbouring task's statement.
        return {**other, "id": info.get("id")}


def _sha(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()
