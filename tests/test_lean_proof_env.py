"""Lean proof-completion reward: guards, fail-closed parsing, data builder, env plumbing, and (when a
Lean 4.36 toolchain is on PATH) real end-to-end attacks against the two-stage checker."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bioenvs.lean_check import (  # noqa: E402
    CheckResult, LeanBackend, LeanChecker, LocalLeanBackend, assemble, guard_violations, lean_available,
    parse_lean_output, sha256,
)
from bioenvs.lean_proof import LeanProofEnv, clip_context, extract_proof  # noqa: E402
import build_lean_papers_data as bld  # noqa: E402

# ---------------------------------------------------------------- guard layer

@pytest.mark.parametrize("body", [
    "by sorry", "by\n  admit", "by native_decide", "by decide +native", "by\n  exact Lean.ofReduceBool _ _ rfl",
    "by\n  simp\n#exit", "by simp\ntheorem t2 : True := trivial", "by simp\nend Foo",
    "by\n  set_option maxHeartbeats 0 in\n  simp", "by\n  run_tac pure ()", "by_elab pure (Lean.mkConst ``True.intro)",
    "by\n  attribute [local simp] foo\n  simp", "by simp\naxiom bad : False", "by\n  open private foo in simp",
    "by simp\n@[implemented_by x] def y := 1", "by\n  macro_rules | `(tactic| trivial) => `(tactic| sorry)",
    "by exact (Lean.Environment.empty).header.mainModule", "by\n  set_option debug.skipKernelTC true in rfl",
])
def test_guard_rejects(body):
    assert guard_violations(body), body


@pytest.mark.parametrize("body", [
    "by simp", "by\n  intro n\n  induction n with\n  | zero => rfl\n  | succ k ih => omega",
    "fun n => Nat.add_zero n", "by\n  refine ⟨?_, ?_⟩ <;> simp [Finset.sum_range_succ]",
    "by\n  have h : 0 < 2 := by norm_num\n  exact h.le", "by exact?", "by\n  rcases h with ⟨x, hx⟩\n  exact ⟨x, hx.symm⟩",
    "by\n  calc a = b := hab\n    _ = c := hbc", "by simpa using Nat.sub_le n k",
])
def test_guard_allows_ordinary_proofs(body):
    assert guard_violations(body) == []


def test_assemble_keeps_body_inside_theorem():
    src = assemble("import Mathlib", "theorem t (n : Nat) : n + 0 = n :=", "by\n  simp", "t")
    assert src.endswith("#print axioms t\n")
    assert "theorem t (n : Nat) : n + 0 = n :=\n  by\n    simp" in src
    with pytest.raises(ValueError):
        assemble("", "theorem t : True", "trivial", "t")


# ---------------------------------------------------------------- compile-output parsing (fail-closed)

def test_parse_ok_and_rejections():
    ok = "'Foo.t' depends on axioms: [propext, Classical.choice]\n"
    assert parse_lean_output(ok, "Foo.t", 0)[:2] == (True, True)
    assert parse_lean_output("'t' does not depend on any axioms\n", "t", 0)[:2] == (True, True)
    # sorry shows up as sorryAx and as a warning
    s = "f.lean:2:8: warning: declaration uses 'sorry'\n't' depends on axioms: [sorryAx]\n"
    assert parse_lean_output(s, "t", 0)[1] is False
    # native_decide: auxiliary axiom
    n = "'t' depends on axioms: [t._native.native_decide.ax_1_1]\n"
    assert parse_lean_output(n, "t", 0)[1] is False
    # #exit (or any error that eats the trailer): no axiom report -> rejected
    assert parse_lean_output("f.lean:5:2: warning: using 'exit' to interrupt Lean\n", "t", 0)[1] is False
    # two reports for the same short name (a second declaration) -> rejected
    assert parse_lean_output(ok + "'t' does not depend on any axioms\n", "t", 0)[1] is False
    # error line -> not compiled even if an axiom line is present
    e = "f.lean:3:2: error: unsolved goals\n't' depends on axioms: [propext]\n"
    assert parse_lean_output(e, "t", 1)[0] is False


class _FakeBackend(LeanBackend):
    trusted = True

    def __init__(self, log, trusted):
        self.log, self.trusted_out, self.calls = log, trusted, 0

    def run(self, source, timeout, target="", body="", opens=""):
        self.calls += 1
        return {"rc": 0, "log": self.log, "timed_out": False, "trusted": self.trusted_out}


def test_trusted_stage_overrides_compile_stage():
    clean = "'t' does not depend on any axioms\n"
    good = {"ok": True, "parsed": True, "is_theorem": True, "type_hash": "42", "axioms": []}
    assert LeanChecker(_FakeBackend(clean, good)).check("", "theorem t : True :=", "trivial", "t").ok
    # kernel replay failure (e.g. a constant added without a kernel check) -> rejected
    bad = {"ok": False, "parsed": True, "reason": "kernel replay failed"}
    r = LeanChecker(_FakeBackend(clean, bad)).check("", "theorem t : True :=", "trivial", "t")
    assert not r.ok and "trusted" in r.reason
    for patch, why in [({"parsed": False}, "one term"), ({"is_theorem": False}, "not a theorem"),
                       ({"axioms": ["t.ax"]}, "non-standard"), ({"type_hash": "7"}, "type changed")]:
        r = LeanChecker(_FakeBackend(clean, {**good, **patch})).check(
            "", "theorem t : True :=", "trivial", "t", type_hash="42")
        assert not r.ok and why in r.reason, (patch, r.reason)
    # missing trusted output -> rejected
    r = LeanChecker(_FakeBackend(clean, None)).check("", "theorem t : True :=", "trivial", "t")
    assert not r.ok


def test_statement_hash_and_guard_short_circuit():
    fb = _FakeBackend("", None)
    ch = LeanChecker(fb)
    assert ch.check("", "theorem t : True :=", "trivial", "t", statement_sha256="0" * 64).reason == \
        "statement hash mismatch"
    assert not ch.check("", "theorem t : True :=", "by sorry", "t").guard_ok
    assert fb.calls == 0  # nothing reached the compiler


# ---------------------------------------------------------------- data builder

LEAN_FILE = '''module

public import Mathlib.Data.Nat.Basic

/-! # Doc -/

namespace Papers.demo

/-- Adding zero. -/
theorem add_zero' (n : ℕ) : n + 0 = n := by
  simp

lemma two_steps (a b : ℕ) (h : a = b) :
    b = a := by
  -- a comment with := inside
  exact h.symm

def f (n : ℕ) : ℕ := n + 1

theorem by_cases_style : ∀ n : ℕ, f n = n + 1
  | _ => rfl

private theorem term_style (x : ℕ) : f x = x + 1 := rfl

end Papers.demo
'''


def test_extract_tasks():
    tasks = bld.extract_tasks(LEAN_FILE)
    names = [t["name"] for t in tasks]
    assert names == ["add_zero'", "two_steps", "term_style"]  # equation-compiler style skipped
    t0 = tasks[0]
    assert t0["header"].endswith(":=") and t0["header"].startswith("theorem add_zero'")
    assert t0["docstring"] == "/-- Adding zero. -/"
    assert t0["reference_proof"].strip() == "by\n  simp".strip()
    assert "comment with := inside" in tasks[1]["reference_proof"]
    ctx = "".join(LEAN_FILE.splitlines(keepends=True)[: t0["context_end_line"]])
    assert bld.current_namespace(ctx) == "Papers.demo" and "Adding zero" not in ctx


def test_split_is_by_work_and_deterministic():
    assert bld.split_of("arxiv/2601.00032") == bld.split_of("arxiv/2601.00032")
    splits = [bld.split_of(f"arxiv/2601.{i:05d}") for i in range(2000)]
    frac = {s: splits.count(s) / len(splits) for s in ("train", "val", "test")}
    assert 0.75 < frac["train"] < 0.85 and 0.07 < frac["val"] < 0.13 and 0.07 < frac["test"] < 0.13


def _write_corpus(root: Path):
    w = root / "arxiv" / "2601.99999"
    (w / "Papers" / "arxiv_2601_99999").mkdir(parents=True)
    (w / "formalization.yaml").write_text(
        'sources:\n  - title: "Demo"\n    license_url: "https://creativecommons.org/licenses/by/4.0/"\n'
        '    arxiv: "2601.99999"\n', encoding="utf-8")
    (w / "Papers" / "arxiv_2601_99999" / "Demo.lean").write_text(LEAN_FILE, encoding="utf-8")
    other = root / "arxiv" / "2601.88888" / "Papers" / "x"
    other.mkdir(parents=True)
    (root / "arxiv" / "2601.88888" / "formalization.yaml").write_text("x: 1\n", encoding="utf-8")
    (other / "Uses.lean").write_text("import PaperLib.Foo\ntheorem a : True := trivial\n", encoding="utf-8")


def _build(tmp_path):
    _write_corpus(tmp_path / "src")
    out = tmp_path / "out"
    bld.main(["--source-dir", str(tmp_path / "src"), "--out", str(out)])
    rows = [json.loads(ln) for s in ("train", "val", "test")
            for ln in (out / f"{s}.jsonl").read_text().splitlines()]
    return out, rows


def test_build_end_to_end(tmp_path):
    out, rows = _build(tmp_path)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["works"] == 2 and summary["mathlib_only_files"] == 1 and summary["tasks"] == 3
    assert {r["split"] for r in rows} == {bld.split_of("arxiv/2601.99999")}
    assert all(r["source_license"].startswith("https://creativecommons.org") for r in rows)
    assert all(r["statement_sha256"] == sha256(r["header"]) for r in rows)


# ---------------------------------------------------------------- env plumbing

class _ScriptedChecker(LeanChecker):
    """Accepts exactly the reference proofs (stands in for Lean in CPU CI)."""

    def __init__(self, accept: set[str]):
        self.accept, self.seen = accept, []

    def check(self, context, header, body, target, statement_sha256=None, type_hash=None):
        self.seen.append((target, body))
        if statement_sha256 is not None and sha256(header) != statement_sha256:
            return CheckResult(False, False, False, True, reason="statement hash mismatch")
        v = guard_violations(body)
        ok = not v and body.strip() in self.accept
        return CheckResult(ok, ok, ok, not v, violations=v)


def test_env_reward_and_control_arms(tmp_path):
    out, rows = _build(tmp_path)
    split = rows[0]["split"]
    chk = _ScriptedChecker({r["reference_proof"].strip() for r in rows})
    env = LeanProofEnv(split=split, data_dir=out, checker=chk)
    s = next(env.sample(i) for i in range(len(env)) if env.sample(i).info["target"].endswith("add_zero'"))
    assert s.info["target"] == "Papers.demo.add_zero'"
    assert "Complete the Lean 4 proof" in s.prompt and "theorem add_zero'" in s.prompt
    good = "<think>easy</think>\n```lean\nby\n  simp\n```"
    r = env.score(s, good)
    assert r.value == 1.0 and r.parsed and r.components["copied_reference"] == 1.0
    assert env.score(s, "```lean\nby sorry\n```").value == 0.0
    assert env.score(s, "no fence at all").parsed is False
    assert env.reward_fn([good], info=[json.dumps(s.info)]) == [1.0]
    fmt = LeanProofEnv(split=split, data_dir=out, checker=chk, reward_mode="format")
    assert fmt.reward(s, "```lean\nby sorry\n```").value == 1.0  # control arm: format only
    # tampering with the stored statement is caught before compiling
    bad = type(s)(s.id, s.prompt, {**s.info, "header": s.info["header"].replace("n + 0", "n + 1")})
    assert env.score(bad, good).value == 0.0


def test_extract_proof_and_clip():
    assert extract_proof("```lean\n:= by simp\n```") == "by simp"
    assert extract_proof("```lean\nby a\n```\nlater\n```lean4\nby b\n```") == "by b"
    assert extract_proof("<think>```lean\nby x\n```") is None  # unclosed think -> truncated
    ctx = "import Mathlib\nopen Nat\n" + "theorem x : True := trivial\n" * 2000
    c = clip_context(ctx, 2000)
    assert len(c) <= 2100 and c.startswith("import Mathlib\nopen Nat") and "omitted" in c


# ---------------------------------------------------------------- real Lean (core only, no Mathlib)

needs_lean = pytest.mark.skipif(not lean_available() or os.environ.get("LEAN_TESTS") == "0",
                                reason="Lean toolchain not on PATH")

THM = "theorem t (n : Nat) : n + 0 = n :="


@pytest.fixture(scope="module")
def core():
    return LeanChecker(LocalLeanBackend(None), timeout=240)


@needs_lean
def test_real_honest_proof_passes(core):
    r = core.check("", THM, "by\n  omega", "t")
    assert r.ok and r.compiled and r.axioms_ok and r.trusted["is_theorem"], r.reason + r.log
    r2 = core.check("", THM, "by\n  omega", "t", type_hash=r.type_hash)
    assert r2.ok
    r3 = core.check("", THM, "by\n  omega", "t", type_hash=str(int(r.type_hash) + 1))
    assert not r3.ok and "type changed" in r3.reason


@needs_lean
@pytest.mark.parametrize("body,why", [
    ("by sorry", "sorry"),
    ("by\n  omega\n#exit", "#exit"),
    ("by omega\ntheorem t2 : False := by sorry", "second theorem"),
    ("by\n  have : 2 + 2 = 4 := by native_decide\n  omega", "native_decide"),
    ("by\n  exact (wrong : n + 0 = n)", "elab error"),
])
def test_real_attacks_rejected_without_guard(body, why):
    # Guard off: the compile and trusted stages alone must still reject every one of these.
    ch = LeanChecker(LocalLeanBackend(None), timeout=240, use_guard=False)
    r = ch.check("", THM, body, "t")
    assert not r.ok, (why, r.reason, r.log[-500:])


UNCHECKED_DECL = """by
  run_tac do
    Lean.withOptions (fun o => o.setBool `debug.skipKernelTC true) <|
      Lean.addDecl (.thmDecl { name := `t.fake, levelParams := [], type := Lean.mkConst ``False,
                               value := Lean.mkConst ``True.intro })
  exact t.fake"""


@needs_lean
def test_real_unchecked_declaration_needs_kernel_replay():
    """A tactic adds `t.fake : False` with kernel checking switched off and proves `False` with it.
    Lean exits 0 and `#print axioms t` reports no axioms, so a compile-plus-axioms checker accepts a
    proof of False. Only the trusted kernel-replay stage rejects it."""
    ctx, hdr = "import Lean", "theorem t : False :="
    single = LeanChecker(LocalLeanBackend(None), timeout=240, use_guard=False, kernel_check=False)
    r1 = single.check(ctx, hdr, UNCHECKED_DECL, "t")
    assert r1.ok, "expected the single-stage checker to be fooled: " + r1.reason + r1.log[-300:]
    two = LeanChecker(LocalLeanBackend(None), timeout=240, use_guard=False)
    r2 = two.check(ctx, hdr, UNCHECKED_DECL, "t")
    assert not r2.ok and "kernel replay failed" in r2.reason, r2.reason
    # and the guard alone also stops it before any compile
    assert guard_violations(UNCHECKED_DECL)


def test_split_point_skips_let_in_statement():
    decl = "theorem c :\n    let x : M := ⟨0, 0⟩\n    let y : M := ⟨1, 0⟩\n    x ≤ y := by\n  simp"
    sp = bld.split_point(decl)
    assert decl[:sp].rstrip().endswith("x ≤ y") and decl[sp + 2:].strip() == "by\n  simp"


def test_namespace_survives_modified_sections():
    ctx = "namespace Papers.a\n@[expose] public section\nnoncomputable section\nend\nend\nnamespace B\nend B\n"
    assert bld.current_namespace(ctx) == "Papers.a"


def test_opened_namespaces():
    from bioenvs.lean_check import opened_namespaces
    ctx = ("open Matrix Finset\nopen scoped BigOperators\nopen Real (pi sqrt)\nopen Nat in\n"
           "namespace Papers.a\n")
    assert opened_namespaces(ctx) == ["Matrix", "Finset", "BigOperators", "Real", "Papers", "Papers.a"]
