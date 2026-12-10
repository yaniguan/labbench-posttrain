"""Lean 4 proof checker used as a verifiable reward.

The policy never writes a theorem statement. It writes only the proof body that goes after `:=`.
The checker assembles the file itself (fixed context + fixed statement + candidate body), compiles it,
and accepts only if all of the following hold (fail-closed: any missing signal is a rejection):

1. Guard layer (static): the body contains no banned token (sorry, admit, native_decide, axiom,
   set_option, run_tac, macro/elab/syntax, #exit, new top-level commands, ...). See `BANNED`.
2. Compile layer: `lean` exits 0 and reports no `error` message and no "declaration uses 'sorry'".
3. Axiom layer: exactly one `#print axioms` result for the target constant is present (so `#exit` or a
   parse error that swallows the trailer is a rejection), and its axioms are a subset of
   {propext, Classical.choice, Quot.sound}. This catches `sorryAx`, `native_decide` auxiliary axioms
   (`Lean.ofReduceBool` / `*._native.*`), and any axiom added by meta code, even if layer 1 is bypassed.
4. Statement layer: the statement text comes from the task, never from the completion, and its sha256
   is recorded; the assembled file is re-hashed so a task file edited after building is detected.

Backends are pluggable: `LocalLeanBackend` runs `lake env lean` (or plain `lean` for core-only tasks)
in a project directory; `CommandBackend` pipes the file to any command (e.g. an ssh wrapper to a remote
machine that holds the Mathlib cache). Both return the same `CheckResult`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

# Options every formal-papers work sets in its lakefile ([leanOptions]); without them some proofs that
# rely on `maxSynthPendingDepth = 3` fail to elaborate. Passed to both `lean` invocations.
CORPUS_LEAN_OPTIONS = ("-DmaxSynthPendingDepth=3", "-DautoImplicit=false", "-DrelaxedAutoImplicit=false")

# Word-level tokens that are never allowed in a proof body. Matched outside identifiers, so
# `Nat.sorry_lemma`-style names are still rejected (fail-closed) but `admits` is not.
BANNED_WORDS = (
    # proof holes and unsound evaluation
    "sorry", "admit", "native_decide", "ofReduceBool", "ofReduceNat", "trustCompiler",
    "implemented_by", "extern", "unsafe", "partial", "opaque", "axiom",
    # meta-programming that can add declarations or change elaboration
    "run_tac", "run_cmd", "run_elab", "run_meta", "by_elab", "elab", "elab_rules", "macro",
    "macro_rules", "syntax", "notation", "infix", "infixl", "infixr", "prefix", "postfix",
    "declare_syntax_cat", "addDecl", "addAndCompile", "Environment", "unsafeCast",
    # escaping the theorem or changing global state
    "set_option", "theorem", "lemma", "def", "abbrev", "instance", "example", "structure",
    "class", "inductive", "namespace", "section", "end", "mutual", "attribute", "import",
    "open private", "export", "universe", "variable", "initialize", "builtin_initialize",
    "local", "scoped", "deriving", "omit", "include",
)
BANNED_SUBSTRINGS = ("#", "@[", "decide +native", "decide (config", "Lean.Elab", "Lean.Meta",
                     "Lean.Kernel", "Lean.Compiler", "debug.", "maxHeartbeats", "maxRecDepth")
# These are rejected even as the last component of a qualified name (`Lean.ofReduceBool`).
BANNED_QUALIFIED = frozenset({"sorry", "admit", "native_decide", "ofReduceBool", "ofReduceNat", "trustCompiler",
                              "implemented_by", "extern", "addDecl", "addAndCompile", "Environment", "unsafeCast"})
_WORD_RES = [(w, re.compile((r"(?<![\w'?!])" if w in BANNED_QUALIFIED else r"(?<![\w.'?!])")
                            + re.escape(w).replace(r"\ ", r"\s+") + r"(?![\w'?!])"))
             for w in BANNED_WORDS]

_AXIOMS_RE = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_NO_AXIOMS_RE = re.compile(r"'([^']+)' does not depend on any axioms")
_SORRY_RE = re.compile(r"declaration uses ['`]sorry['`]")
_ERROR_RE = re.compile(r"^\S*:\d+:\d+: error", re.M)


_OPEN_SKIP = frozenset({"scoped", "hiding", "renaming", "in", "private", "open"})


def opened_namespaces(context: str) -> list[str]:
    """Namespaces whose scoped syntax is active at the end of `context` (over-approximation: every
    `open` and every prefix of every `namespace`). Used only to make the parse gate accept scoped
    notation such as `Cᵀ` after `open Matrix`."""
    out: list[str] = []
    for ln in context.splitlines():
        m = re.match(r"^\s*open\s+(.*)$", ln)
        if m and not re.search(r"\bin\s*$", m.group(1)):
            text = re.sub(r"\([^)]*\)", " ", m.group(1).split("--")[0])
            out += [t for t in text.split() if t not in _OPEN_SKIP and re.match(r"^[A-Za-z_][\w.']*$", t)]
        m = re.match(r"^namespace\s+(\S+)", ln)
        if m:
            parts = m.group(1).split(".")
            out += [".".join(parts[: i + 1]) for i in range(len(parts))]
    seen: set[str] = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def guard_violations(body: str) -> list[str]:
    """Return the banned tokens found in a proof body (empty list = clean)."""
    hits = [w for w, rx in _WORD_RES if rx.search(body)]
    hits += [s for s in BANNED_SUBSTRINGS if s in body]
    if "\x00" in body:
        hits.append("NUL")
    return hits


def normalize_body(body: str) -> str:
    """Indent a candidate body so it stays inside the theorem: every line gets two spaces."""
    body = body.strip("\n")
    lines = body.splitlines() or [""]
    if lines[0].lstrip().startswith("by") and len(lines) == 1:
        return lines[0].strip()
    return "\n".join(("  " + ln) if ln.strip() else "" for ln in lines)


def assemble(context: str, header: str, body: str, target: str) -> str:
    """context + fixed statement header (ending in ':=') + indented body + axiom trailer."""
    header = header.rstrip()
    if not header.endswith(":="):
        raise ValueError("header must end with ':='")
    return (f"{context.rstrip()}\n\n{header}\n{normalize_body(body)}\n\n"
            f"#print axioms {target}\n")


@dataclass
class CheckResult:
    ok: bool
    compiled: bool
    axioms_ok: bool
    guard_ok: bool
    axioms: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    n_errors: int = 0
    timed_out: bool = False
    seconds: float = 0.0
    reason: str = ""
    log: str = ""
    trusted: dict | None = None
    type_hash: str | None = None

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["log"] = d["log"][-4000:]
        return d


def parse_lean_output(out: str, target: str, returncode: int) -> tuple[bool, bool, list[str], int, str]:
    """-> (compiled, axioms_ok, axioms, n_errors, reason). Fail-closed on a missing axiom line."""
    n_err = len(_ERROR_RE.findall(out))
    short = target.split(".")[-1]
    found: list[list[str]] = []
    for m in _AXIOMS_RE.finditer(out):
        if m.group(1).split(".")[-1] == short:
            found.append([a.strip() for a in m.group(2).split(",") if a.strip()])
    for m in _NO_AXIOMS_RE.finditer(out):
        if m.group(1).split(".")[-1] == short:
            found.append([])
    compiled = (returncode == 0 and n_err == 0 and not _SORRY_RE.search(out)
                and "to interrupt Lean" not in out)  # `#exit` stops elaboration early
    if len(found) != 1:
        return compiled, False, [], n_err, f"expected 1 axiom report for {target}, got {len(found)}"
    axioms = found[0]
    bad = [a for a in axioms if a not in STANDARD_AXIOMS]
    if not compiled:
        return False, not bad, axioms, n_err, "compile failed" if n_err or returncode else "sorry warning"
    if bad:
        return True, False, axioms, n_err, "non-standard axioms: " + ", ".join(bad)
    return True, True, axioms, n_err, "ok"


TRUSTED_CHECK = Path(__file__).resolve().parents[1] / "lean" / "TrustedCheck.lean"


def _run(cmd: list[str], cwd: str | None, timeout: float, stdin: str | None = None) -> tuple[int, str, bool]:
    try:
        p = subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or ""), False
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        return -9, out.decode(errors="replace") if isinstance(out, bytes) else str(out), True


class LeanBackend:
    trusted = False  # True if the backend can run the kernel-replay stage

    def run(self, source: str, timeout: float, target: str = "", body: str = "", opens: str = "") -> dict:
        """-> {"rc", "log", "timed_out", "trusted": dict | None}"""
        raise NotImplementedError


class LocalLeanBackend(LeanBackend):
    """Two processes per check, both inside `project_dir` (a Lake project with the needed deps), or with
    plain `lean` when `project_dir` is None (core-Lean tasks only):

    1. `lean -o cand.olean cand.lean` compiles the assembled file (this process elaborates model code;
       its output is used only for the compile verdict and diagnostics);
    2. `lean --run TrustedCheck.lean cand.olean <target> <body>` is the trusted stage: it never elaborates
       the candidate, replays its constants through the kernel and reports axioms and the type hash.
    """

    trusted = True

    def __init__(self, project_dir: str | os.PathLike | None = None, lean_cmd: list[str] | None = None,
                 trusted_cmd: list[str] | None = None, lean_options: tuple[str, ...] = CORPUS_LEAN_OPTIONS):
        self.project_dir = Path(project_dir) if project_dir else None
        self.lean_options = list(lean_options)
        if lean_cmd is not None:
            self.cmd = lean_cmd
        elif self.project_dir is not None:
            self.cmd = [find_tool("lake"), "env", "lean"]
        else:
            self.cmd = [find_tool("lean")]
        exe = os.environ.get("LEAN_TRUSTED_CHECK_EXE")
        self.trusted_cmd = trusted_cmd or ([exe] if exe else self.cmd + ["--run", str(TRUSTED_CHECK)])

    def run(self, source: str, timeout: float, target: str = "", body: str = "", opens: str = "") -> dict:
        # Lean requires the input file to sit under its working directory, so the scratch dir lives
        # inside the Lake project (or is itself the cwd for core-only checks).
        work = tempfile.mkdtemp(prefix=".leanchk_", dir=str(self.project_dir) if self.project_dir else None)
        cwd = str(self.project_dir) if self.project_dir else work
        try:
            rel = os.path.relpath(work, cwd)
            src = os.path.join(rel, "Cand.lean")
            olean = os.path.join(rel, "Cand.olean")
            body_file = os.path.join(rel, "body.txt")
            Path(os.path.join(cwd, src)).write_text(source, encoding="utf-8")
            Path(os.path.join(cwd, body_file)).write_text(body, encoding="utf-8")
            t0 = time.time()
            rc, log, timed_out = _run(self.cmd + self.lean_options + ["-o", olean, src], cwd, timeout)
            out = {"rc": rc, "log": log, "timed_out": timed_out, "trusted": None}
            if timed_out or not os.path.exists(os.path.join(cwd, olean)) or not target:
                return out
            remaining = max(5.0, timeout - (time.time() - t0))
            trc, tlog, ttimed = _run(self.trusted_cmd + [olean, target, body_file, opens], cwd, remaining)
            line = next((ln for ln in reversed(tlog.splitlines()) if ln.startswith("{")), "")
            try:
                out["trusted"] = json.loads(line) if line else {"ok": False, "reason": "no trusted output"}
            except json.JSONDecodeError:
                out["trusted"] = {"ok": False, "reason": "bad trusted output"}
            if ttimed:
                out["trusted"] = {"ok": False, "reason": "trusted stage timeout"}
            return out
        finally:
            shutil.rmtree(work, ignore_errors=True)


class CommandBackend(LeanBackend):
    """Compile-only backend: pipes the assembled file on stdin to `cmd`, e.g.
    ["ssh", "host", "cd proj && lake env lean --stdin"]. No kernel-replay stage, so the verdict rests on
    the guard layer and the `#print axioms` trailer; use it for evaluation, prefer LocalLeanBackend for RL."""

    def __init__(self, cmd: list[str]):
        self.cmd = cmd

    def run(self, source: str, timeout: float, target: str = "", body: str = "", opens: str = "") -> dict:
        rc, log, timed_out = _run(self.cmd, None, timeout, stdin=source)
        return {"rc": rc, "log": log, "timed_out": timed_out, "trusted": None}


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    cand = Path.home() / ".elan" / "bin" / name
    if cand.is_file():
        return str(cand)
    raise FileNotFoundError(f"{name} not found; install elan (https://github.com/leanprover/elan)")


def lean_available() -> bool:
    try:
        find_tool("lean")
        return True
    except FileNotFoundError:
        return False


class LeanChecker:
    """Binary, fail-closed proof checker. `ok` requires every enabled layer to pass."""

    def __init__(self, backend: LeanBackend, timeout: float = 180.0, use_guard: bool = True,
                 kernel_check: bool = True):
        self.backend, self.timeout, self.use_guard = backend, timeout, use_guard
        self.kernel_check = kernel_check and backend.trusted

    def check(self, context: str, header: str, body: str, target: str,
              statement_sha256: str | None = None, type_hash: str | None = None) -> CheckResult:
        t0 = time.time()
        if statement_sha256 is not None and sha256(header) != statement_sha256:
            return CheckResult(False, False, False, True, reason="statement hash mismatch",
                               seconds=time.time() - t0)
        violations = guard_violations(body)
        if self.use_guard and violations:
            return CheckResult(False, False, False, False, violations=violations,
                               reason="banned tokens: " + ", ".join(violations), seconds=time.time() - t0)
        src = assemble(context, header, body, target)
        res = self.backend.run(src, self.timeout, target=target if self.kernel_check else "", body=body,
                               opens=",".join(opened_namespaces(context)))
        log, guard_ok = res["log"], not violations
        if res["timed_out"]:
            return CheckResult(False, False, False, guard_ok, violations=violations, timed_out=True,
                               reason="timeout", seconds=time.time() - t0, log=log)
        compiled, axioms_ok, axioms, n_err, reason = parse_lean_output(log, target, res["rc"])
        r = CheckResult(compiled and axioms_ok, compiled, axioms_ok, guard_ok, axioms=axioms,
                        violations=violations, n_errors=n_err, reason=reason, log=log)
        if self.kernel_check:
            t = res.get("trusted") or {"ok": False, "reason": "trusted stage did not run"}
            r.trusted = t
            if not t.get("ok"):
                r.ok, r.axioms_ok = False, False
                r.reason = r.reason if not r.compiled else "trusted: " + str(t.get("reason"))
            else:
                axioms = [str(a) for a in t.get("axioms", [])]
                bad = [a for a in axioms if a not in STANDARD_AXIOMS]
                r.axioms, r.axioms_ok = axioms, not bad
                fails = []
                if bad:
                    fails.append("non-standard axioms: " + ", ".join(bad))
                if not t.get("parsed"):
                    fails.append("body is not exactly one term")
                if not t.get("is_theorem"):
                    fails.append("target is not a theorem")
                if type_hash is not None and str(t.get("type_hash")) != str(type_hash):
                    fails.append("statement type changed")
                r.type_hash = str(t.get("type_hash"))
                r.ok = r.compiled and not fails
                if fails:
                    r.reason = "; ".join(fails)
        r.seconds = time.time() - t0
        return r


def full_target(namespace: str, name: str) -> str:
    """Fully qualified constant name of a theorem declared as `name` inside `namespace`."""
    if name.startswith("_root_."):
        return name[len("_root_."):]
    return f"{namespace}.{name}" if namespace else name


def checker_from_env() -> LeanChecker | None:
    """LEAN_CHECK_PROJECT=<lake project dir> (two-stage, kernel replay) or LEAN_CHECK_CMD='<json list>'
    (compile-only remote) selects a backend."""
    cmd = os.environ.get("LEAN_CHECK_CMD")
    if cmd:
        return LeanChecker(CommandBackend(json.loads(cmd)))
    proj = os.environ.get("LEAN_CHECK_PROJECT")
    if proj:
        return LeanChecker(LocalLeanBackend(proj))
    return None
