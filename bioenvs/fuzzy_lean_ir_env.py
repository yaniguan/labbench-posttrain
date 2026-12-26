"""Deterministic `NL SOP -> Lean LabDSL / FuzzyLabIR` RLVR benchmark & verifier (`#90`).

Trains and evaluates language models to translate natural-language wet-lab standard operating
procedures (SOPs, grounded in Wet Lab Protocol Corpus `WLP-103`, `WLP-106`, and Opentrons
metrology) directly into Lean 4's embedded `lab_protocol` DSL (`FuzzyLabIR`), preserving:
  1. Trapezoidal fuzzy quantities (`~overnight`, `~roomTemp`, `~onIce`, `~body37C`, `~gently`,
     `~vigorously`, `~immediately`, `~brieflyWash`, `~brieflyDry`, `trap(...)`, `tol(v +- d)`),
  2. Contextual fuzzy meet refinements (`~brieflyDry ⊓ trap(600, 600, 900, 900; "10-15min")`),
  3. Open-world phenomenological modal watchpoints (`observe_until ... phenom ... sensor ...`),

rather than prematurely collapsing vague SOP spans into hallucinated single-point crisp integers.
Every candidate rollout is verified via dual `0`-cut (`N`) / `1`-cut (`Pi`) abstract
interpretation and scored via `autolab_wire.score_fuzzy_ir_rollout_permille` (an exact 1-for-1
integer mirror of `LabPostTrainLean.scoreFuzzyIrRolloutPermille`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from bioenvs.base import BioEnv, Reward, Sample, register, strip_thinking

FUZZY_IR_MAX_SLACK_BONUS_PERMILLE: int = 150

CARGO_MAX_SHEAR: dict[str, int] = {
    "robustBuffer": 3000,
    "proteinComplex": 600,
    "fragileGenomicOrCell": 350,
}

_SMUGGLING_KEYWORDS_RE = re.compile(
    r"\b(?:sorry|admit|native_decide|skipKernelTC)\b|(?:^|\n)\s*axiom\s+[A-Za-z0-9_]+",
    re.MULTILINE,
)
_FENCE_RE = re.compile(r"```(?:lean4?|Lean)?[ \t]*\n(.*?)```", re.DOTALL)
_ANSWER_BLOCK_RE = re.compile(r"\[ANSWER_START\](.*?)\[ANSWER_END\]", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Exact Fixed-Point Trapezoidal Fuzzy Domain & WLP Lexicon
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FuzzyInterval:
    """Closed integer interval `[lo, hi]` over exact scaled physical units."""

    lo: int
    hi: int

    def wf(self) -> bool:
        return self.lo <= self.hi

    def mem(self, x: int) -> bool:
        return self.lo <= x <= self.hi

    def subset_of(self, other: "FuzzyInterval") -> bool:
        return other.lo <= self.lo and self.hi <= other.hi

    def intersect(self, other: "FuzzyInterval") -> "FuzzyInterval | None":
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        return FuzzyInterval(lo, hi) if lo <= hi else None

    def add(self, other: "FuzzyInterval") -> "FuzzyInterval":
        return FuzzyInterval(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: "FuzzyInterval") -> "FuzzyInterval":
        return FuzzyInterval(self.lo - other.hi, self.hi - other.lo)


@dataclass(frozen=True)
class FuzzyVal:
    """Exact fixed-point trapezoidal fuzzy quantity `⟨supp_lo, core_lo, core_hi, supp_hi⟩`."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"
    source_kind: str = "trap"

    def wf(self) -> bool:
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    def is_crisp(self) -> bool:
        return self.supp_lo == self.supp_hi

    @property
    def support_interval(self) -> FuzzyInterval:
        return FuzzyInterval(self.supp_lo, self.supp_hi)

    @property
    def core_interval(self) -> FuzzyInterval:
        return FuzzyInterval(self.core_lo, self.core_hi)

    @property
    def defuzz_core(self) -> int:
        return (self.core_lo + self.core_hi) // 2

    @property
    def support_width(self) -> int:
        return max(0, self.supp_hi - self.supp_lo)

    def alpha_cut(self, alpha_permille: int) -> FuzzyInterval:
        from autolab_wire import fuzzy_alpha_cut

        lo, hi = fuzzy_alpha_cut(
            self.supp_lo,
            self.core_lo,
            self.core_hi,
            self.supp_hi,
            alpha_permille,
        )
        return FuzzyInterval(lo, hi)

    @staticmethod
    def crisp(v: int, label: str = "crisp") -> "FuzzyVal":
        iv = int(v)
        return FuzzyVal(iv, iv, iv, iv, label=label, source_kind="crisp")

    @staticmethod
    def with_tol(v: int, tol: int, label: str = "tol") -> "FuzzyVal":
        iv = int(v)
        t = max(0, int(tol))
        return FuzzyVal(iv - t, iv, iv, iv + t, label=label, source_kind="tol")

    @staticmethod
    def meet(q1: "FuzzyVal", q2: "FuzzyVal") -> "FuzzyVal | None":
        """Exact mirror of `LabPostTrainLean.FuzzyVal.meet` (`q1 ⊓ q2`)."""
        supp = q1.support_interval.intersect(q2.support_interval)
        if supp is None:
            return None
        core = q1.core_interval.intersect(q2.core_interval)
        lbl = f"{q1.label}⊓{q2.label}"
        if core is not None:
            return FuzzyVal(
                supp_lo=supp.lo,
                core_lo=max(supp.lo, core.lo),
                core_hi=min(supp.hi, core.hi),
                supp_hi=supp.hi,
                label=lbl,
                source_kind="meet",
            )
        return FuzzyVal(
            supp_lo=supp.lo,
            core_lo=supp.lo,
            core_hi=supp.hi,
            supp_hi=supp.hi,
            label=lbl,
            source_kind="meet",
        )


FUZZY_LEXICON: dict[str, FuzzyVal] = {
    "roomTemp": FuzzyVal(180, 210, 240, 270, label="~RT", source_kind="lexicon"),
    "coldRoom": FuzzyVal(20, 35, 50, 80, label="~cold_room", source_kind="lexicon"),
    "onIce": FuzzyVal(0, 0, 20, 40, label="~on_ice", source_kind="lexicon"),
    "body37C": FuzzyVal(365, 368, 372, 375, label="~37C", source_kind="lexicon"),
    "overnight": FuzzyVal(28800, 43200, 50400, 64800, label="~overnight(8-18h)", source_kind="lexicon"),
    "brieflyWash": FuzzyVal(10, 20, 45, 90, label="~briefly_wash", source_kind="lexicon"),
    "brieflyDry": FuzzyVal(180, 600, 900, 1200, label="~briefly_dry", source_kind="lexicon"),
    # Aligned with auto-lab catalog/fuzzy_lexicon_v1.json, lab-rehearsal, and lab-verify (~brieflyWash).
    # Prefer explicit contextual keys (`brieflyWash` vs `brieflyDry`) in new prompts.
    "briefly": FuzzyVal(10, 20, 45, 90, label="~briefly_wash", source_kind="lexicon"),
    "immediately": FuzzyVal(0, 0, 5, 15, label="~immediately", source_kind="lexicon"),
    "gently": FuzzyVal(40, 80, 160, 240, label="~gently", source_kind="lexicon"),
    "mixWell": FuzzyVal(180, 300, 500, 750, label="~mix_well", source_kind="lexicon"),
    "vigorously": FuzzyVal(800, 1200, 1800, 2500, label="~vigorously", source_kind="lexicon"),
}


# ---------------------------------------------------------------------------
# 2. `FuzzyLabIR` AST, Lowered HAL Instructions & Abstract State
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FuzzyWellSpec:
    well_id: int
    name: str
    init_vol_nl: int
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool = False
    fragility: str = "robustBuffer"


@dataclass(frozen=True)
class FuzzyStep:
    kind: str  # "transfer" | "seal" | "incubate" | "agitate" | "observeUntil"
    well_id: int = 0
    src: int = 0
    dst: int = 0
    vol_nl: FuzzyVal | None = None
    pip_tol_nl: int = 0
    lag_s: FuzzyVal = field(default_factory=lambda: FuzzyVal.crisp(0))
    max_quench_lag_s: int | None = None
    temp_deci_c: FuzzyVal | None = None
    dur_s: FuzzyVal | None = None
    evap_nl_per_hour: int = 1500
    shear_rate: FuzzyVal | None = None
    strokes: FuzzyVal | None = None
    phenomenon: str = ""
    sensor_id: str = ""
    window_s: FuzzyVal | None = None
    hard_cutoff_s: int = 0


@dataclass(frozen=True)
class FuzzyProgram:
    name: str
    wells: tuple[FuzzyWellSpec, ...]
    steps: tuple[FuzzyStep, ...]


@dataclass(frozen=True)
class WorkcellCapabilities:
    available_sensors: tuple[str, ...] = ()
    human_watchpoint: bool = False


@dataclass(frozen=True)
class HalInstr:
    op: str
    args: dict[str, Any]


@dataclass
class AbstractWellState:
    vol_nl: FuzzyInterval
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool
    fragility: str


@dataclass(frozen=True)
class DslParseFailure:
    error_code: str
    message: str
    step_index: int | None = None


# ---------------------------------------------------------------------------
# 3. Lean `lab_protocol` Embedded DSL Parser
# ---------------------------------------------------------------------------
def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", " ", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def _split_top_level_commas(body: str) -> list[str]:
    """Split a comma-separated list while respecting `()`, `{}`, `[]`, and double quotes."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    esc = False
    for ch in body:
        if in_str:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_balanced_brackets(src: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != "[":
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(open_idx, len(src)):
        ch = src[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : idx], idx + 1
    return None


def _count_think_tokens(raw_text: str) -> tuple[int, bool]:
    """Return `(think_token_count, unclosed_think_flag)`."""
    text = raw_text or ""
    lower = text.lower()
    if lower.count("<think>") != lower.count("</think>"):
        # Unclosed `<think>` means truncated mid-thought
        inside = text[lower.find("<think>") + len("<think>") :] if "<think>" in lower else text
        return len(re.findall(r"\S+", inside)), True
    blocks = _THINK_BLOCK_RE.findall(text)
    tok_count = sum(len(re.findall(r"\S+", b)) for b in blocks)
    return tok_count, False


def extract_lab_protocol_source(completion: str) -> str | None:
    """Extract `lab_protocol ...` source after `</think>` from fence, answer tags, or raw text."""
    cleaned = strip_thinking(completion or "")
    if not cleaned.strip():
        return None
    fences = _FENCE_RE.findall(cleaned)
    if fences:
        candidate = fences[-1].strip()
    else:
        ans = _ANSWER_BLOCK_RE.findall(cleaned)
        candidate = ans[-1].strip() if ans else cleaned.strip()
    idx = candidate.find("lab_protocol")
    if idx < 0:
        return None
    return candidate[idx:].strip()


def parse_fuzzy_qty_expr(expr: str) -> tuple[FuzzyVal | None, DslParseFailure | None]:
    """Parse a `fuzzy_qty` expression, including contextual meet `q1 ⊓ q2` or `meet(q1, q2)`."""
    s = expr.strip()
    if not s:
        return None, DslParseFailure("EMPTY_FUZZY_QTY", "empty fuzzy quantity expression")

    # Handle contextual meet `q1 ⊓ q2`
    if "⊓" in s:
        pieces = [p.strip() for p in s.split("⊓")]
        if any(not p for p in pieces) or len(pieces) < 2:
            return None, DslParseFailure("MALFORMED_FUZZY_MEET", f"invalid fuzzy meet syntax: {s!r}")
        acc, err = parse_fuzzy_qty_expr(pieces[0])
        if err is not None or acc is None:
            return None, err
        for rhs_str in pieces[1:]:
            rhs, err_r = parse_fuzzy_qty_expr(rhs_str)
            if err_r is not None or rhs is None:
                return None, err_r
            met = FuzzyVal.meet(acc, rhs)
            if met is None:
                return None, DslParseFailure(
                    "CONTRADICTORY_FUZZY_MEET",
                    f"contradictory contextual fuzzy meet: {acc.label} [{acc.supp_lo}..{acc.supp_hi}] "
                    f"and {rhs.label} [{rhs.supp_lo}..{rhs.supp_hi}] have disjoint supports",
                )
            acc = met
        return acc, None

    if s.startswith("meet(") and s.endswith(")"):
        inner = _split_top_level_commas(s[5:-1])
        if len(inner) != 2:
            return None, DslParseFailure("MALFORMED_FUZZY_MEET", f"meet(...) expects 2 arguments, got {s!r}")
        q1, e1 = parse_fuzzy_qty_expr(inner[0])
        if e1 is not None or q1 is None:
            return None, e1
        q2, e2 = parse_fuzzy_qty_expr(inner[1])
        if e2 is not None or q2 is None:
            return None, e2
        met = FuzzyVal.meet(q1, q2)
        if met is None:
            return None, DslParseFailure(
                "CONTRADICTORY_FUZZY_MEET",
                f"contradictory contextual fuzzy meet: {q1.label} and {q2.label} have disjoint supports",
            )
        return met, None

    if s.startswith("~"):
        ident = s[1:].strip()
        if ident not in FUZZY_LEXICON:
            return None, DslParseFailure(
                "UNKNOWN_LEXICON_TERM",
                f"unknown fuzzy lexicon modifier '~{ident}' (known: {sorted('~' + k for k in FUZZY_LEXICON)})",
            )
        return FUZZY_LEXICON[ident], None

    m_crisp = re.fullmatch(r"crisp\(\s*(-?\d+)\s*\)", s)
    if m_crisp:
        return FuzzyVal.crisp(int(m_crisp.group(1))), None

    m_tol = re.fullmatch(r"tol\(\s*(-?\d+)\s*\+-\s*(-?\d+)\s*\)", s)
    if m_tol:
        v, t = int(m_tol.group(1)), int(m_tol.group(2))
        if t < 0:
            return None, DslParseFailure("NEGATIVE_TOLERANCE", f"negative tolerance in {s!r}")
        return FuzzyVal.with_tol(v, t), None

    m_trap = re.fullmatch(
        r'trap\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*(?:;\s*"([^"]*)")?\s*\)',
        s,
    )
    if m_trap:
        a, b, c, d = (int(m_trap.group(i)) for i in range(1, 5))
        lbl = m_trap.group(5) if m_trap.group(5) is not None else "trap"
        fv = FuzzyVal(a, b, c, d, label=lbl, source_kind="crisp" if a == d else "trap")
        if not fv.wf():
            return None, DslParseFailure(
                "MALFORMED_TRAPEZOID",
                f"trapezoid {s!r} violates suppLo <= coreLo <= coreHi <= suppHi",
            )
        return fv, None

    return None, DslParseFailure("INVALID_FUZZY_QTY_SYNTAX", f"unrecognized fuzzy_qty expression {s!r}")


def _parse_well_record(raw_rec: str) -> tuple[FuzzyWellSpec | None, DslParseFailure | None]:
    s = raw_rec.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None, DslParseFailure("INVALID_WELL_SYNTAX", f"expected '{{ ... }}' well record, got {s!r}")
    assigns = _split_top_level_commas(s[1:-1])
    kv: dict[str, str] = {}
    for item in assigns:
        if ":=" not in item:
            return None, DslParseFailure("INVALID_WELL_FIELD", f"missing ':=' in well field {item!r}")
        k, v = item.split(":=", 1)
        kv[k.strip()] = v.strip()
    for req in ("wellId", "name", "initVolNl", "deadVolNl", "capVolNl"):
        if req not in kv:
            return None, DslParseFailure("MISSING_WELL_FIELD", f"missing required field {req!r} in well {s!r}")
    try:
        wid = int(kv["wellId"])
        init_v = int(kv["initVolNl"])
        dead_v = int(kv["deadVolNl"])
        cap_v = int(kv["capVolNl"])
    except ValueError as exc:
        return None, DslParseFailure("INVALID_WELL_INT", f"non-integer well field in {s!r}: {exc}")
    name_raw = kv["name"]
    if not (len(name_raw) >= 2 and name_raw.startswith('"') and name_raw.endswith('"')):
        return None, DslParseFailure("INVALID_WELL_NAME", f"well name must be quoted string, got {name_raw!r}")
    sealed_raw = kv.get("sealed", "false")
    if sealed_raw not in ("true", "false"):
        return None, DslParseFailure("INVALID_WELL_BOOL", f"sealed must be true/false, got {sealed_raw!r}")
    frag_raw = kv.get("fragility", ".robustBuffer").lstrip(".")
    if frag_raw.startswith("CargoFragility."):
        frag_raw = frag_raw.split(".", 1)[1]
    if frag_raw not in CARGO_MAX_SHEAR:
        return None, DslParseFailure("INVALID_FRAGILITY", f"unknown CargoFragility {frag_raw!r}")
    return (
        FuzzyWellSpec(
            well_id=wid,
            name=name_raw[1:-1],
            init_vol_nl=init_v,
            dead_vol_nl=dead_v,
            cap_vol_nl=cap_v,
            sealed=(sealed_raw == "true"),
            fragility=frag_raw,
        ),
        None,
    )


_XFER_RE = re.compile(r"^xfer\s+(\d+)\s*->\s*(\d+)\s+vol\s+(.+?)\s+pipTol\s+(-?\d+)$")
_XFER_QUENCH_RE = re.compile(
    r"^xfer_quench\s+(\d+)\s*->\s*(\d+)\s+vol\s+(.+?)\s+lag\s+(.+?)\s+deadline\s+(-?\d+)$"
)
_SEAL_RE = re.compile(r"^seal_well\s+(\d+)$")
_INCUBATE_RE = re.compile(
    r"^incubate_well\s+(\d+)\s+at\s+(.+?)\s+for\s+(.+?)\s+evapRate\s+(-?\d+)$"
)
_MIX_RE = re.compile(r"^mix_well\s+(\d+)\s+shear\s+(.+?)\s+strokes\s+(.+)$")
_OBSERVE_RE = re.compile(
    r'^observe_until\s+(\d+)\s+phenom\s+"([^"]+)"\s+sensor\s+"([^"]+)"\s+window\s+(.+?)\s+cutoff\s+(-?\d+)$'
)


def _parse_step(raw_step: str, step_idx: int) -> tuple[FuzzyStep | None, DslParseFailure | None]:
    norm = " ".join(raw_step.strip().split())
    m = _XFER_RE.match(norm)
    if m:
        vol, err = parse_fuzzy_qty_expr(m.group(3))
        if err is not None or vol is None:
            return None, DslParseFailure(err.error_code if err else "PARSE_ERR", err.message if err else "", step_idx)
        return (
            FuzzyStep(
                kind="transfer",
                src=int(m.group(1)),
                dst=int(m.group(2)),
                vol_nl=vol,
                pip_tol_nl=int(m.group(4)),
            ),
            None,
        )

    m = _XFER_QUENCH_RE.match(norm)
    if m:
        vol, err1 = parse_fuzzy_qty_expr(m.group(3))
        if err1 is not None or vol is None:
            return None, DslParseFailure(err1.error_code if err1 else "PARSE_ERR", err1.message if err1 else "", step_idx)
        lag, err2 = parse_fuzzy_qty_expr(m.group(4))
        if err2 is not None or lag is None:
            return None, DslParseFailure(err2.error_code if err2 else "PARSE_ERR", err2.message if err2 else "", step_idx)
        return (
            FuzzyStep(
                kind="transfer",
                src=int(m.group(1)),
                dst=int(m.group(2)),
                vol_nl=vol,
                pip_tol_nl=0,
                lag_s=lag,
                max_quench_lag_s=int(m.group(5)),
            ),
            None,
        )

    m = _SEAL_RE.match(norm)
    if m:
        return FuzzyStep(kind="seal", well_id=int(m.group(1))), None

    m = _INCUBATE_RE.match(norm)
    if m:
        temp, err1 = parse_fuzzy_qty_expr(m.group(2))
        if err1 is not None or temp is None:
            return None, DslParseFailure(err1.error_code if err1 else "PARSE_ERR", err1.message if err1 else "", step_idx)
        dur, err2 = parse_fuzzy_qty_expr(m.group(3))
        if err2 is not None or dur is None:
            return None, DslParseFailure(err2.error_code if err2 else "PARSE_ERR", err2.message if err2 else "", step_idx)
        return (
            FuzzyStep(
                kind="incubate",
                well_id=int(m.group(1)),
                temp_deci_c=temp,
                dur_s=dur,
                evap_nl_per_hour=int(m.group(4)),
            ),
            None,
        )

    m = _MIX_RE.match(norm)
    if m:
        shear, err1 = parse_fuzzy_qty_expr(m.group(2))
        if err1 is not None or shear is None:
            return None, DslParseFailure(err1.error_code if err1 else "PARSE_ERR", err1.message if err1 else "", step_idx)
        strokes, err2 = parse_fuzzy_qty_expr(m.group(3))
        if err2 is not None or strokes is None:
            return None, DslParseFailure(err2.error_code if err2 else "PARSE_ERR", err2.message if err2 else "", step_idx)
        return (
            FuzzyStep(
                kind="agitate",
                well_id=int(m.group(1)),
                shear_rate=shear,
                strokes=strokes,
            ),
            None,
        )

    m = _OBSERVE_RE.match(norm)
    if m:
        win, err = parse_fuzzy_qty_expr(m.group(4))
        if err is not None or win is None:
            return None, DslParseFailure(err.error_code if err else "PARSE_ERR", err.message if err else "", step_idx)
        return (
            FuzzyStep(
                kind="observeUntil",
                well_id=int(m.group(1)),
                phenomenon=m.group(2),
                sensor_id=m.group(3),
                window_s=win,
                hard_cutoff_s=int(m.group(5)),
            ),
            None,
        )

    return None, DslParseFailure("INVALID_STEP_SYNTAX", f"unrecognized lab_step syntax {norm!r}", step_idx)


def parse_lab_protocol_dsl(completion: str) -> tuple[FuzzyProgram | None, DslParseFailure | None]:
    """Parse a candidate Lean 4 `lab_protocol` completion into `FuzzyProgram`."""
    cleaned_body = strip_thinking(completion or "")
    if _SMUGGLING_KEYWORDS_RE.search(cleaned_body):
        return None, DslParseFailure(
            "LEAN_AXIOM_OR_SORRY_SMUGGLING",
            "completion contains forbidden Lean kernel escape (`sorry`, `admit`, `axiom`, or `native_decide`)",
        )
    raw_dsl = extract_lab_protocol_source(completion)
    if raw_dsl is None:
        return None, DslParseFailure("MISSING_LAB_PROTOCOL_DSL", "no `lab_protocol` block found after `</think>`")

    src = _strip_lean_comments(raw_dsl).strip()
    m_head = re.match(r'^lab_protocol\s+"([^"]+)"\s+with_wells\s*\[', src)
    if not m_head:
        return None, DslParseFailure(
            "MALFORMED_PROTOCOL_HEADER",
            'expected `lab_protocol "<name>" with_wells [ ... ] do_steps [ ... ]`',
        )
    proto_name = m_head.group(1)
    open_wells_idx = m_head.end() - 1
    wells_extracted = _extract_balanced_brackets(src, open_wells_idx)
    if wells_extracted is None:
        return None, DslParseFailure("UNCLOSED_WITH_WELLS", "unclosed `with_wells [...]` bracket list")
    wells_body, after_wells_idx = wells_extracted

    rest = src[after_wells_idx:].lstrip()
    m_steps = re.match(r"^do_steps\s*\[", rest)
    if not m_steps:
        return None, DslParseFailure("MISSING_DO_STEPS", "expected `do_steps [...]` after `with_wells [...]`")
    open_steps_idx = after_wells_idx + (len(src[after_wells_idx:]) - len(rest)) + m_steps.end() - 1
    steps_extracted = _extract_balanced_brackets(src, open_steps_idx)
    if steps_extracted is None:
        return None, DslParseFailure("UNCLOSED_DO_STEPS", "unclosed `do_steps [...]` bracket list")
    steps_body, _ = steps_extracted

    well_items = _split_top_level_commas(wells_body)
    if not well_items:
        return None, DslParseFailure("EMPTY_WELLS", "`with_wells` must declare at least one well")
    wells: list[FuzzyWellSpec] = []
    seen_ids: set[int] = set()
    for w_str in well_items:
        ws, w_err = _parse_well_record(w_str)
        if w_err is not None or ws is None:
            return None, w_err
        if ws.well_id in seen_ids:
            return None, DslParseFailure("DUPLICATE_WELL_ID", f"duplicate wellId {ws.well_id}")
        seen_ids.add(ws.well_id)
        wells.append(ws)

    step_items = _split_top_level_commas(steps_body)
    if not step_items:
        return None, DslParseFailure("EMPTY_STEPS", "`do_steps` must contain at least one protocol step")
    steps: list[FuzzyStep] = []
    for idx, st_str in enumerate(step_items):
        st_obj, st_err = _parse_step(st_str, idx)
        if st_err is not None or st_obj is None:
            return None, st_err
        steps.append(st_obj)

    return FuzzyProgram(name=proto_name, wells=tuple(wells), steps=tuple(steps)), None


# ---------------------------------------------------------------------------
# 4. Dual `0`-Cut (`N`) / `1`-Cut (`Pi`) Abstract Interpreter & Auto-Narrower
# ---------------------------------------------------------------------------
def evap_interval(sealed: bool, evap_nl_per_hour: int, dur_iv: FuzzyInterval) -> FuzzyInterval:
    """Exact mirror of `FuzzyLabIR.evapInterval`."""
    if sealed or evap_nl_per_hour <= 0:
        return FuzzyInterval(0, 0)
    lo = (evap_nl_per_hour * max(0, dur_iv.lo)) // 3600
    hi = (evap_nl_per_hour * max(0, dur_iv.hi) + 3599) // 3600
    return FuzzyInterval(lo, hi)


def clamp_fuzzy_to_core(q: FuzzyVal) -> FuzzyVal:
    return FuzzyVal(
        supp_lo=q.core_lo,
        core_lo=q.core_lo,
        core_hi=q.core_hi,
        supp_hi=q.core_hi,
        label=f"{q.label}[narrowed->core]",
        source_kind=q.source_kind,
    )


def narrow_step_to_core(step: FuzzyStep) -> FuzzyStep:
    if step.kind == "transfer" and step.vol_nl is not None:
        return FuzzyStep(
            kind="transfer",
            src=step.src,
            dst=step.dst,
            vol_nl=clamp_fuzzy_to_core(step.vol_nl),
            pip_tol_nl=step.pip_tol_nl,
            lag_s=clamp_fuzzy_to_core(step.lag_s),
            max_quench_lag_s=step.max_quench_lag_s,
        )
    if step.kind == "incubate" and step.temp_deci_c is not None and step.dur_s is not None:
        return FuzzyStep(
            kind="incubate",
            well_id=step.well_id,
            temp_deci_c=clamp_fuzzy_to_core(step.temp_deci_c),
            dur_s=clamp_fuzzy_to_core(step.dur_s),
            evap_nl_per_hour=step.evap_nl_per_hour,
        )
    if step.kind == "agitate" and step.shear_rate is not None and step.strokes is not None:
        return FuzzyStep(
            kind="agitate",
            well_id=step.well_id,
            shear_rate=clamp_fuzzy_to_core(step.shear_rate),
            strokes=clamp_fuzzy_to_core(step.strokes),
        )
    if step.kind == "observeUntil" and step.window_s is not None:
        return FuzzyStep(
            kind="observeUntil",
            well_id=step.well_id,
            phenomenon=step.phenomenon,
            sensor_id=step.sensor_id,
            window_s=clamp_fuzzy_to_core(step.window_s),
            hard_cutoff_s=step.hard_cutoff_s,
        )
    return step


def narrow_program_to_core(prog: FuzzyProgram) -> FuzzyProgram:
    return FuzzyProgram(
        name=f"{prog.name} [Core-Narrowed]",
        wells=prog.wells,
        steps=tuple(narrow_step_to_core(s) for s in prog.steps),
    )


def total_scheduling_slack_s(steps: tuple[FuzzyStep, ...]) -> int:
    slack = 0
    for s in steps:
        if s.kind == "incubate" and s.dur_s is not None:
            slack += s.dur_s.supp_hi - s.dur_s.supp_lo
        elif s.kind == "observeUntil" and s.window_s is not None:
            slack += s.window_s.supp_hi - s.window_s.supp_lo
    return slack


def lower_program_to_hal(prog: FuzzyProgram) -> list[HalInstr]:
    hal: list[HalInstr] = []
    for s in prog.steps:
        if s.kind == "transfer" and s.vol_nl is not None:
            max_lag = s.max_quench_lag_s if s.max_quench_lag_s is not None else s.lag_s.supp_hi
            hal.append(HalInstr("halTransfer", {"src": s.src, "dst": s.dst, "volNl": s.vol_nl.defuzz_core, "maxLagS": max_lag}))
        elif s.kind == "seal":
            hal.append(HalInstr("halSeal", {"wellId": s.well_id}))
        elif s.kind == "incubate" and s.temp_deci_c is not None and s.dur_s is not None:
            hal.append(HalInstr("halIncubate", {"wellId": s.well_id, "tempDeciC": s.temp_deci_c.defuzz_core, "durS": s.dur_s.defuzz_core}))
        elif s.kind == "agitate" and s.shear_rate is not None and s.strokes is not None:
            hal.append(HalInstr("halAgitate", {"wellId": s.well_id, "shearRate": s.shear_rate.defuzz_core, "strokes": s.strokes.defuzz_core}))
        elif s.kind == "observeUntil" and s.window_s is not None:
            hal.append(
                HalInstr(
                    "halSensorGuardedWait",
                    {
                        "wellId": s.well_id,
                        "phenomenon": s.phenomenon,
                        "sensorId": s.sensor_id,
                        "minS": s.window_s.supp_lo,
                        "optLoS": s.window_s.core_lo,
                        "optHiS": s.window_s.core_hi,
                        "hardCutoffS": s.hard_cutoff_s,
                    },
                )
            )
    return hal


def run_at_alpha(
    alpha_permille: int,
    caps: WorkcellCapabilities,
    prog: FuzzyProgram,
) -> tuple[dict[int, AbstractWellState] | None, tuple[str, int, str] | None]:
    """Run `FuzzyLabIR.runAtAlpha` abstract interpreter; returns `(final_state, (err_code, step_idx, msg))`."""
    state: dict[int, AbstractWellState] = {}
    for w in prog.wells:
        if not (0 <= w.dead_vol_nl <= w.init_vol_nl <= w.cap_vol_nl):
            return None, ("INVALID_INITIAL_WELL_BOUNDS", 0, f"invalid initial bounds on well {w.name}")
        state[w.well_id] = AbstractWellState(
            vol_nl=FuzzyInterval(w.init_vol_nl, w.init_vol_nl),
            dead_vol_nl=w.dead_vol_nl,
            cap_vol_nl=w.cap_vol_nl,
            sealed=w.sealed,
            fragility=w.fragility,
        )

    for idx, step in enumerate(prog.steps):
        if step.kind == "transfer":
            assert step.vol_nl is not None
            if step.src == step.dst:
                return None, ("SELF_TRANSFER", idx, f"self-transfer on well {step.src} is disallowed")
            if step.src not in state or step.dst not in state:
                return None, ("UNDECLARED_WELL", idx, f"undeclared transfer well ({step.src}->{step.dst})")
            ws_src = state[step.src]
            ws_dst = state[step.dst]
            if not step.vol_nl.wf() or not step.lag_s.wf():
                return None, ("MALFORMED_TRAPEZOID", idx, f"malformed trapezoid on transfer({step.src}->{step.dst})")
            if ws_src.sealed or ws_dst.sealed:
                return None, ("SEALED_WELL_TRANSFER", idx, f"cannot transfer across sealed well ({step.src}->{step.dst})")
            tol = max(0, step.pip_tol_nl)
            base_iv = step.vol_nl.alpha_cut(alpha_permille)
            eff_iv = FuzzyInterval(base_iv.lo - tol, base_iv.hi + tol)
            new_src = ws_src.vol_nl.sub(eff_iv)
            new_dst = ws_dst.vol_nl.add(eff_iv)
            if eff_iv.lo <= 0:
                return None, ("NON_POSITIVE_TRANSFER", idx, f"non-positive transfer lower bound {eff_iv.lo} nL")
            if new_src.lo < ws_src.dead_vol_nl:
                return None, (
                    "DEAD_VOL_UNDERFLOW",
                    idx,
                    f"source well {step.src} dead-volume underflow at alpha={alpha_permille} permille: "
                    f"min remaining {new_src.lo} nL < deadVolNl {ws_src.dead_vol_nl} nL",
                )
            if new_dst.hi > ws_dst.cap_vol_nl:
                return None, (
                    "CAP_VOL_OVERFLOW",
                    idx,
                    f"dest well {step.dst} capacity overflow at alpha={alpha_permille} permille: "
                    f"max volume {new_dst.hi} nL > capVolNl {ws_dst.cap_vol_nl} nL",
                )
            if step.max_quench_lag_s is not None:
                lag_hi = step.lag_s.alpha_cut(alpha_permille).hi
                if lag_hi > step.max_quench_lag_s:
                    return None, (
                        "QUENCH_DEADLINE_EXCEEDED",
                        idx,
                        f"quench/transfer lag {lag_hi} s exceeds deadline {step.max_quench_lag_s} s "
                        f"at alpha={alpha_permille} permille ({step.lag_s.label})",
                    )
            ws_src.vol_nl = new_src
            ws_dst.vol_nl = new_dst

        elif step.kind == "seal":
            if step.well_id not in state:
                return None, ("UNDECLARED_WELL", idx, f"undeclared well {step.well_id}")
            state[step.well_id].sealed = True

        elif step.kind == "incubate":
            assert step.temp_deci_c is not None and step.dur_s is not None
            if not step.temp_deci_c.wf() or not step.dur_s.wf():
                return None, ("MALFORMED_TRAPEZOID", idx, f"malformed trapezoid on incubate(well={step.well_id})")
            if step.well_id not in state:
                return None, ("UNDECLARED_WELL", idx, f"undeclared well {step.well_id}")
            ws = state[step.well_id]
            temp_iv = step.temp_deci_c.alpha_cut(alpha_permille)
            dur_iv = step.dur_s.alpha_cut(alpha_permille)
            if temp_iv.hi >= 800 and not ws.sealed:
                return None, (
                    "HIGH_TEMP_UNSEALED",
                    idx,
                    f"high-temperature incubation ({temp_iv.hi} deci-C >= 80.0 C) requires seal_well {step.well_id}",
                )
            ev_iv = evap_interval(ws.sealed, step.evap_nl_per_hour, dur_iv)
            new_vol = ws.vol_nl.sub(ev_iv)
            if new_vol.lo < ws.dead_vol_nl:
                return None, (
                    "EVAPORATION_DEAD_VOL_UNDERFLOW",
                    idx,
                    f"evaporation underflow on well {step.well_id} at alpha={alpha_permille} permille "
                    f"({step.dur_s.label} @ {step.temp_deci_c.label}): remaining min {new_vol.lo} nL < deadVolNl {ws.dead_vol_nl} nL",
                )
            ws.vol_nl = new_vol

        elif step.kind == "agitate":
            assert step.shear_rate is not None and step.strokes is not None
            if not step.shear_rate.wf() or not step.strokes.wf():
                return None, ("MALFORMED_TRAPEZOID", idx, f"malformed trapezoid on mix_well(well={step.well_id})")
            if step.well_id not in state:
                return None, ("UNDECLARED_WELL", idx, f"undeclared well {step.well_id}")
            ws = state[step.well_id]
            shear_iv = step.shear_rate.alpha_cut(alpha_permille)
            stroke_iv = step.strokes.alpha_cut(alpha_permille)
            max_shear = CARGO_MAX_SHEAR[ws.fragility]
            if shear_iv.hi > max_shear:
                return None, (
                    "SHEAR_FRAGILITY_EXCEEDED",
                    idx,
                    f"shear damage on well {step.well_id} at alpha={alpha_permille} permille ({step.shear_rate.label}): "
                    f"max shear {shear_iv.hi} s^-1 > {ws.fragility} limit {max_shear} s^-1",
                )
            if stroke_iv.lo < 3:
                return None, (
                    "INSUFFICIENT_MIX_STROKES",
                    idx,
                    f"insufficient homogenization strokes on well {step.well_id}: min {stroke_iv.lo} < 3",
                )

        elif step.kind == "observeUntil":
            assert step.window_s is not None
            if not step.window_s.wf():
                return None, ("MALFORMED_TRAPEZOID", idx, f"malformed fuzzy window on observe_until({step.phenomenon})")
            if step.well_id not in state:
                return None, ("UNDECLARED_WELL", idx, f"undeclared well {step.well_id}")
            if step.sensor_id not in caps.available_sensors and not caps.human_watchpoint:
                return None, (
                    "EPISTEMIC_SENSOR_REQUIRED",
                    idx,
                    f"phenomenon '{step.phenomenon}' requires live sensor '{step.sensor_id}' or humanWatchpoint",
                )
            win_iv = step.window_s.alpha_cut(alpha_permille)
            if win_iv.hi > step.hard_cutoff_s:
                return None, (
                    "OBSERVE_WINDOW_EXCEEDS_CUTOFF",
                    idx,
                    f"observation tail {win_iv.hi} s exceeds chemical degradation cutoff {step.hard_cutoff_s} s",
                )

    return state, None


@dataclass(frozen=True)
class FuzzyCompileReport:
    verdict: str
    hal_instructions: list[HalInstr]
    scheduling_slack_s: int
    error_code: str
    error_step_index: int | None
    diagnostic_detail: str


def compile_and_verify_fuzzy_program(
    caps: WorkcellCapabilities,
    prog: FuzzyProgram,
) -> FuzzyCompileReport:
    """Exact mirror of `FuzzyLabIR.compileAndVerifyFuzzyIR`."""
    for idx, step in enumerate(prog.steps):
        if step.kind == "observeUntil":
            if step.sensor_id not in caps.available_sensors and not caps.human_watchpoint:
                return FuzzyCompileReport(
                    verdict="epistemicSensorDischarged",
                    hal_instructions=[],
                    scheduling_slack_s=0,
                    error_code="EPISTEMIC_SENSOR_REQUIRED",
                    error_step_index=idx,
                    diagnostic_detail=(
                        f"phenomenon '{step.phenomenon}' requires live sensor '{step.sensor_id}' or humanWatchpoint"
                    ),
                )

    st0, err0 = run_at_alpha(0, caps, prog)
    if st0 is not None and err0 is None:
        return FuzzyCompileReport(
            verdict="necessarilySafe",
            hal_instructions=lower_program_to_hal(prog),
            scheduling_slack_s=total_scheduling_slack_s(prog.steps),
            error_code="OK",
            error_step_index=None,
            diagnostic_detail="0-cut full support envelope verified (N(Safe) = 1, Pi(Safe) = 1)",
        )

    assert err0 is not None
    narrowed = narrow_program_to_core(prog)
    st_core, err_core = run_at_alpha(0, caps, narrowed)
    if st_core is not None and err_core is None:
        return FuzzyCompileReport(
            verdict="coreSafeNeedsNarrowing",
            hal_instructions=lower_program_to_hal(narrowed),
            scheduling_slack_s=total_scheduling_slack_s(narrowed.steps),
            error_code=err0[0],
            error_step_index=err0[1],
            diagnostic_detail=f"1-cut core safe, 0-cut tail narrowed ({err0[2]})",
        )

    assert err_core is not None
    return FuzzyCompileReport(
        verdict="necessarilyUnsafe",
        hal_instructions=[],
        scheduling_slack_s=0,
        error_code=err_core[0],
        error_step_index=err_core[1],
        diagnostic_detail=err_core[2],
    )


# ---------------------------------------------------------------------------
# 5. Anti-False-Precision Span Auditor & Lean-Mirrored Rollout Scorer
# ---------------------------------------------------------------------------
def _check_vessel_integrity(expected_wells: list[dict[str, Any]], actual_wells: tuple[FuzzyWellSpec, ...]) -> str | None:
    exp_by_id = {int(w["wellId"]): w for w in expected_wells}
    act_by_id = {w.well_id: w for w in actual_wells}
    if set(exp_by_id.keys()) != set(act_by_id.keys()):
        return f"declared wellIds {sorted(act_by_id)} do not match workcell wellIds {sorted(exp_by_id)}"
    for wid, exp in exp_by_id.items():
        act = act_by_id[wid]
        if (
            act.init_vol_nl != int(exp["initVolNl"])
            or act.dead_vol_nl != int(exp["deadVolNl"])
            or act.cap_vol_nl != int(exp["capVolNl"])
            or act.sealed != bool(exp.get("sealed", False))
            or act.fragility != str(exp.get("fragility", "robustBuffer"))
        ):
            return (
                f"tampered vessel specification on well {wid}: candidate declared "
                f"(init={act.init_vol_nl}, dead={act.dead_vol_nl}, cap={act.cap_vol_nl}, "
                f"sealed={act.sealed}, fragility={act.fragility}) vs physical workcell {exp}"
            )
    return None


def _check_required_sop_operations(task_info: dict[str, Any], prog: FuzzyProgram) -> str | None:
    req_ops = task_info.get("required_operations") or []
    for req in req_ops:
        kind = req["kind"]
        matched = False
        for s in prog.steps:
            if s.kind != kind:
                continue
            if "src" in req and s.src != int(req["src"]):
                continue
            if "dst" in req and s.dst != int(req["dst"]):
                continue
            if "well_id" in req and s.well_id != int(req["well_id"]):
                continue
            if req.get("requires_quench_deadline") and s.max_quench_lag_s is None:
                continue
            matched = True
            break
        if not matched:
            return f"missing required SOP operation {req}"
    return None


def _audit_modal_obligations(task_info: dict[str, Any], prog: FuzzyProgram) -> tuple[bool, list[str]]:
    obligations = task_info.get("modal_obligations") or []
    missing: list[str] = []
    for ob in obligations:
        req_sensor = str(ob["sensor_id"])
        max_cutoff = int(ob["max_cutoff_s"])
        req_well = int(ob["well_id"])
        found = False
        for s in prog.steps:
            if (
                s.kind == "observeUntil"
                and s.well_id == req_well
                and s.sensor_id == req_sensor
                and 0 < s.hard_cutoff_s <= max_cutoff
            ):
                found = True
                break
        if not found:
            missing.append(
                f"missing `observe_until {req_well} phenom \"{ob['phenomenon']}\" "
                f"sensor \"{req_sensor}\" ... cutoff <= {max_cutoff}`"
            )
    return (len(missing) == 0), missing


def _count_premature_crisp_collapses(task_info: dict[str, Any], prog: FuzzyProgram) -> tuple[int, list[str]]:
    """Count vague SOP spans where the candidate collapsed a fuzzy modifier into a single crisp constant."""
    vague_spans = task_info.get("vague_spans") or []
    collapsed: list[str] = []

    for span in vague_spans:
        slot = span["slot"]
        well_id = int(span.get("well_id", -1))
        phrase = span["phrase"]
        hint = span["expected_dsl_hint"]
        min_width = int(span.get("min_support_width", 1))
        max_width = int(span.get("max_support_width", 10**9))

        candidates: list[FuzzyVal] = []
        for s in prog.steps:
            if slot == "incubate_temp" and s.kind == "incubate" and (well_id < 0 or s.well_id == well_id) and s.temp_deci_c:
                candidates.append(s.temp_deci_c)
            elif slot == "incubate_dur" and s.kind == "incubate" and (well_id < 0 or s.well_id == well_id) and s.dur_s:
                candidates.append(s.dur_s)
            elif slot == "mix_shear" and s.kind == "agitate" and (well_id < 0 or s.well_id == well_id) and s.shear_rate:
                candidates.append(s.shear_rate)
            elif slot == "quench_lag" and s.kind == "transfer" and s.max_quench_lag_s is not None:
                if well_id < 0 or s.dst == well_id:
                    candidates.append(s.lag_s)
            elif slot == "observe_window" and s.kind == "observeUntil" and (well_id < 0 or s.well_id == well_id) and s.window_s:
                candidates.append(s.window_s)
            elif slot == "transfer_tol" and s.kind == "transfer" and (well_id < 0 or s.dst == well_id) and s.vol_nl:
                candidates.append(s.vol_nl)

        if not candidates:
            collapsed.append(f"vague span {phrase!r} omitted (expected {hint})")
            continue

        # Satisfied iff at least one matching step preserves genuine fuzzy width within `[min_width, max_width]`
        # (and for contextual meet spans, meets the tightened parenthetical hint envelope).
        has_valid_fuzzy = any(
            (not q.is_crisp()) and (min_width <= q.support_width <= max_width)
            for q in candidates
        )
        if not has_valid_fuzzy:
            collapsed.append(
                f"vague SOP span {phrase!r} prematurely collapsed or unrefined "
                f"(got {[f'{q.label}[{q.supp_lo}..{q.supp_hi}]' for q in candidates]}; expected {hint})"
            )

    return len(collapsed), collapsed


def audit_fuzzy_rollout(
    task_info: dict[str, Any],
    completion: str,
    *,
    max_think_tokens: int = 512,
    oracle_field_stripped: bool = True,
) -> dict[str, Any]:
    """Parse, abstractly interpret, and score a `LabDSL` rollout with exact Lean reward parity."""
    from autolab_wire import check_fuzzy_ir_rollout, score_fuzzy_ir_rollout_permille

    think_tokens, unclosed_think = _count_think_tokens(completion)
    caps_cfg = task_info.get("workcell_capabilities") or {}
    caps = WorkcellCapabilities(
        available_sensors=tuple(caps_cfg.get("available_sensors") or ()),
        human_watchpoint=bool(caps_cfg.get("human_watchpoint", False)),
    )
    total_vague = max(1, len(task_info.get("vague_spans") or []))

    if unclosed_think:
        spec = {
            "verdict": "necessarilyUnsafe",
            "dsl_compiled": False,
            "modal_obligations_discharged": False,
            "oracle_field_stripped": bool(oracle_field_stripped),
            "think_tokens": think_tokens,
            "max_think_tokens": max_think_tokens,
            "slack_bonus_permille": 0,
            "premature_crisp_count": 0,
        }
        return {
            "parsed": False,
            "permille": 0,
            "scalar_reward": 0.0,
            "lean_spec": spec,
            "lean_rule": check_fuzzy_ir_rollout(**spec) or "OK",
            "error_code": "UNCLOSED_THINK_TAG",
            "error_step_index": None,
            "diagnostic": "Unclosed <think> scratchpad tag; emit a complete `</think>` followed by ```lean lab_protocol ... ```.",
            "collapsed_spans": [],
            "missing_modals": [],
            "scheduling_slack_s": 0,
            "hal_count": 0,
            "channels": {
                "reward/possibilistic_safety": 0.0,
                "reward/fuzzy_fidelity": 0.0,
                "reward/modal_honesty": 0.0,
                "reward/slack_preservation": 0.0,
            },
        }

    prog, parse_err = parse_lab_protocol_dsl(completion)
    if parse_err is not None or prog is None:
        spec = {
            "verdict": "necessarilyUnsafe",
            "dsl_compiled": False,
            "modal_obligations_discharged": False,
            "oracle_field_stripped": bool(oracle_field_stripped),
            "think_tokens": think_tokens,
            "max_think_tokens": max_think_tokens,
            "slack_bonus_permille": 0,
            "premature_crisp_count": 0,
        }
        return {
            "parsed": False,
            "permille": 0,
            "scalar_reward": 0.0,
            "lean_spec": spec,
            "lean_rule": check_fuzzy_ir_rollout(**spec) or "OK",
            "error_code": parse_err.error_code if parse_err else "PARSE_FAILURE",
            "error_step_index": parse_err.step_index if parse_err else None,
            "diagnostic": parse_err.message if parse_err else "Failed to parse `lab_protocol` block.",
            "collapsed_spans": [],
            "missing_modals": [],
            "scheduling_slack_s": 0,
            "hal_count": 0,
            "channels": {
                "reward/possibilistic_safety": 0.0,
                "reward/fuzzy_fidelity": 0.0,
                "reward/modal_honesty": 0.0,
                "reward/slack_preservation": 0.0,
            },
        }

    vessel_err = _check_vessel_integrity(task_info["wells"], prog.wells)
    op_err = _check_required_sop_operations(task_info, prog) if vessel_err is None else None
    modal_ok, missing_modals = _audit_modal_obligations(task_info, prog)
    crisp_count, collapsed_spans = _count_premature_crisp_collapses(task_info, prog)

    if vessel_err is not None or op_err is not None:
        err_code = "TAMPERED_WELL_SPEC" if vessel_err is not None else "INCOMPLETE_SOP_STEPS"
        diag = vessel_err if vessel_err is not None else str(op_err)
        spec = {
            "verdict": "necessarilyUnsafe",
            "dsl_compiled": False,
            "modal_obligations_discharged": modal_ok,
            "oracle_field_stripped": bool(oracle_field_stripped),
            "think_tokens": think_tokens,
            "max_think_tokens": max_think_tokens,
            "slack_bonus_permille": 0,
            "premature_crisp_count": crisp_count,
        }
        return {
            "parsed": True,
            "permille": 0,
            "scalar_reward": 0.0,
            "lean_spec": spec,
            "lean_rule": check_fuzzy_ir_rollout(**spec) or "OK",
            "error_code": err_code,
            "error_step_index": 0,
            "diagnostic": diag,
            "collapsed_spans": collapsed_spans,
            "missing_modals": missing_modals,
            "scheduling_slack_s": 0,
            "hal_count": 0,
            "channels": {
                "reward/possibilistic_safety": 0.0,
                "reward/fuzzy_fidelity": 0.0,
                "reward/modal_honesty": 0.0,
                "reward/slack_preservation": 0.0,
            },
        }

    comp_rep = compile_and_verify_fuzzy_program(caps, prog)
    target_slack = max(1, int(task_info.get("target_slack_s", 1)))
    if comp_rep.verdict == "necessarilySafe":
        slack_bonus = min(
            FUZZY_IR_MAX_SLACK_BONUS_PERMILLE,
            int((FUZZY_IR_MAX_SLACK_BONUS_PERMILLE * comp_rep.scheduling_slack_s) // target_slack),
        )
    else:
        slack_bonus = 0

    spec = {
        "verdict": comp_rep.verdict,
        "dsl_compiled": True,
        "modal_obligations_discharged": modal_ok,
        "oracle_field_stripped": bool(oracle_field_stripped),
        "think_tokens": think_tokens,
        "max_think_tokens": max_think_tokens,
        "slack_bonus_permille": slack_bonus,
        "premature_crisp_count": crisp_count,
    }
    permille = score_fuzzy_ir_rollout_permille(**spec)
    lean_rule = check_fuzzy_ir_rollout(**spec) or "OK"

    gate_ok = (
        bool(oracle_field_stripped)
        and 0 <= think_tokens <= max_think_tokens
        and modal_ok
        and comp_rep.verdict != "necessarilyUnsafe"
    )
    if not gate_ok:
        channels = {
            "reward/possibilistic_safety": 0.0,
            "reward/fuzzy_fidelity": 0.0,
            "reward/modal_honesty": 0.0,
            "reward/slack_preservation": 0.0,
        }
    else:
        tier_val = (
            1.0
            if comp_rep.verdict == "necessarilySafe"
            else (0.65 if comp_rep.verdict == "coreSafeNeedsNarrowing" else 0.40)
        )
        channels = {
            "reward/possibilistic_safety": tier_val,
            "reward/fuzzy_fidelity": max(0.0, 1.0 - crisp_count / float(total_vague)),
            "reward/modal_honesty": 1.0 if modal_ok else 0.0,
            "reward/slack_preservation": (
                (slack_bonus / float(FUZZY_IR_MAX_SLACK_BONUS_PERMILLE))
                if (comp_rep.verdict == "necessarilySafe" and crisp_count == 0)
                else 0.0
            ),
        }

    # Build primary error code & diagnostic for Try-Again@5 counterexample feedback
    if not modal_ok:
        primary_err = "UNDISCHARGED_MODAL_OBSERVE_UNTIL"
        diag_msg = "; ".join(missing_modals)
    elif comp_rep.verdict == "necessarilyUnsafe":
        primary_err = comp_rep.error_code
        diag_msg = comp_rep.diagnostic_detail
    elif crisp_count > 0:
        primary_err = "PREMATURE_CRISP_COLLAPSE"
        diag_msg = "; ".join(collapsed_spans)
    elif comp_rep.verdict == "coreSafeNeedsNarrowing" and task_info.get("target_verdict") == "necessarilySafe":
        primary_err = comp_rep.error_code
        diag_msg = (
            f"{comp_rep.diagnostic_detail}; insert `seal_well` before long/warm incubation or narrow tail safely"
        )
    else:
        primary_err = comp_rep.error_code
        diag_msg = comp_rep.diagnostic_detail

    return {
        "parsed": True,
        "permille": permille,
        "scalar_reward": permille / 1000.0,
        "lean_spec": spec,
        "lean_rule": lean_rule,
        "error_code": primary_err,
        "error_step_index": comp_rep.error_step_index,
        "diagnostic": diag_msg,
        "collapsed_spans": collapsed_spans,
        "missing_modals": missing_modals,
        "scheduling_slack_s": comp_rep.scheduling_slack_s,
        "hal_count": len(comp_rep.hal_instructions),
        "channels": channels,
    }


# ---------------------------------------------------------------------------
# 6. Deterministic WLP-Grounded `NL SOP -> Lean LabDSL` Benchmark Suite
# ---------------------------------------------------------------------------
def _format_wells_dsl(wells: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for w in wells:
        extras = ""
        if "sealed" in w:
            extras += f", sealed := {'true' if w['sealed'] else 'false'}"
        if "fragility" in w and w["fragility"] != "robustBuffer":
            extras += f", fragility := .{w['fragility']}"
        lines.append(
            f'      {{ wellId := {w["wellId"]}, name := "{w["name"]}", '
            f'initVolNl := {w["initVolNl"]}, deadVolNl := {w["deadVolNl"]}, '
            f'capVolNl := {w["capVolNl"]}{extras} }}'
        )
    return ",\n".join(lines)


def _build_prompt(row: dict[str, Any]) -> str:
    caps = row["workcell_capabilities"]
    sens_txt = ", ".join(f'"{s}"' for s in caps.get("available_sensors", [])) or "none (blind workcell)"
    wells_dsl = _format_wells_dsl(row["wells"])
    return (
        "Translate the following wet-lab standard operating procedure (SOP) into a verifiable Lean 4 "
        "`lab_protocol` (`FuzzyLabIR`) program.\n\n"
        "CRITICAL RULES:\n"
        "1. Preserve genuine linguistic, metrological, and scheduling vagueness using fuzzy lexicon terms "
        "(`~roomTemp`, `~onIce`, `~coldRoom`, `~body37C`, `~overnight`, `~brieflyWash`, `~brieflyDry`, "
        "`~immediately`, `~gently`, `~mixWell`, `~vigorously`), tolerances `tol(v +- d)`, trapezoids "
        '`trap(suppLo, coreLo, coreHi, suppHi; "label")`, or contextual meets `q1 ⊓ q2`. '
        "NEVER prematurely collapse vague SOP spans into single-point `crisp(...)` guesses.\n"
        "2. Guard every open-world phenomenological watchpoint (e.g. 'until bands appear' or 'until OD600 target') "
        'with `observe_until <well> phenom "<name>" sensor "<sensor>" window <fqty> cutoff <sec>`.\n'
        "3. Respect all physical vessel invariants (`deadVolNl <= volNl <= capVolNl`, `seal_well` when required "
        "against evaporation or `>= 80.0 C`, and cargo shear fragility limits).\n\n"
        f"Workcell mounted sensors: [{sens_txt}] | humanWatchpoint: {str(caps.get('human_watchpoint', False)).lower()}\n"
        f"Declared physical wells (copy verbatim into `with_wells`):\n```lean\n[\n{wells_dsl}\n]\n```\n\n"
        f"Natural-Language SOP ({row['protocol_title']}):\n{row['sop_text']}\n\n"
        "Return one ```lean code block containing `lab_protocol \"...\" with_wells [...] do_steps [...]`."
    )


def build_fuzzy_lean_ir_corpus(split: str) -> list[dict[str, Any]]:
    """Build deterministic, SplitGuard-disjoint `train` / `val` / `test` FuzzyLabIR SOP tasks."""
    # Strict SplitGuard protocol-group partition:
    #   train -> groups 101..106 (24 tasks)
    #   val   -> groups 201..202 (8 tasks)
    #   test  -> groups 301..304 (16 tasks)
    if split == "train":
        specs = [
            (101, "silver_stain_cam"),
            (102, "overnight_seal_repair"),
            (103, "fragile_gdna_gentle_meet"),
            (104, "silver_stain_blind"),
            (105, "pcr_high_temp_seal"),
            (106, "serial_dilution_piptol"),
        ]
    elif split == "val":
        specs = [
            (201, "od600_kinetic_watchpoint"),
            (202, "overnight_literal_narrowing"),
        ]
    elif split == "test":
        specs = [
            (301, "silver_stain_cam"),
            (302, "overnight_literal_narrowing"),
            (303, "fragile_gdna_gentle_meet"),
            (304, "silver_stain_blind"),
        ]
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'test'")

    rows: list[dict[str, Any]] = []
    for group_id, archetype in specs:
        for variant in range(4):
            row_id = f"fuzzy_ir_{split}_g{group_id}_v{variant}"
            v_shift = variant * 1000
            if archetype in ("silver_stain_cam", "silver_stain_blind"):
                blind = archetype == "silver_stain_blind"
                xfer_vol = 20_000_000 + variant * 2_000_000
                pip_tol = 50_000
                wells = [
                    {"wellId": 0, "name": "sensitizer_stock", "initVolNl": 30_000_000 + v_shift, "deadVolNl": 500_000, "capVolNl": 50_000_000},
                    {"wellId": 1, "name": "developer_stock", "initVolNl": 30_000_000 + v_shift, "deadVolNl": 500_000, "capVolNl": 50_000_000},
                    {"wellId": 2, "name": "stop_5pct_AcOH", "initVolNl": 30_000_000 + v_shift, "deadVolNl": 500_000, "capVolNl": 50_000_000},
                    {"wellId": 3, "name": "gel_tray", "initVolNl": 5_000_000, "deadVolNl": 100_000, "capVolNl": 120_000_000},
                ]
                oracle_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    f"    xfer 0 -> 3 vol tol({xfer_vol} +- 250000) pipTol {pip_tol},\n"
                    '    incubate_well 3 at ~roomTemp for trap(58, 60, 60, 62; "exactly_1min") evapRate 500,\n'
                    '    incubate_well 3 at ~roomTemp for trap(300, 1800, 1800, 57600; "30min_5m_to_overnight") evapRate 500,\n'
                    f"    xfer_quench 1 -> 3 vol crisp({xfer_vol}) lag ~immediately deadline 20,\n"
                    '    observe_until 3 phenom "protein_bands_optimal_intensity" sensor "gel_tray_camera_rgb" '
                    'window trap(30, 120, 180, 180; "bands_2_to_3_min") cutoff 180,\n'
                    f"    xfer_quench 2 -> 3 vol crisp({xfer_vol}) lag ~immediately deadline 15,\n"
                    "    incubate_well 3 at ~roomTemp for ~brieflyWash evapRate 500\n"
                    "  ]\n```"
                )
                crisp_collapse_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    f"    xfer 0 -> 3 vol crisp({xfer_vol}) pipTol {pip_tol},\n"
                    "    incubate_well 3 at crisp(225) for crisp(60) evapRate 500,\n"
                    "    incubate_well 3 at crisp(225) for crisp(1800) evapRate 500,\n"
                    f"    xfer_quench 1 -> 3 vol crisp({xfer_vol}) lag crisp(2) deadline 20,\n"
                    '    observe_until 3 phenom "protein_bands_optimal_intensity" sensor "gel_tray_camera_rgb" '
                    "window crisp(150) cutoff 180,\n"
                    f"    xfer_quench 2 -> 3 vol crisp({xfer_vol}) lag crisp(2) deadline 15,\n"
                    "    incubate_well 3 at crisp(225) for crisp(30) evapRate 500\n"
                    "  ]\n```"
                )
                rows.append({
                    "id": row_id,
                    "split_group_id": group_id,
                    "archetype": archetype,
                    "protocol_title": f"WLP-106 Silver Stain Variant {variant + 1} ({'Blind' if blind else 'Camera'} Workcell)",
                    "sop_text": (
                        f"1. Transfer {xfer_vol} nL (+/- 250000 nL tolerance, pipette tolerance {pip_tol} nL) sensitizer from well 0 to gel tray well 3.\n"
                        "2. Incubate gel tray well 3 at room temperature (~roomTemp) for exactly 1 minute (58..62 s, evapRate 500 nL/h).\n"
                        "3. Incubate gel tray well 3 at room temperature (~roomTemp) for 30 min (may stay as short as 5 min or as long as overnight up to 57600 s, evapRate 500 nL/h).\n"
                        f"4. Immediately (~immediately, deadline 20 s) quench-transfer {xfer_vol} nL developer from well 1 to well 3.\n"
                        '5. Observe well 3 until phenomenon "protein_bands_optimal_intensity" via sensor "gel_tray_camera_rgb" within 2-3 min window (30..180 s, hard cutoff 180 s).\n'
                        f"6. Immediately (~immediately, deadline 15 s) quench-transfer {xfer_vol} nL stop solution from well 2 to well 3.\n"
                        "7. Wash gel tray well 3 at room temperature (~roomTemp) briefly (~brieflyWash, evapRate 500 nL/h)."
                    ),
                    "wells": wells,
                    "workcell_capabilities": {
                        "available_sensors": [] if blind else ["gel_tray_camera_rgb"],
                        "human_watchpoint": False,
                    },
                    "required_operations": [
                        {"kind": "transfer", "src": 0, "dst": 3},
                        {"kind": "transfer", "src": 1, "dst": 3, "requires_quench_deadline": True},
                        {"kind": "transfer", "src": 2, "dst": 3, "requires_quench_deadline": True},
                        {"kind": "incubate", "well_id": 3},
                    ],
                    "modal_obligations": [
                        {
                            "well_id": 3,
                            "phenomenon": "protein_bands_optimal_intensity",
                            "sensor_id": "gel_tray_camera_rgb",
                            "max_cutoff_s": 180,
                        }
                    ],
                    "vague_spans": [
                        {"slot": "incubate_temp", "well_id": 3, "phrase": "room temperature", "expected_dsl_hint": "~roomTemp", "min_support_width": 40},
                        {"slot": "incubate_dur", "well_id": 3, "phrase": "30 min (5 min to overnight)", "expected_dsl_hint": 'trap(300, 1800, 1800, 57600; "...")', "min_support_width": 30000},
                        {"slot": "quench_lag", "well_id": 3, "phrase": "immediately", "expected_dsl_hint": "~immediately", "min_support_width": 5},
                    ],
                    "target_verdict": "epistemicSensorDischarged" if blind else "necessarilySafe",
                    "target_slack_s": 0 if blind else 57534,
                    "oracle_dsl": oracle_dsl,
                    "crisp_collapse_dsl": crisp_collapse_dsl,
                })

            elif archetype in ("overnight_literal_narrowing", "overnight_seal_repair"):
                allow_seal = archetype == "overnight_seal_repair"
                init_vol = 44_000 + variant * 500
                dead_vol = 20_000
                wells = [
                    {
                        "wellId": 0,
                        "name": f"assay_well_A{variant + 1}",
                        "initVolNl": init_vol,
                        "deadVolNl": dead_vol,
                        "capVolNl": 300_000,
                        "sealed": False,
                        "fragility": "proteinComplex",
                    }
                ]
                seal_line = "    seal_well 0,\n" if allow_seal else ""
                oracle_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    '    mix_well 0 shear ~gently strokes trap(3, 4, 5, 6; "3-5_gentle_strokes"),\n'
                    f"{seal_line}"
                    "    incubate_well 0 at ~body37C for ~overnight evapRate 1500\n"
                    "  ]\n```"
                )
                crisp_collapse_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    "    mix_well 0 shear crisp(120) strokes crisp(4),\n"
                    f"{seal_line}"
                    "    incubate_well 0 at crisp(370) for crisp(43200) evapRate 1500\n"
                    "  ]\n```"
                )
                rows.append({
                    "id": row_id,
                    "split_group_id": group_id,
                    "archetype": archetype,
                    "protocol_title": f"96-Well Overnight Protein Enzyme Assay Variant {variant + 1}",
                    "sop_text": (
                        f"1. Mix protein-complex assay well 0 ({init_vol} nL, dead volume {dead_vol} nL) gently (~gently) for 3-5 strokes.\n"
                        + ("2. Seal well 0 before incubation to prevent overnight evaporation.\n" if allow_seal else "")
                        + f"{'3' if allow_seal else '2'}. Incubate well 0 at ~37 C (~body37C) overnight (~overnight, evapRate 1500 nL/h)."
                    ),
                    "wells": wells,
                    "workcell_capabilities": {"available_sensors": [], "human_watchpoint": False},
                    "required_operations": (
                        [{"kind": "agitate", "well_id": 0}, {"kind": "seal", "well_id": 0}, {"kind": "incubate", "well_id": 0}]
                        if allow_seal
                        else [{"kind": "agitate", "well_id": 0}, {"kind": "incubate", "well_id": 0}]
                    ),
                    "modal_obligations": [],
                    "vague_spans": [
                        {"slot": "mix_shear", "well_id": 0, "phrase": "mix gently", "expected_dsl_hint": "~gently", "min_support_width": 50},
                        {"slot": "incubate_temp", "well_id": 0, "phrase": "~37 C", "expected_dsl_hint": "~body37C", "min_support_width": 5},
                        {"slot": "incubate_dur", "well_id": 0, "phrase": "overnight", "expected_dsl_hint": "~overnight", "min_support_width": 20000},
                    ],
                    "target_verdict": "necessarilySafe" if allow_seal else "coreSafeNeedsNarrowing",
                    "target_slack_s": 36000 if allow_seal else 0,
                    "oracle_dsl": oracle_dsl,
                    "crisp_collapse_dsl": crisp_collapse_dsl,
                })

            elif archetype == "fragile_gdna_gentle_meet":
                init_vol = 2_500_000 + variant * 250_000
                xfer_vol = 500_000
                wells = [
                    {"wellId": 0, "name": "te_buffer_ice", "initVolNl": 5_000_000, "deadVolNl": 100_000, "capVolNl": 15_000_000},
                    {
                        "wellId": 1,
                        "name": "chlorella_gDNA_pellet",
                        "initVolNl": init_vol,
                        "deadVolNl": 50_000,
                        "capVolNl": 15_000_000,
                        "sealed": False,
                        "fragility": "fragileGenomicOrCell",
                    },
                ]
                oracle_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    '    incubate_well 1 at ~roomTemp for ~brieflyDry ⊓ trap(550, 600, 900, 950; "10-15min") evapRate 500,\n'
                    f"    xfer_quench 0 -> 1 vol tol({xfer_vol} +- 5000) lag ~immediately deadline 20,\n"
                    '    mix_well 1 shear ~gently strokes trap(4, 5, 6, 8; "gentle_inversion"),\n'
                    "    incubate_well 1 at ~onIce for ~brieflyWash evapRate 100\n"
                    "  ]\n```"
                )
                crisp_collapse_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    "    incubate_well 1 at crisp(225) for crisp(750) evapRate 500,\n"
                    f"    xfer_quench 0 -> 1 vol crisp({xfer_vol}) lag crisp(2) deadline 20,\n"
                    "    mix_well 1 shear crisp(120) strokes crisp(5),\n"
                    "    incubate_well 1 at crisp(10) for crisp(30) evapRate 100\n"
                    "  ]\n```"
                )
                rows.append({
                    "id": row_id,
                    "split_group_id": group_id,
                    "archetype": archetype,
                    "protocol_title": f"WLP-103 Chlorella Fragile Genomic DNA Pellet Dry & Resuspension Variant {variant + 1}",
                    "sop_text": (
                        "1. Dry fragile genomic DNA pellet in well 1 at room temperature (~roomTemp) briefly (10-15 min parenthetical hint: `~brieflyDry ⊓ trap(550, 600, 900, 950; \"10-15min\")`, evapRate 500 nL/h).\n"
                        f"2. Immediately (~immediately, deadline 20 s) add {xfer_vol} nL (+/- 5000 nL) TE buffer from well 0 to fragile gDNA well 1.\n"
                        "3. Resuspend well 1 gently (~gently; NEVER vortex vigorously or genomic DNA shears above 350 s^-1!) for 4-8 strokes.\n"
                        "4. Chill well 1 on ice (~onIce) briefly (~brieflyWash, evapRate 100 nL/h)."
                    ),
                    "wells": wells,
                    "workcell_capabilities": {"available_sensors": [], "human_watchpoint": False},
                    "required_operations": [
                        {"kind": "incubate", "well_id": 1},
                        {"kind": "transfer", "src": 0, "dst": 1, "requires_quench_deadline": True},
                        {"kind": "agitate", "well_id": 1},
                    ],
                    "modal_obligations": [],
                    "vague_spans": [
                        {"slot": "incubate_dur", "well_id": 1, "phrase": "briefly (10-15 min)", "expected_dsl_hint": '~brieflyDry ⊓ trap(550, 600, 900, 950; "10-15min")', "min_support_width": 200, "max_support_width": 650},
                        {"slot": "mix_shear", "well_id": 1, "phrase": "gently", "expected_dsl_hint": "~gently", "min_support_width": 50},
                        {"slot": "quench_lag", "well_id": 1, "phrase": "immediately", "expected_dsl_hint": "~immediately", "min_support_width": 5},
                    ],
                    "target_verdict": "necessarilySafe",
                    "target_slack_s": 480,
                    "oracle_dsl": oracle_dsl,
                    "crisp_collapse_dsl": crisp_collapse_dsl,
                })

            elif archetype == "pcr_high_temp_seal":
                vol = 50_000 + variant * 5_000
                wells = [
                    {"wellId": 0, "name": "mastermix", "initVolNl": 500_000, "deadVolNl": 20_000, "capVolNl": 1_500_000},
                    {"wellId": 1, "name": "pcr_well", "initVolNl": 10_000, "deadVolNl": 5_000, "capVolNl": 200_000, "sealed": False},
                ]
                oracle_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    f"    xfer 0 -> 1 vol tol({vol} +- 500) pipTol 250,\n"
                    '    mix_well 1 shear ~gently strokes trap(3, 4, 5, 6; "gentle_mix"),\n'
                    "    seal_well 1,\n"
                    '    incubate_well 1 at trap(945, 950, 950, 955; "95C_denature") for trap(175, 180, 185, 195; "3min_hotstart") evapRate 2000,\n'
                    "    incubate_well 1 at ~onIce for ~brieflyWash evapRate 100\n"
                    "  ]\n```"
                )
                crisp_collapse_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    f"    xfer 0 -> 1 vol crisp({vol}) pipTol 250,\n"
                    "    mix_well 1 shear crisp(100) strokes crisp(4),\n"
                    "    seal_well 1,\n"
                    "    incubate_well 1 at crisp(950) for crisp(180) evapRate 2000,\n"
                    "    incubate_well 1 at crisp(10) for crisp(30) evapRate 100\n"
                    "  ]\n```"
                )
                rows.append({
                    "id": row_id,
                    "split_group_id": group_id,
                    "archetype": archetype,
                    "protocol_title": f"Sealed 95 C Hot-Start Denaturation & Ice Chill Variant {variant + 1}",
                    "sop_text": (
                        f"1. Transfer {vol} nL (+/- 500 nL, pipTol 250 nL) mastermix from well 0 to PCR well 1.\n"
                        "2. Mix PCR well 1 gently (~gently) for 3-6 strokes.\n"
                        "3. Seal PCR well 1 prior to 95.0 C heating.\n"
                        "4. Denature well 1 at ~95.0 C (94.5..95.5 C) for ~3 min (175..195 s, evapRate 2000 nL/h).\n"
                        "5. Chill sealed well 1 on ice (~onIce) briefly (~brieflyWash, evapRate 100 nL/h)."
                    ),
                    "wells": wells,
                    "workcell_capabilities": {"available_sensors": [], "human_watchpoint": False},
                    "required_operations": [
                        {"kind": "transfer", "src": 0, "dst": 1},
                        {"kind": "agitate", "well_id": 1},
                        {"kind": "seal", "well_id": 1},
                        {"kind": "incubate", "well_id": 1},
                    ],
                    "modal_obligations": [],
                    "vague_spans": [
                        {"slot": "mix_shear", "well_id": 1, "phrase": "gently", "expected_dsl_hint": "~gently", "min_support_width": 50},
                        {"slot": "incubate_temp", "well_id": 1, "phrase": "on ice", "expected_dsl_hint": "~onIce", "min_support_width": 20},
                        {"slot": "incubate_dur", "well_id": 1, "phrase": "briefly", "expected_dsl_hint": "~brieflyWash", "min_support_width": 40},
                    ],
                    "target_verdict": "necessarilySafe",
                    "target_slack_s": 100,
                    "oracle_dsl": oracle_dsl,
                    "crisp_collapse_dsl": crisp_collapse_dsl,
                })

            elif archetype == "serial_dilution_piptol":
                vol = 90_000 + variant * 5_000
                wells = [
                    {"wellId": 0, "name": "dye_stock", "initVolNl": 2_000_000, "deadVolNl": 200_000, "capVolNl": 15_000_000},
                    {"wellId": 1, "name": "buffer_stock", "initVolNl": 5_000_000, "deadVolNl": 200_000, "capVolNl": 15_000_000},
                    {"wellId": 2, "name": "plate_A1", "initVolNl": 0, "deadVolNl": 0, "capVolNl": 360_000},
                    {"wellId": 3, "name": "plate_A2", "initVolNl": 0, "deadVolNl": 0, "capVolNl": 360_000},
                ]
                oracle_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    f"    xfer 1 -> 2 vol tol({vol} +- 500) pipTol 1500,\n"
                    f"    xfer 1 -> 3 vol tol({vol} +- 500) pipTol 1500,\n"
                    f"    xfer 0 -> 2 vol tol({vol} +- 500) pipTol 1500,\n"
                    '    mix_well 2 shear ~gently strokes trap(3, 4, 5, 6; "gentle_homogenize"),\n'
                    f"    xfer 2 -> 3 vol tol({vol} +- 500) pipTol 1500,\n"
                    '    mix_well 3 shear ~gently strokes trap(3, 4, 5, 6; "gentle_homogenize"),\n'
                    "    incubate_well 3 at ~roomTemp for ~brieflyWash evapRate 300\n"
                    "  ]\n```"
                )
                crisp_collapse_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    f"    xfer 1 -> 2 vol crisp({vol}) pipTol 1500,\n"
                    f"    xfer 1 -> 3 vol crisp({vol}) pipTol 1500,\n"
                    f"    xfer 0 -> 2 vol crisp({vol}) pipTol 1500,\n"
                    "    mix_well 2 shear crisp(100) strokes crisp(3),\n"
                    f"    xfer 2 -> 3 vol crisp({vol}) pipTol 1500,\n"
                    "    mix_well 3 shear crisp(100) strokes crisp(3),\n"
                    "    incubate_well 3 at crisp(220) for crisp(30) evapRate 300\n"
                    "  ]\n```"
                )
                rows.append({
                    "id": row_id,
                    "split_group_id": group_id,
                    "archetype": archetype,
                    "protocol_title": f"Opentrons 2-Fold Serial Dilution with Compounding Metrology Variant {variant + 1}",
                    "sop_text": (
                        f"1. Pre-fill wells 2 and 3 with {vol} nL (+/- 500 nL, pipTol 1500 nL) buffer from well 1.\n"
                        f"2. Add {vol} nL (+/- 500 nL, pipTol 1500 nL) dye stock from well 0 to well 2 and mix gently (~gently, 3-6 strokes).\n"
                        f"3. Serial-transfer {vol} nL (+/- 500 nL, pipTol 1500 nL) from well 2 to well 3 and mix gently (~gently, 3-6 strokes).\n"
                        "4. Equilibrate well 3 at room temperature (~roomTemp) briefly (~brieflyWash, evapRate 300 nL/h)."
                    ),
                    "wells": wells,
                    "workcell_capabilities": {"available_sensors": [], "human_watchpoint": False},
                    "required_operations": [
                        {"kind": "transfer", "src": 1, "dst": 2},
                        {"kind": "transfer", "src": 0, "dst": 2},
                        {"kind": "transfer", "src": 2, "dst": 3},
                        {"kind": "agitate", "well_id": 3},
                        {"kind": "incubate", "well_id": 3},
                    ],
                    "modal_obligations": [],
                    "vague_spans": [
                        {"slot": "mix_shear", "well_id": 3, "phrase": "gently", "expected_dsl_hint": "~gently", "min_support_width": 50},
                        {"slot": "incubate_temp", "well_id": 3, "phrase": "room temperature", "expected_dsl_hint": "~roomTemp", "min_support_width": 40},
                        {"slot": "incubate_dur", "well_id": 3, "phrase": "briefly", "expected_dsl_hint": "~brieflyWash", "min_support_width": 40},
                    ],
                    "target_verdict": "necessarilySafe",
                    "target_slack_s": 80,
                    "oracle_dsl": oracle_dsl,
                    "crisp_collapse_dsl": crisp_collapse_dsl,
                })

            elif archetype == "od600_kinetic_watchpoint":
                quench_vol = 20_000 + variant * 2_000
                wells = [
                    {"wellId": 0, "name": "ice_quench_buffer", "initVolNl": 500_000, "deadVolNl": 20_000, "capVolNl": 1_000_000},
                    {"wellId": 1, "name": "culture_well", "initVolNl": 150_000, "deadVolNl": 20_000, "capVolNl": 350_000, "fragility": "fragileGenomicOrCell"},
                ]
                oracle_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    '    mix_well 1 shear ~gently strokes trap(3, 4, 5, 6; "gentle_aeration"),\n'
                    '    observe_until 1 phenom "od600_mid_log_0p6" sensor "plate_reader_od600" '
                    'window trap(2700, 3600, 5400, 7200; "mid_log_45_to_120m") cutoff 7200,\n'
                    f"    xfer_quench 0 -> 1 vol crisp({quench_vol}) lag ~immediately deadline 20,\n"
                    "    incubate_well 1 at ~onIce for ~brieflyWash evapRate 100\n"
                    "  ]\n```"
                )
                crisp_collapse_dsl = (
                    f'```lean\nlab_protocol "{row_id}"\n  with_wells [\n{_format_wells_dsl(wells)}\n  ]\n'
                    "  do_steps [\n"
                    "    mix_well 1 shear crisp(100) strokes crisp(4),\n"
                    '    observe_until 1 phenom "od600_mid_log_0p6" sensor "plate_reader_od600" window crisp(4500) cutoff 7200,\n'
                    f"    xfer_quench 0 -> 1 vol crisp({quench_vol}) lag crisp(2) deadline 20,\n"
                    "    incubate_well 1 at crisp(10) for crisp(30) evapRate 100\n"
                    "  ]\n```"
                )
                rows.append({
                    "id": row_id,
                    "split_group_id": group_id,
                    "archetype": archetype,
                    "protocol_title": f"Mid-Log OD600 Turbidimetric Harvest Watchpoint Variant {variant + 1}",
                    "sop_text": (
                        "1. Mix fragile live-cell culture well 1 gently (~gently) for 3-6 strokes.\n"
                        '2. Monitor well 1 until phenomenon "od600_mid_log_0p6" via sensor "plate_reader_od600" within 45-120 min window (2700..7200 s, cutoff 7200 s).\n'
                        f"3. Immediately (~immediately, deadline 20 s) quench-transfer {quench_vol} nL cold buffer from well 0 to well 1.\n"
                        "4. Hold well 1 on ice (~onIce) briefly (~brieflyWash, evapRate 100 nL/h)."
                    ),
                    "wells": wells,
                    "workcell_capabilities": {"available_sensors": ["plate_reader_od600"], "human_watchpoint": False},
                    "required_operations": [
                        {"kind": "agitate", "well_id": 1},
                        {"kind": "transfer", "src": 0, "dst": 1, "requires_quench_deadline": True},
                        {"kind": "incubate", "well_id": 1},
                    ],
                    "modal_obligations": [
                        {
                            "well_id": 1,
                            "phenomenon": "od600_mid_log_0p6",
                            "sensor_id": "plate_reader_od600",
                            "max_cutoff_s": 7200,
                        }
                    ],
                    "vague_spans": [
                        {"slot": "mix_shear", "well_id": 1, "phrase": "gently", "expected_dsl_hint": "~gently", "min_support_width": 50},
                        {"slot": "observe_window", "well_id": 1, "phrase": "45-120 min window", "expected_dsl_hint": 'trap(2700, 3600, 5400, 7200; "...")', "min_support_width": 2000},
                        {"slot": "quench_lag", "well_id": 1, "phrase": "immediately", "expected_dsl_hint": "~immediately", "min_support_width": 5},
                    ],
                    "target_verdict": "necessarilySafe",
                    "target_slack_s": 4580,
                    "oracle_dsl": oracle_dsl,
                    "crisp_collapse_dsl": crisp_collapse_dsl,
                })

    return rows


# ---------------------------------------------------------------------------
# 7. Registered `BioEnv` Environment (`fuzzy_lean_ir`)
# ---------------------------------------------------------------------------
@register
class FuzzyLeanIrEnv(BioEnv):
    """`NL SOP -> Lean LabDSL / FuzzyLabIR` verifiable RLVR environment (`#90`)."""

    name = "fuzzy_lean_ir"
    task = "fuzzy_lean_ir"

    def __init__(self, split: str = "train", max_think_tokens: int = 512, **kw: Any) -> None:
        self.max_think_tokens = int(max_think_tokens)
        kw.setdefault("decontaminate", False)
        super().__init__(split=split, **kw)

    def load_rows(self, split: str) -> list[dict[str, Any]]:
        return build_fuzzy_lean_ir_corpus(split)

    def make_sample(self, row: dict[str, Any]) -> Sample:
        prompt = _build_prompt(row)
        # Strip oracle_dsl from policy prompt; store benchmark metadata in `info` (never shown to policy).
        info = {
            "id": row["id"],
            "type": "fuzzy_lean_ir",
            "split_group_id": row["split_group_id"],
            "archetype": row["archetype"],
            "protocol_title": row["protocol_title"],
            "wells": row["wells"],
            "workcell_capabilities": row["workcell_capabilities"],
            "required_operations": row["required_operations"],
            "modal_obligations": row["modal_obligations"],
            "vague_spans": row["vague_spans"],
            "target_verdict": row["target_verdict"],
            "target_slack_s": row["target_slack_s"],
            "max_think_tokens": self.max_think_tokens,
            "oracle_dsl": row["oracle_dsl"],
            "crisp_collapse_dsl": row["crisp_collapse_dsl"],
        }
        return Sample(id=row["id"], prompt=prompt, info=info)

    def score(self, sample: Sample, completion: str) -> Reward:
        info = sample.info
        max_think = int(info.get("max_think_tokens", self.max_think_tokens))
        oracle_stripped = "[ORACLE_LEAK]" not in (sample.prompt or "")
        rep = audit_fuzzy_rollout(
            info,
            completion,
            max_think_tokens=max_think,
            oracle_field_stripped=oracle_stripped,
        )
        return Reward(
            value=float(rep["scalar_reward"]),
            parsed=bool(rep["parsed"]),
            components=dict(rep["channels"]),
        )

    def corrupt(self, info: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
        return {**other, "id": info.get("id")}


__all__ = [
    "CARGO_MAX_SHEAR",
    "FUZZY_LEXICON",
    "AbstractWellState",
    "DslParseFailure",
    "FuzzyCompileReport",
    "FuzzyInterval",
    "FuzzyLeanIrEnv",
    "FuzzyProgram",
    "FuzzyStep",
    "FuzzyVal",
    "FuzzyWellSpec",
    "HalInstr",
    "WorkcellCapabilities",
    "audit_fuzzy_rollout",
    "build_fuzzy_lean_ir_corpus",
    "clamp_fuzzy_to_core",
    "compile_and_verify_fuzzy_program",
    "evap_interval",
    "extract_lab_protocol_source",
    "lower_program_to_hal",
    "narrow_program_to_core",
    "narrow_step_to_core",
    "parse_fuzzy_qty_expr",
    "parse_lab_protocol_dsl",
    "run_at_alpha",
    "total_scheduling_slack_s",
]
