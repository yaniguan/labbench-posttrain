"""Physical information density, duty-cycle and time-padding analysis for lab protocols.

Natural-language wet-lab protocols spend a large share of their tokens on narrative,
safety notes and hedges, while the parts a controller actually needs -- the physical
operations, the exact quantities, and the state-transition conditions -- are sparse.
This module measures that sparsity and produces training-ready cleaned text:

* ``analyze_protocol``          per-1k-token densities of actions / exact quantities /
                                transition conditions / waits / filler.
* ``estimate_duty_cycle``       active robot handling time vs passive instrument/wait time
                                when the protocol is executed serially.
* ``classify_time_padding``     which steps need zero-slack reservation padding (tight
                                windows), instrument ramp padding, or are flexible holds.
* ``clean_protocol``            strips boilerplate (safety banners, figure references,
                                hedges, "as described previously") but never touches
                                quantities or action clauses.
* ``enrich_implicit_actions``   makes implicit robot primitives explicit (tip pickup,
                                rotor balancing, incubator transfer, wash cycles) and flags
                                missing control parameters.

Everything is pure standard library. Token counts use a pluggable ``token_counter``
callable; the default is a deterministic regex word-piece approximation so results are
reproducible without any tokenizer download.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Callable, Iterable, Sequence

TokenCounter = Callable[[str], int]

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

# Hands-on operations a liquid handler / arm must execute (each occurrence is one primitive op).
ACTIVE_VERBS: tuple[str, ...] = (
    "add", "aspirate", "dispense", "pipette", "transfer", "mix", "vortex", "invert",
    "flick", "triturate", "resuspend", "dilute", "aliquot", "load", "elute", "filter",
    "wash", "rinse", "remove", "discard", "decant", "collect", "harvest", "seed", "plate",
    "split", "passage", "pour", "inject", "apply", "spread", "streak", "inoculate",
    "pick", "seal", "unseal", "cap", "uncap", "cover", "uncover", "open", "close",
    "place", "move", "put", "insert", "mount", "weigh", "dissolve", "suspend", "fill",
    "replace", "change", "neutralize", "quench", "stop", "titrate", "scrape", "dissect",
    "cut", "homogenize", "grind", "label", "spot", "blot", "coat", "stain", "image",
    "measure", "read", "record", "count", "prepare", "combine", "pool", "extract",
    "purify", "precipitate", "evaporate", "concentrate", "acidify", "basify", "adjust",
    "separate", "partition", "chromatograph", "recrystallize", "triturate", "flush",
    "perfuse", "anesthetize", "euthanize", "fix", "permeabilize", "transfect",
    "transform", "electroporate", "dry", "freeze", "thaw", "cool", "chill", "heat",
    "warm", "boil", "reflux", "stir", "shake", "sonicate", "centrifuge", "spin",
    "incubate", "block", "digest", "lyse", "denature", "anneal", "amplify", "run",
)

# Operations whose wall-clock duration is dominated by an instrument or by waiting.
PASSIVE_VERBS: tuple[str, ...] = (
    "incubate", "centrifuge", "spin", "shake", "stir", "rotate", "rock", "sonicate",
    "reflux", "boil", "heat", "cool", "chill", "freeze", "thaw", "dry", "evaporate",
    "culture", "grow", "cultivate", "block", "digest", "lyse", "denature", "anneal",
    "amplify", "thermocycle", "cycle", "hybridize", "fix", "permeabilize", "stain",
    "develop", "polymerize", "wait", "stand", "leave", "rest", "store", "keep", "hold",
    "equilibrate", "settle", "sit", "soak", "age", "anneal", "calcine", "sinter",
    "anneal",
)

_PCR_RE = re.compile(r"\b(pcr|qpcr|rt-?pcr|thermocycl\w*|thermal cycl\w*)\b", re.I)

TRANSITION_PATTERNS: tuple[str, ...] = (
    r"\buntil\b", r"\bif\b", r"\bunless\b", r"\bwhen(ever)?\b", r"\bonce\b",
    r"\bcheck\w*\b", r"\bconfirm\w*\b", r"\bverif\w+\b", r"\bmonitor\w*\b",
    r"\bensure\b", r"\binspect\w*\b", r"\bobserv\w+\b", r"\bOD\s?\d{3}\b", r"\bOD\b",
    r"\bpH\b", r"\bcolou?r\b", r"\bturns?\b", r"\bpellet\w*\b", r"\bclear\w*\b",
    r"\bcloudy\b", r"\bturbid\w*\b", r"\bconfluen\w+\b", r"\bcomplete(ly|d)?\b",
    r"\bdisappear\w*\b", r"\breach(es|ed)?\b", r"\bappear\w*\b", r"\bdissolved\b",
    r"\bend ?point\b", r"\bTLC\b", r"\bprecipitate forms?\b", r"\bthreshold\b",
    r"\bbubbles?\b", r"\bfloat\w*\b", r"\bsediment\w*\b",
)

WAIT_PATTERNS: tuple[str, ...] = (
    r"\bincubat\w*\b", r"\bwait\w*\b", r"\bovernight\b", r"\bO/N\b", r"\blet\b[^.]{0,30}\b(stand|sit|rest|cool|dry)\b",
    r"\ballow\w*\b[^.]{0,30}\bto\b", r"\bleave\b", r"\bstand\b", r"\bstore\w*\b",
    r"\bhold\b", r"\bkeep\b", r"\bculture\w*\b", r"\bgrow\w*\b", r"\bequilibrat\w*\b",
    r"\bsettle\w*\b", r"\brest\b",
)

# Hedges, narrative glue and literature boilerplate: tokens a controller never needs.
FILLER_PATTERNS: tuple[str, ...] = (
    r"\bcarefully\b", r"\bgently\b", r"\bthoroughly\b", r"\bproperly\b", r"\bappropriate(ly)?\b",
    r"\bapproximately\b", r"\babout\b", r"\bit is (very )?(important|essential|critical|recommended|advisable) (to|that)\b",
    r"\bmake sure( that)?\b", r"\bbe sure to\b", r"\bin order to\b", r"\bas (previously )?described\b",
    r"\bdescribed (previously|above|below|elsewhere)\b", r"\baccording to (the )?manufacturer'?s?'? (instructions|protocol|recommendations)\b",
    r"\bfollowing (the )?manufacturer'?s?'? (instructions|protocol)\b", r"\bnote:", r"\boptional(ly)?\b",
    r"\bplease\b", r"\bwe\b", r"\bour\b", r"\bnormally\b", r"\busually\b", r"\btypically\b",
    r"\bgenerally\b", r"\bsimply\b", r"\bbriefly\b", r"\bfor example\b", r"\be\.g\.", r"\bi\.e\.",
    r"\betc\.?", r"\brespectively\b", r"\bin this (step|protocol|study)\b", r"\bthe following\b",
    r"\bcaution\b", r"\bwarning\b", r"\bwear\b", r"\bprotective (equipment|gloves|glasses)\b",
    r"\b(see|refer to) (figure|fig\.?|table|step|section|supplementary)\b", r"\(\s*(figure|fig\.?|table)\s*[\w.]+\s*\)",
)

_BOILERPLATE_SENTENCE_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"^\s*(caution|warning|safety|note|tip|critical|pause point|troubleshooting)\b\s*[:!-]?",
        r"\bwear (appropriate|protective|gloves|a lab coat)",
        r"\b(personal )?protective equipment\b",
        r"\b(is|are) (highly )?(toxic|carcinogenic|mutagenic|volatile|harmful|hazardous|corrosive)\b",
        r"\bhandle(d)? with (great )?care\b",
        r"\b(chemical|fume) (extraction )?hood\b.*\b(perform|work|handle)",
        r"\bthis (protocol|method|procedure) (describes|was|has been|is)\b",
        r"\bwe (have )?(found|recommend|observed|used|suggest)\b",
        r"\bfor (more )?(details|information),? (see|refer)\b",
        r"^\s*(follow|according to) (the )?(cell[- ]line[- ]specific|manufacturer'?s?'?) instructions\.?\s*$",
    )
)
_INLINE_STRIP_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\s*\(\s*(see )?(figure|fig\.?|table|supplementary (file|figure|table)|video)\s*[\w.,\s-]*\)",
        r"\s*\[\s*\d+(\s*[,-]\s*\d+)*\s*\]",
        r"\b(carefully|gently|thoroughly|properly|simply|briefly|appropriately)\s+",
        r"\b(please )?(make sure|be sure|ensure) (that )?(you )?",
        r",?\s*as (previously )?described( (previously|above|elsewhere|in [^,.;]+))?",
        r"\bin order to\b",
    )
)

# ---------------------------------------------------------------------------
# Quantities
# ---------------------------------------------------------------------------

_NUM = r"(?<![\w.])[-\u2212\u2013]?\d+(?:[.,]\d+)*(?:\s*(?:-|\u2013|to|\u00b1|~)\s*\d+(?:[.,]\d+)*)?"
_QUANTITY_UNITS: tuple[tuple[str, str], ...] = (
    ("speed", r"(?:[x\u00d7]\s?g\b|rpm\b|rcf\b)"),
    ("temperature", r"(?:\u00b0\s?[CF]\b|\u2103|\u00ba\s?C\b|degrees?\s*(?:C\b|celsius|F\b)|deg\.?\s?C\b)"),
    ("volume", r"(?:[n\u00b5\u03bcu]l\b|ml\b|L\b|liters?\b|litres?\b|microlit(?:er|re)s?\b|millilit(?:er|re)s?\b)"),
    ("concentration", r"(?:[pn\u00b5\u03bcum]?M\b|mg/ml\b|[\u00b5\u03bcu]g/ml\b|ng/[\u00b5\u03bcu]l\b|ng/ml\b|g/l\b|mg/kg\b|u/ml\b|units?/ml\b|%|w/v\b|v/v\b|N\b|mol\b|mmol\b|eq(?:uiv)?\.?\b)"),
    ("mass", r"(?:[m\u00b5\u03bcunk]?g\b(?!/)|mg\b|grams?\b|milligrams?\b)"),
    ("duration", r"(?:s\b|sec\b|secs\b|seconds?\b|min\b|mins\b|minutes?\b|h\b|hr\b|hrs\b|hours?\b|d\b|days?\b|weeks?\b|wk\b)"),
    ("length", r"(?:mm\b|cm\b|[\u00b5\u03bcu]m\b|nm\b)"),
    ("wavelength_or_od", r"(?:nm\b)"),
)
_QTY_RE = re.compile(
    rf"(?P<num>{_NUM})\s*(?:" + "|".join(f"(?P<{k}>{u})" for k, u in _QUANTITY_UNITS if k != "wavelength_or_od") + ")",
    re.I,
)
_CASE_SENSITIVE_KINDS = {"concentration": re.compile(r"^(?:[pn\u00b5\u03bcum]?M|N|L)$")}
# Structured key=value records (e.g. A-Lab "target_g=0.81", "temperature_C=200.0").
_KV_QTY_RE = re.compile(r"\b[a-z][a-z0-9]*_(?P<suffix>g|mg|ug|ul|ml|c|s|sec|min|h|rpm|mm|mm2)\s*=\s*(?P<val>-?\d+(?:\.\d+)?)", re.I)
_KV_SUFFIX_KIND = {"g": "mass", "mg": "mass", "ug": "mass", "ul": "volume", "ml": "volume", "c": "temperature",
                   "s": "duration", "sec": "duration", "min": "duration", "h": "duration", "rpm": "speed", "mm": "length"}


def _is_yield_percent(text: str, start: int, end: int) -> bool:
    """``(68%)`` or ``yield 68%`` reports an outcome, not a control parameter."""
    before = text[max(0, start - 12):start].lower()
    return (before.rstrip().endswith("(") and text[end:end + 1] == ")") or "yield" in before


_PH_RE = re.compile(r"\bpH\s*(?:of\s*)?\d+(?:\.\d+)?", re.I)
_RATIO_RE = re.compile(r"(?<![\w.:])1\s*:\s*\d{1,6}(?![\d:])")
_OVERNIGHT_RE = re.compile(r"\b(overnight|o/n)\b", re.I)
_RT_RE = re.compile(r"\b(room temperature|RT|on ice|ambient)\b", re.I)

_DURATION_SECONDS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400, "week": 604800, "weeks": 604800, "wk": 604800,
}
OVERNIGHT_SECONDS = 16 * 3600


@dataclass(frozen=True)
class Quantity:
    kind: str
    value: float
    unit: str
    text: str


def _parse_number(raw: str) -> float:
    raw = raw.replace("\u2212", "-").replace("\u2013", "-").strip()
    parts = re.split(r"\s*(?:to|\u00b1|~|(?<=\d)\s*-\s*(?=\d))\s*", raw)
    vals = []
    for p in parts:
        p = p.strip()
        if not p or p in {"-"}:
            continue
        if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", p):
            p = p.replace(",", "")
        else:
            p = p.replace(",", ".")
        try:
            vals.append(float(p))
        except ValueError:
            continue
    if not vals:
        return math.nan
    if "\u00b1" in raw:
        return vals[0]
    return sum(vals) / len(vals)


def extract_quantities(text: str) -> list[Quantity]:
    """Return exact numeric quantities (value + unit) found in ``text``."""
    out: list[Quantity] = []
    for m in _QTY_RE.finditer(text):
        kind = next(k for k, _ in _QUANTITY_UNITS if k != "wavelength_or_od" and m.group(k))
        unit = m.group(kind)
        if kind in _CASE_SENSITIVE_KINDS and unit.isalpha() and len(unit) <= 2:
            if not _CASE_SENSITIVE_KINDS[kind].match(unit):
                continue
        if kind == "volume" and unit.lower() == "l" and unit != "L":
            continue
        if kind == "duration" and unit.lower() in {"s", "d", "h"}:
            # avoid "3 h" false negatives but skip things like "5 S" (case) -> keep lowercase only
            if unit != unit.lower():
                continue
        if kind == "concentration" and unit == "%" and _is_yield_percent(text, m.start(), m.end()):
            continue
        out.append(Quantity(kind=kind, value=_parse_number(m.group("num")), unit=unit, text=m.group(0)))
    for m in _KV_QTY_RE.finditer(text):
        kind = _KV_SUFFIX_KIND.get(m.group("suffix").lower())
        if kind:
            out.append(Quantity(kind=kind, value=float(m.group("val")), unit=m.group("suffix"), text=m.group(0)))
    for m in _PH_RE.finditer(text):
        out.append(Quantity(kind="ph", value=float(re.findall(r"\d+(?:\.\d+)?", m.group(0))[-1]), unit="pH", text=m.group(0)))
    for m in _RATIO_RE.finditer(text):
        out.append(Quantity(kind="dilution_ratio", value=float(m.group(0).split(":")[1]), unit="ratio", text=m.group(0)))
    return out


def durations_seconds(text: str) -> list[float]:
    """Explicit durations in seconds (ranges -> midpoint). ``overnight`` -> 16 h."""
    secs: list[float] = []
    for q in extract_quantities(text):
        if q.kind == "duration" and not math.isnan(q.value):
            secs.append(q.value * _DURATION_SECONDS.get(q.unit.lower().rstrip("."), 60))
    secs.extend(float(OVERNIGHT_SECONDS) for _ in _OVERNIGHT_RE.finditer(text))
    return secs


# ---------------------------------------------------------------------------
# Tokenization & segmentation
# ---------------------------------------------------------------------------

_APPROX_TOKEN_RE = re.compile(r"[A-Za-z]{1,6}|\d{1,3}|[^\sA-Za-z\d]")


def approx_token_count(text: str) -> int:
    """Deterministic tokenizer-free approximation of a BPE token count."""
    return len(_APPROX_TOKEN_RE.findall(text))


# Base forms that are usually nouns in protocols ("96-well plate", "blocking buffer") only count
# as actions in imperative position (start of a step/clause); inflected forms always count.
AMBIGUOUS_BASE_FORMS: frozenset[str] = frozenset({
    "plate", "block", "spot", "label", "cover", "image", "record", "count", "run", "cut", "cap",
    "change", "stain", "read", "fix", "seal", "filter", "pick", "split", "place", "fill", "close",
    "open", "move", "store", "keep", "hold", "rest", "stand", "leave", "age", "cycle", "heat",
    "spin", "dry", "pool", "concentrate", "mount", "rock", "settle", "sit", "soak", "apply",
    "freeze", "cool", "warm", "chill", "boil", "grow", "culture", "develop", "load", "pour",
    "blot", "replace", "separate", "suspend", "stop", "measure", "weigh", "wash", "rinse", "mix",
})
_IMPERATIVE_PREFIX = r"(?:^|[.;:!?]\s+|\bthen\s+|\band\s+|\bor\s+|,\s+)(?:\d+(?:\.\d+)*[.)]?\s+)?(?:\(?\w\)\s+)?"


class _VerbMatcher:
    """Counts verb occurrences; noun-ambiguous base forms only in imperative position."""

    def __init__(self, verbs: Iterable[str]) -> None:
        inflected: set[str] = set()
        safe_base: set[str] = set()
        amb_base: set[str] = set()
        for v in verbs:
            (amb_base if v in AMBIGUOUS_BASE_FORMS else safe_base).add(v)
            stem = v[:-1] if v.endswith("e") else v
            inflected.update({v + "s", stem + "ed", stem + "ing", v + "es", v + "d"})
            if re.search(r"(?:^|[^aeiou])[aeiou][bdgmnprt]$", v) and not v.endswith(("er", "en", "on")):
                inflected.update({v + v[-1] + "ed", v + v[-1] + "ing"})
        irregular = {"spun", "frozen", "froze", "kept", "left", "ran", "sat", "stood", "held"}
        inflected |= irregular & {"spun", "frozen", "froze", "kept", "ran", "stood", "held"}
        inflected -= {"plates", "blocks", "spots", "labels", "covers", "images", "records", "counts",
                      "runs", "cuts", "caps", "changes", "stains", "reads", "seals", "filters",
                      "picks", "splits", "places", "fills", "pools", "mounts", "rocks", "cycles",
                      "heats", "spins", "stops", "measures", "washes", "mixes", "loads", "blots"}
        def alt(words: set[str]) -> str:
            return "|".join(sorted(map(re.escape, words), key=len, reverse=True)) or "(?!x)x"
        self._anywhere = re.compile(r"\b(" + alt(inflected | safe_base) + r")\b", re.I)
        self._imperative = re.compile(_IMPERATIVE_PREFIX + r"(" + alt(amb_base) + r")\b", re.I | re.M)

    def hits(self, text: str) -> list[str]:
        out = [m.group(1).lower() for m in self._anywhere.finditer(text)]
        out += [m.group(1).lower() for m in self._imperative.finditer(text)]
        return out

    def search(self, text: str) -> bool:
        return bool(self._anywhere.search(text) or self._imperative.search(text))


_ACTIVE_RE = _VerbMatcher(ACTIVE_VERBS)
_PASSIVE_RE = _VerbMatcher(PASSIVE_VERBS)
_PASSIVE_FORMS_RE = re.compile(r"^(" + "|".join(sorted(map(re.escape, PASSIVE_VERBS), key=len, reverse=True)) + r")(s|es|d|ed|ing|[bdgmnprt](?:ed|ing))?$|^(spun|frozen|froze|kept|stood|held)$", re.I)
_TRANSITION_RE = re.compile("|".join(TRANSITION_PATTERNS), re.I)
_WAIT_RE = re.compile("|".join(WAIT_PATTERNS), re.I)
_FILLER_RE = re.compile("|".join(FILLER_PATTERNS), re.I)
_SEGMENT_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\d])|\n+")
_STEP_NUMBER_RE = re.compile(r"^\s*(?:step\s*)?\d+(?:\.\d+)*[.)]?\s+", re.I)


def protocol_text(steps_or_text: str | Sequence[str]) -> str:
    if isinstance(steps_or_text, str):
        return steps_or_text
    return "\n".join(str(s) for s in steps_or_text if str(s).strip())


def split_segments(text: str) -> list[str]:
    """Split into sentence-level segments; leading step numbers ("2.1.") are not boundaries."""
    out: list[str] = []
    for line in text.split("\n"):
        body = _STEP_NUMBER_RE.sub("", line).strip()
        if body:
            out.extend(s.strip() for s in _SEGMENT_SPLIT_RE.split(body) if s and s.strip())
    return out


def _lemma_hits(matcher: "_VerbMatcher", text: str) -> list[str]:
    return matcher.hits(text)


def _is_passive_form(word: str) -> bool:
    w = word.lower()
    if _PASSIVE_FORMS_RE.match(w):
        return True
    for v in PASSIVE_VERBS:
        stem = v[:-1] if v.endswith("e") else v
        if w in {v, v + "s", v + "es", v + "d", stem + "ed", stem + "ing"}:
            return True
    return False


# ---------------------------------------------------------------------------
# Density analysis
# ---------------------------------------------------------------------------


@dataclass
class DensityReport:
    n_tokens: int
    n_segments: int
    n_actions: int
    n_active_actions: int
    n_passive_actions: int
    n_quantities: int
    quantities_by_kind: dict[str, int]
    n_transitions: int
    n_wait_mentions: int
    n_filler_hits: int
    filler_token_ratio: float
    actionable_segment_ratio: float
    actions_per_1k: float
    quantities_per_1k: float
    transitions_per_1k: float
    waits_per_1k: float
    filler_per_1k: float
    density_score: float
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _per_1k(n: int, tokens: int) -> float:
    return 1000.0 * n / tokens if tokens > 0 else 0.0


def analyze_protocol(
    steps_or_text: str | Sequence[str],
    *,
    token_counter: TokenCounter | None = None,
    min_actions_per_1k: float = 20.0,
    min_quantities_per_1k: float = 10.0,
    max_filler_token_ratio: float = 0.5,
) -> DensityReport:
    """Measure per-1k-token physical information density of one protocol."""
    count = token_counter or approx_token_count
    text = protocol_text(steps_or_text)
    segments = split_segments(text)
    n_tokens = max(count(text), 0)
    actions = _lemma_hits(_ACTIVE_RE, text)
    passive = _lemma_hits(_PASSIVE_RE, text)
    quantities = extract_quantities(text)
    by_kind: dict[str, int] = {}
    for q in quantities:
        by_kind[q.kind] = by_kind.get(q.kind, 0) + 1
    transitions = _TRANSITION_RE.findall(text)
    waits = list(_WAIT_RE.finditer(text))
    fillers = list(_FILLER_RE.finditer(text))

    filler_tokens = 0
    actionable = 0
    for seg in segments:
        body = _STEP_NUMBER_RE.sub("", seg)
        has_signal = bool(_ACTIVE_RE.search(body) or _PASSIVE_RE.search(body) or _QTY_RE.search(body) or _TRANSITION_RE.search(body))
        if has_signal and not any(r.search(body) for r in _BOILERPLATE_SENTENCE_RES):
            actionable += 1
            filler_tokens += sum(count(m.group(0)) for m in _FILLER_RE.finditer(body))
        else:
            filler_tokens += count(body)
    filler_ratio = min(1.0, filler_tokens / n_tokens) if n_tokens else 0.0
    n_actions = len(actions)
    n_passive = sum(1 for a in actions if _is_passive_form(a))
    rep = DensityReport(
        n_tokens=n_tokens,
        n_segments=len(segments),
        n_actions=n_actions,
        n_active_actions=n_actions - n_passive,
        n_passive_actions=len(passive),
        n_quantities=len(quantities),
        quantities_by_kind=by_kind,
        n_transitions=len(transitions),
        n_wait_mentions=len(waits),
        n_filler_hits=len(fillers),
        filler_token_ratio=round(filler_ratio, 4),
        actionable_segment_ratio=round(actionable / len(segments), 4) if segments else 0.0,
        actions_per_1k=round(_per_1k(n_actions, n_tokens), 3),
        quantities_per_1k=round(_per_1k(len(quantities), n_tokens), 3),
        transitions_per_1k=round(_per_1k(len(transitions), n_tokens), 3),
        waits_per_1k=round(_per_1k(len(waits), n_tokens), 3),
        filler_per_1k=round(_per_1k(len(fillers), n_tokens), 3),
        density_score=0.0,
    )
    # Signal tokens per 1k: an action, its quantity and its exit condition are the
    # control-relevant content; filler is subtracted.
    rep.density_score = round(
        (rep.actions_per_1k + rep.quantities_per_1k + 2.0 * rep.transitions_per_1k) * (1.0 - filler_ratio), 3
    )
    if rep.actions_per_1k < min_actions_per_1k:
        rep.flags.append("low_action_density")
    if rep.quantities_per_1k < min_quantities_per_1k:
        rep.flags.append("low_quantity_density")
    if filler_ratio > max_filler_token_ratio:
        rep.flags.append("filler_heavy")
    if n_actions and rep.n_wait_mentions > n_actions:
        rep.flags.append("wait_dominated_text")
    return rep


# ---------------------------------------------------------------------------
# Duty cycle
# ---------------------------------------------------------------------------

_CYCLES_RE = re.compile(r"(\d+)\s*(?:x\s*)?cycles?\b|\bfor\s+(\d+)\s+cycles\b|\brepeat\w*[^.]{0,40}?(\d+)\s*(?:times|x)\b", re.I)
_STORAGE_RE = re.compile(r"\b(store|stored|storage|keep|kept)\b[^.]{0,40}(-?\s?20|-?\s?80|-?\s?196|4)\s*\u00b0?\s*C|\bup to \d+\s*(weeks?|months?|days?|years?)|\bmonths?\b|\byears?\b", re.I)


@dataclass
class DutyCycle:
    n_steps: int
    n_active_ops: int
    n_passive_steps: int
    n_passive_steps_unparsed: int
    active_seconds: float
    passive_seconds: float
    long_hold_seconds_excluded: float
    wall_seconds: float
    active_duty_cycle: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_duty_cycle(
    steps: Sequence[str] | str,
    *,
    active_step_seconds: float = 20.0,
    transport_seconds: float = 15.0,
    max_passive_seconds: float = 48 * 3600.0,
) -> DutyCycle:
    """Serial-execution split of robot active time vs passive wait for one protocol.

    Assumptions (explicit and configurable):
      * every hands-on verb occurrence = one liquid-handling primitive of ``active_step_seconds``;
      * every passive step whose duration is explicit also costs one plate transport
        (``transport_seconds``, e.g. arm moves plate into incubator/centrifuge) as active time;
      * thermocycling with ``N cycles`` multiplies the listed per-cycle durations by ``N``;
      * single passive durations above ``max_passive_seconds`` (storage, multi-day in vivo
        treatment) are excluded from wall-clock and reported separately.
    """
    seq = [s for s in (steps.split("\n") if isinstance(steps, str) else steps) if str(s).strip()]
    n_active = 0
    n_passive = 0
    n_unparsed = 0
    active_s = 0.0
    passive_s = 0.0
    excluded = 0.0
    for raw in seq:
        step = _STEP_NUMBER_RE.sub("", str(raw))
        if _STORAGE_RE.search(step) and not re.search(r"\bincubat|\bcentrifug|\bspin", step, re.I):
            durs = durations_seconds(step)
            excluded += sum(durs)
            continue
        verbs = _lemma_hits(_ACTIVE_RE, step)
        hands_on = [v for v in verbs if not _is_passive_form(v)]
        passive_hit = bool(_PASSIVE_RE.search(step) or _PCR_RE.search(step))
        durs = durations_seconds(step)
        if passive_hit and durs:
            total = sum(durs)
            cyc = _CYCLES_RE.search(step)
            if cyc and len(durs) >= 2:
                n_cyc = int(next(g for g in cyc.groups() if g))
                total = sum(durs) * max(1, min(n_cyc, 100))
            if total > max_passive_seconds:
                excluded += total
            else:
                passive_s += total
                n_passive += 1
                active_s += transport_seconds
        elif passive_hit:
            n_unparsed += 1
        n_ops = len(hands_on)
        n_active += n_ops
        active_s += n_ops * active_step_seconds
    wall = active_s + passive_s
    return DutyCycle(
        n_steps=len(seq),
        n_active_ops=n_active,
        n_passive_steps=n_passive,
        n_passive_steps_unparsed=n_unparsed,
        active_seconds=round(active_s, 1),
        passive_seconds=round(passive_s, 1),
        long_hold_seconds_excluded=round(excluded, 1),
        wall_seconds=round(wall, 1),
        active_duty_cycle=round(active_s / wall, 4) if wall > 0 else None,
    )


# ---------------------------------------------------------------------------
# Time padding classification
# ---------------------------------------------------------------------------

TIGHT_WINDOW_RULES: dict[str, str] = {
    "substrate_stop": r"\bTMB\b|\bstop (solution|the reaction|buffer)\b|\bstop(ped)? with\b|\b(2\s?N|1\s?M) (H2SO4|sulfuric|HCl)\b|\bDAB\b|\bdevelop\w*\b[^.]{0,40}\b(sec|min)",
    "trypsinization": r"\btrypsin\w*\b|\btryple\b|\baccutase\b|\bdetach\w*\b[^.]{0,30}\bcells?\b",
    "heat_shock": r"\bheat[- ]?shock\w*\b|\b42\s?\u00b0\s?C\b[^.]{0,40}\b\d+\s*(s|sec|seconds)\b",
    "fixation": r"\b(PFA|paraformaldehyde|formalin|formaldehyde|glutaraldehyde|methanol[- ]fix\w*)\b|\bfix(ed|ation)?\b[^.]{0,40}\b\d+\s*min",
    "quench": r"\bquench\w*\b|\bneutrali[sz]\w*\b",
    "lysis_bleach_denature": r"\blys(is|e|ed|ing)\b[^.]{0,40}\b\d+\s*(s|sec|min)\b|\bbleach\b|\bNaOH\b[^.]{0,30}\bdenatur\w*|\bdenatur\w*\b[^.]{0,30}\b\d+\s*(s|sec|min)",
    "enzymatic_digestion": r"\b(DNase|RNase|proteinase k|collagenase|dispase|pronase|papain|restriction (enzyme|digest\w*)|digest\w*)\b",
    "exact_timing_language": r"\bimmediately\b|\bexactly \d+|\bno (longer|more) than\b|\bdo not exceed\b|\bprecisely\b|\bwithin \d+\s*(s|sec|seconds|min)",
}
RAMP_RULES: dict[str, str] = {
    "thermocycler_ramp": r"\b(pcr|qpcr|rt-?pcr|thermocycl\w*|thermal cycl\w*|annealing|extension at)\b",
    "centrifuge_spinup": r"\bcentrifug\w*\b|\bspin(ning)?\b|\bspun\b|\b\d+\s*(x|\u00d7)\s?g\b|\brpm\b",
    "reagent_equilibration": r"\b(pre-?warm\w*|warm\w* to (room temperature|rt|37)|equilibrat\w*|bring to room temperature|pre-?chill\w*|pre-?cool\w*|pre-?heat\w*|thaw\w*)\b",
    "heating_block_or_bath": r"\b(heat(ing)? block|water bath|heat block|oven|hot plate|reflux\w*|furnace|calcin\w*|sinter\w*|anneal\w* at)\b",
}
FLEX_RULES: dict[str, str] = {
    "cold_hold": r"\b(4\s?\u00b0\s?C|on ice)\b",
    "overnight": r"\bovernight\b|\bo/n\b",
    "pause_point": r"\b(pause point|stopping point|can be stored|may be stored|can be kept|store\w* at)\b",
    "block_or_coat_hold": r"\b(block\w*|coat\w*)\b[^.]{0,40}\b(\d+\s*h|overnight|hours?)\b",
}
_TIGHT = {k: re.compile(v, re.I) for k, v in TIGHT_WINDOW_RULES.items()}
_RAMP = {k: re.compile(v, re.I) for k, v in RAMP_RULES.items()}
_FLEX = {k: re.compile(v, re.I) for k, v in FLEX_RULES.items()}

# Default padding (seconds) recommended for each class when building schedules.
DEFAULT_PADDING_SECONDS: dict[str, float] = {
    "substrate_stop": 60.0, "trypsinization": 60.0, "heat_shock": 30.0, "fixation": 60.0,
    "quench": 60.0, "lysis_bleach_denature": 60.0, "enzymatic_digestion": 120.0,
    "exact_timing_language": 60.0, "thermocycler_ramp": 300.0, "centrifuge_spinup": 120.0,
    "reagent_equilibration": 900.0, "heating_block_or_bath": 600.0,
}


@dataclass
class TimePaddingProfile:
    tight_window: list[str]
    ramp: list[str]
    flexible_hold: list[str]
    tier: str  # "tight_window" | "ramp" | "flexible_hold" | "none"
    recommended_padding_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def classify_time_padding(steps_or_text: str | Sequence[str]) -> TimePaddingProfile:
    text = protocol_text(steps_or_text)
    tight = sorted(k for k, r in _TIGHT.items() if r.search(text))
    ramp = sorted(k for k, r in _RAMP.items() if r.search(text))
    flex = sorted(k for k, r in _FLEX.items() if r.search(text))
    tier = "tight_window" if tight else "ramp" if ramp else "flexible_hold" if flex else "none"
    pad = sum(DEFAULT_PADDING_SECONDS.get(k, 0.0) for k in tight + ramp)
    return TimePaddingProfile(tight, ramp, flex, tier, pad)


def step_padding_class(step: str) -> tuple[str, float]:
    """Padding class of a single step: ``("tight_window"|"ramp"|"flexible_hold"|"none", seconds)``."""
    p = classify_time_padding(step)
    return p.tier, p.recommended_padding_seconds


# ---------------------------------------------------------------------------
# Cleaning & implicit-action enrichment
# ---------------------------------------------------------------------------


@dataclass
class CleanResult:
    steps: list[str]
    dropped_segments: list[str]
    tokens_before: int
    tokens_after: int

    @property
    def token_reduction(self) -> float:
        return 1.0 - self.tokens_after / self.tokens_before if self.tokens_before else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["token_reduction"] = round(self.token_reduction, 4)
        return d


def _quantity_texts(text: str) -> list[str]:
    return sorted(q.text for q in extract_quantities(text))


def clean_protocol(steps_or_text: str | Sequence[str], *, token_counter: TokenCounter | None = None) -> CleanResult:
    """Strip boilerplate while preserving every quantity and every action clause.

    Invariant (tested): the multiset of exact quantities before and after cleaning is equal.
    A segment is only dropped when it carries no quantity; inline edits never touch digits.
    """
    count = token_counter or approx_token_count
    raw_steps = steps_or_text.split("\n") if isinstance(steps_or_text, str) else [str(s) for s in steps_or_text]
    before = count("\n".join(raw_steps))
    kept: list[str] = []
    dropped: list[str] = []
    for step in raw_steps:
        if not step.strip():
            continue
        prefix_m = _STEP_NUMBER_RE.match(step)
        prefix = prefix_m.group(0) if prefix_m else ""
        segs = split_segments(step[len(prefix):])
        out_segs: list[str] = []
        for seg in segs:
            if any(r.search(seg) for r in _BOILERPLATE_SENTENCE_RES) and not extract_quantities(seg):
                dropped.append(seg)
                continue
            new = seg
            for r in _INLINE_STRIP_RES:
                new = r.sub(" ", new)
            new = re.sub(r"\s{2,}", " ", new).strip()
            new = re.sub(r"\s+([,.;:])", r"\1", new)
            if _quantity_texts(new) != _quantity_texts(seg):
                new = seg  # never alter a quantity
            if new:
                if new[0].islower() and seg[:1].isupper():
                    new = new[0].upper() + new[1:]
                out_segs.append(new)
        if out_segs:
            kept.append((prefix + " ".join(out_segs)).strip())
    after = count("\n".join(kept))
    return CleanResult(kept, dropped, before, after)


_ADD_RE = re.compile(r"\b(add|aspirate|dispense|pipette|transfer|aliquot|dilute|load|fill|resuspend|remove (the )?supernatant)\w*\b", re.I)
_INCUBATE_RE = re.compile(r"\bincubat\w*\b", re.I)
_CENTRIFUGE_RE = re.compile(r"\b(centrifug\w*|spin|spun)\b", re.I)
_WASH_RE = re.compile(r"\b(wash|rinse)\w*\b", re.I)
_MIX_RE = re.compile(r"\b(mix|vortex|triturat|pipette up and down|invert)\w*\b", re.I)
_SAME_TIP_RE = re.compile(r"\bsame tip\b", re.I)
_ROOM_TEMP_RE = re.compile(r"\b(room temperature|RT|bench)\b", re.I)


@dataclass
class EnrichResult:
    steps: list[str]
    n_implicit_added: int
    missing_parameters: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


_CLAUSE_SPLIT_RE = re.compile(r"(?:,\s*(?:and\s+)?then\s+|;\s*|\.\s+|\s+and then\s+|,\s+and\s+(?=[a-z]+\b))", re.I)


def _clause_primitives(clause: str, idx: int, marker: str, missing: list[str]) -> tuple[list[str], list[str]]:
    qty = extract_quantities(clause)
    kinds = {q.kind for q in qty}
    pre: list[str] = []
    post: list[str] = []
    if _CENTRIFUGE_RE.search(clause):
        pre.append(f"{marker} balance rotor with counterweight; load tubes/plate into centrifuge")
        post.append(f"{marker} unload from centrifuge without disturbing pellet")
        if "speed" not in kinds:
            missing.append(f"step {idx}: centrifugation without speed (x g / rpm)")
        if "duration" not in kinds:
            missing.append(f"step {idx}: centrifugation without duration")
    if _ADD_RE.search(clause):
        if "volume" not in kinds:
            missing.append(f"step {idx}: liquid handling without explicit volume")
        if not _SAME_TIP_RE.search(clause):
            pre.append(f"{marker} pick up fresh tip")
            post.append(f"{marker} drop tip to waste")
    if _MIX_RE.search(clause) and not re.search(r"\b\d+\s*(times|x|cycles|reps)\b", clause, re.I):
        missing.append(f"step {idx}: mixing without cycle count / volume")
    if _WASH_RE.search(clause):
        reps = re.search(r"\b(\d+|two|three|four|five)\s*(times|x)\b|\b(twice|thrice)\b", clause, re.I)
        n = reps.group(0) if reps else "N (unspecified)"
        post.append(f"{marker} repeat wash cycle {n}: dispense wash buffer -> aspirate to waste")
        if not reps:
            missing.append(f"step {idx}: wash without repeat count")
    if _INCUBATE_RE.search(clause):
        if "temperature" not in kinds and not _ROOM_TEMP_RE.search(clause):
            missing.append(f"step {idx}: incubation without temperature")
        if "duration" not in kinds and not _OVERNIGHT_RE.search(clause):
            missing.append(f"step {idx}: incubation without duration")
        if not _ROOM_TEMP_RE.search(clause):
            post.append(f"{marker} move labware to incubator / heat block")
            post.append(f"{marker} retrieve labware from incubator / heat block when timer ends")
    return pre, post


def enrich_implicit_actions(steps: Sequence[str] | str, *, marker: str = "[implicit]") -> EnrichResult:
    """Make implicit robot primitives explicit and flag missing control parameters.

    The original step text is kept verbatim. Implicit primitives of the first clause are
    emitted before it (e.g. tip pickup) and after it (tip drop); primitives of later clauses
    ("..., then centrifuge ...") follow in clause order so the expansion stays causal.
    """
    seq = [s for s in (steps.split("\n") if isinstance(steps, str) else steps) if str(s).strip()]
    out: list[str] = []
    missing: list[str] = []
    added = 0
    for idx, raw in enumerate(seq):
        step = str(raw)
        clauses = [c for c in _CLAUSE_SPLIT_RE.split(_STEP_NUMBER_RE.sub("", step)) if c and c.strip()] or [step]
        first_pre, first_post = _clause_primitives(clauses[0], idx, marker, missing)
        tail: list[str] = []
        for clause in clauses[1:]:
            pre, post = _clause_primitives(clause, idx, marker, missing)
            tail.extend(pre + post)
        out.extend(first_pre)
        out.append(step)
        out.extend(first_post)
        out.extend(tail)
        added += len(first_pre) + len(first_post) + len(tail)
    return EnrichResult(out, added, missing)


__all__ = [
    "ACTIVE_VERBS", "PASSIVE_VERBS", "DEFAULT_PADDING_SECONDS", "CleanResult", "DensityReport",
    "DutyCycle", "EnrichResult", "Quantity", "TimePaddingProfile", "analyze_protocol",
    "approx_token_count", "classify_time_padding", "clean_protocol", "durations_seconds",
    "enrich_implicit_actions", "estimate_duty_cycle", "extract_quantities", "protocol_text",
    "split_segments", "step_padding_class",
]
