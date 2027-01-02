"""Deterministic span extraction from protocol text.

Every span keeps character offsets into the source. Quantities are normalized
to canonical units (see units.py). Contested shorthand ("overnight", "on ice",
"RT") becomes an interval from the versioned defaults table and is marked as
shorthand, so it can only be matched by an IR value inside that interval or by
an Assumption citing the table.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

from .defaults import DEFAULTS_V1, SHORTHAND_FORMS
from .holes import ENDPOINT_RE, JUDGMENT_TERMS, TACIT_TERMS, sensor_for
from .units import UNIT_TABLE, Quantity, to_canonical

SpanKind = Literal["quantity", "target", "reagent", "action", "hole"]


@dataclass(frozen=True)
class Span:
    kind: SpanKind
    start: int
    end: int
    raw: str
    quantity: Optional[Quantity] = None
    value: str = ""  # normalized name for target / reagent / action, hole kind for holes
    detail: str = ""  # hole: sensor obligation or raw bound

    @property
    def dimension(self) -> Optional[str]:
        return self.quantity.dimension if self.quantity else None


# ---------------------------------------------------------------- quantities
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"
# Units that are a single letter are ambiguous; they need a number right before them.
_UNIT_FORMS = sorted((u for u in UNIT_TABLE if u not in ("c", "oc")), key=len, reverse=True)
_UNIT_ALT = "|".join(re.escape(u) for u in _UNIT_FORMS)
_QTY_RE = re.compile(
    rf"(?P<qual>up to|within|no later than|at least|at most|no more than|less than|more than|over|under|~|≥|≤|>|<)?\s*"
    rf"(?<![\w.])(?P<a>-?(?:{_NUM}))(?:\s*(?:-|–|—|to|and)\s*(?P<b>{_NUM}))?\s*"
    rf"(?P<u>{_UNIT_ALT}|°\s*c|º\s*c|c(?=[\s,.;)]|$))(?![a-zµμ])",
    re.I,
)
_TIMES_RE = re.compile(r"(?<![\w.])(?P<a>\d+)\s*(?:x|×)(?=\s|$|[,.;])(?!\s*g\b)", re.I)
_TWICE = {"once": 1, "twice": 2, "thrice": 3}

# ---------------------------------------------------------------- targets
_WELL = r"(?:[A-P](?:2[0-4]|1[0-9]|[1-9]))"
_WELL_RE = re.compile(rf"(?<![\w-])(?P<w>{_WELL}(?:\s*(?:-|–|:)\s*{_WELL})?)(?![\w-])")
VESSELS = ("microcentrifuge tube", "eppendorf tube", "falcon tube", "conical tube", "pcr tube", "tube", "tubes",
           "plate", "96-well plate", "384-well plate", "well", "wells", "flask", "beaker", "dish", "petri dish",
           "column", "spin column", "cuvette", "vial", "bottle", "reservoir", "trough", "pellet", "supernatant",
           "slide", "coverslip", "membrane", "gel", "bench", "incubator", "water bath", "heat block", "thermocycler",
           "rotor", "shaker", "hood", "fridge", "freezer", "trash", "waste")
_VESSEL_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(v) for v in sorted(VESSELS, key=len, reverse=True))
                        + r")(?![\w-])", re.I)

# ---------------------------------------------------------------- reagents
REAGENTS = ("pbs", "dpbs", "tbs", "tbst", "pbst", "water", "ddh2o", "dh2o", "h2o", "ethanol", "etoh", "methanol",
            "isopropanol", "dmso", "tris", "edta", "sds", "triton x-100", "tween-20", "tween 20", "nacl", "kcl",
            "mgcl2", "cacl2", "hcl", "naoh", "glycerol", "bsa", "fbs", "medium", "media", "dmem", "rpmi",
            "trypsin", "buffer", "lysis buffer", "wash buffer", "elution buffer", "te buffer", "agarose",
            "paraformaldehyde", "pfa", "formaldehyde", "glutaraldehyde", "chloroform", "phenol", "trizol",
            "acetone", "acetonitrile", "dcm", "thf", "ethyl acetate", "hexane", "toluene", "dmf", "na2so4",
            "mgso4", "nahco3", "sodium bicarbonate", "brine", "dapi", "antibody", "primary antibody",
            "secondary antibody", "dntps", "dntp", "primer", "primers", "taq", "polymerase", "proteinase k",
            "rnase", "dnase", "glucose", "sucrose", "imidazole", "dtt", "beta-mercaptoethanol", "hepes",
            "sample", "cells", "cell suspension", "dna", "rna", "protein", "lysate", "substrate", "enzyme")
_REAGENT_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(v) for v in sorted(REAGENTS, key=len, reverse=True))
                         + r")(?![\w-])", re.I)

# ---------------------------------------------------------------- actions
ACTIONS: tuple[tuple[str, str], ...] = (
    ("centrifuge", r"(?:micro)?centrifug(?:e[ds]?|ing|ation)?(?!\s+tubes?\b)|spin(?:s|ning)?(?: down)?(?!\s+columns?\b)|pellet(?:s|ed|ing)?"),
    ("incubate", r"incubat\w*|leave|left|keep|kept|store[ds]?|stand"),
    ("add", r"add(?:s|ed|ing)?|supplement\w*"),
    ("transfer", r"transfer\w*|pour\w*|load(?:s|ed|ing)?|aliquot\w*|move[ds]?"),
    ("mix", r"mix(?:es|ed|ing)?|vortex\w*|invert\w*|pipette? up and down|homogeni[sz]\w*|shak\w*|swirl\w*"),
    ("wash", r"wash\w*|rins\w*"),
    ("resuspend", r"resuspend\w*"),
    ("aspirate", r"aspirat\w*|remove[ds]?|discard\w*|decant\w*"),
    ("dispense", r"dispens\w*"),
    ("dilute", r"dilut\w*"),
    ("heat", r"heat\w*|warm\w*|boil\w*|reflux\w*"),
    ("cool", r"cool\w*|chill\w*|freez\w*|thaw\w*"),
    ("stir", r"stir\w*"),
    ("dissolve", r"dissolv\w*"),
    ("filter", r"filter\w*|filtrat\w*"),
    ("dry", r"dry|dried|drying|evaporat\w*|concentrat\w*"),
    ("measure", r"measur\w*|read(?:s|ing)?|record\w*|quantif\w*|determin\w*|analy[sz]\w*|image[ds]?|imaging"),
    ("seal", r"seal\w*|cap(?:s|ped)?"),
    ("wait", r"wait\w*"),
)
_ACTION_RE = re.compile(r"(?<![\w-])(?:" + "|".join(f"(?P<{n}_{i}>{p})" for i, (n, p) in enumerate(ACTIONS))
                        + r")(?![\w-])", re.I)

_TACIT_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in TACIT_TERMS) + r")(?![\w-])", re.I)
_JUDGMENT_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in JUDGMENT_TERMS) + r")(?![\w-])", re.I)
_SHORT_RE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in sorted(SHORTHAND_FORMS, key=len, reverse=True))
                       + r")(?![\w-])", re.I)


def _num(s: str) -> float:
    return float(re.sub(r"[,\s\u00a0\u202f]+", "", s))


def _unit_key(u: str) -> str:
    u = re.sub(r"\s+", " ", u.lower())
    if u.replace(" ", "") in ("°c", "ºc"):
        return "°c"
    return u


_RPM_UNIT_KEYS = frozenset({"rpm", "r.p.m.", "r/min"})
_RPM_ADJ_SEP_RE = re.compile(
    r"[\s(\[\{,/;:=~≈\-]*(?:or|about|approx\.?|approximately|equivalent to|i\.e\.?)?[\s(\[\{,/;:=~≈\-]*",
    re.I,
)


def _quantity(m: re.Match, *, centrifuge_context: bool = False) -> Optional[Quantity]:
    ukey = _unit_key(m.group("u"))
    if ukey not in UNIT_TABLE and ukey != "c":
        return None
    if ukey == "c":
        ukey = "°c"
    a = _num(m.group("a"))
    b = m.group("b")
    qual = (m.group("qual") or "").lower()
    try:
        va, cu, dim = to_canonical(a, ukey, centrifuge_context=centrifuge_context)
    except KeyError:
        return None
    if b is not None:
        vb, _, _ = to_canonical(_num(b), ukey, centrifuge_context=centrifuge_context)
        lo, hi = min(va, vb), max(va, vb)
        return Quantity(dim, cu, lo, hi, "range", m.group(0).strip())
    if qual in ("up to", "within", "no later than", "at most", "no more than", "less than", "under", "≤", "<"):
        return Quantity(dim, cu, 0.0 if dim != "temperature" else -273150.0, va, "upper", m.group(0).strip())
    if qual in ("at least", "more than", "over", "≥", ">"):
        return Quantity(dim, cu, va, float("inf"), "lower", m.group(0).strip())
    return Quantity(dim, cu, va, va, "point", m.group(0).strip())


def _is_centrifuge_g_context(
    text: str,
    start: int,
    end: int,
    step_bounds: list[tuple[int, int]],
    action_spans: list[Span],
    rpm_spans: list[tuple[int, int]],
) -> bool:
    """True when a bare 'g' unit sits in a centrifugation clause or adjacent to an rpm value."""
    if re.match(r"\s+of\b", text[end:], re.I):
        return False
    cs, ce = next(((a, b) for a, b in step_bounds if a <= start < b), (0, len(text)))
    for rs, re_ in rpm_spans:
        if rs < cs or re_ > ce:
            continue
        if (0 <= start - re_ <= 16 and _RPM_ADJ_SEP_RE.fullmatch(text[re_:start])) or (
            0 <= rs - end <= 16 and _RPM_ADJ_SEP_RE.fullmatch(text[end:rs])
        ):
            return True
    in_step = [a for a in action_spans if a.start >= cs and a.end <= ce]
    if not in_step:
        return False
    preceding = [a for a in in_step if a.start <= start]
    owner = preceding[-1] if preceding else in_step[0]
    return owner.value == "centrifuge"


def _overlaps(spans: list[Span], s: int, e: int) -> bool:
    return any(not (e <= x.start or s >= x.end) for x in spans)


def extract_spans(text: str) -> list[Span]:
    """Extract quantity, target, reagent, action and hole spans, sorted by offset."""
    text = text or ""
    out: list[Span] = []
    # Pre-scan actions (filtering noun uses of "pellet") and step bounds so bare "g"
    # in centrifugation clauses or adjacent to rpm resolves as g-force (xg), not mass.
    step_bounds = split_steps(text)
    pre_actions: list[Span] = []
    for m in _ACTION_RE.finditer(text):
        if m.group(0).lower() == "pellet":
            if re.search(r"(?:the|a|each|cell)\s+$", text[max(0, m.start() - 6):m.start()], re.I):
                continue
        name = next(k for k, v in m.groupdict().items() if v).rsplit("_", 1)[0]
        pre_actions.append(Span("action", m.start(), m.end(), m.group(0), value=name))
    qty_matches = list(_QTY_RE.finditer(text))
    rpm_spans = [
        (m.start("a"), m.end())
        for m in qty_matches
        if _unit_key(m.group("u")) in _RPM_UNIT_KEYS
    ]
    # Quantities first: they claim their characters.
    for m in qty_matches:
        ukey = _unit_key(m.group("u"))
        cent_ctx = (
            ukey == "g"
            and _is_centrifuge_g_context(text, m.start("a"), m.end(), step_bounds, pre_actions, rpm_spans)
        )
        q = _quantity(m, centrifuge_context=cent_ctx)
        if q is None:
            continue
        s = m.start("a") if not m.group("qual") else m.start("qual")
        out.append(Span("quantity", s, m.end(), text[s:m.end()], q, q.dimension))
    for m in _TIMES_RE.finditer(text):
        if _overlaps(out, m.start(), m.end()):
            continue
        n = float(m.group("a"))
        out.append(Span("quantity", m.start(), m.end(), m.group(0), Quantity("count", "1", n, n, "point", m.group(0)),
                        "count"))
    for m in re.finditer(r"(?<![\w-])(once|twice|thrice)(?![\w-])", text, re.I):
        n = float(_TWICE[m.group(1).lower()])
        out.append(Span("quantity", m.start(), m.end(), m.group(0), Quantity("count", "1", n, n, "point", m.group(0)),
                        "count"))
    # Shorthand quantities from the defaults table.
    for m in _SHORT_RE.finditer(text):
        if _overlaps(out, m.start(), m.end()):
            continue
        key = SHORTHAND_FORMS[m.group(1).lower()]
        if key == "room temperature" and m.group(1) in ("rt",):
            continue  # lower-case "rt" is too ambiguous; accept RT / r.t.
        q = DEFAULTS_V1[key].quantity
        out.append(Span("quantity", m.start(), m.end(), m.group(0), q, q.dimension, detail=f"default:{key}"))
    # Holes.
    for m in ENDPOINT_RE.finditer(text):
        raw = m.group(0)
        out.append(Span("hole", m.start(), m.end(), raw, value="endpoint", detail=sensor_for(raw) or ""))
    for m in _TACIT_RE.finditer(text):
        if not _overlaps([x for x in out if x.kind == "hole"], m.start(), m.end()):
            out.append(Span("hole", m.start(), m.end(), m.group(0), value="tacit"))
    for m in _JUDGMENT_RE.finditer(text):
        if not _overlaps([x for x in out if x.kind == "hole"], m.start(), m.end()):
            out.append(Span("hole", m.start(), m.end(), m.group(0), value="judgment"))
    # Targets.
    for m in _WELL_RE.finditer(text):
        if _overlaps([x for x in out if x.kind == "quantity"], m.start(), m.end()):
            continue
        out.append(Span("target", m.start(), m.end(), m.group(0), value=normalize_target(m.group("w"))))
    for m in _VESSEL_RE.finditer(text):
        out.append(Span("target", m.start(), m.end(), m.group(0), value=normalize_target(m.group(1))))
    # Reagents.
    for m in _REAGENT_RE.finditer(text):
        if _overlaps([x for x in out if x.kind == "target"], m.start(), m.end()):
            continue
        out.append(Span("reagent", m.start(), m.end(), m.group(0), value=normalize_reagent(m.group(1))))
    # Actions.
    for m in _ACTION_RE.finditer(text):
        name = next(k for k, v in m.groupdict().items() if v).rsplit("_", 1)[0]
        out.append(Span("action", m.start(), m.end(), m.group(0), value=name))
    # "pellet" is a target after an article ("the pellet"), otherwise a verb.
    drop = set()
    for i, sp in enumerate(out):
        if sp.raw.lower() == "pellet":
            noun = re.search(r"(?:the|a|each|cell)\s+$", text[max(0, sp.start - 6):sp.start], re.I) is not None
            if (sp.kind == "action" and noun) or (sp.kind == "target" and not noun):
                drop.add(i)
    out = [sp for i, sp in enumerate(out) if i not in drop]
    out.sort(key=lambda s: (s.start, s.end))
    return out


_TARGET_ALIASES = {"tubes": "tube", "wells": "well", "microcentrifuge tube": "tube", "eppendorf tube": "tube",
                   "falcon tube": "tube", "conical tube": "tube", "pcr tube": "tube", "petri dish": "dish",
                   "spin column": "column", "96-well plate": "plate", "384-well plate": "plate"}
_REAGENT_ALIASES = {"etoh": "ethanol", "h2o": "water", "ddh2o": "water", "dh2o": "water", "media": "medium",
                    "pfa": "paraformaldehyde", "tween 20": "tween-20", "dntp": "dntps", "primers": "primer",
                    "dpbs": "pbs"}


def normalize_target(t: str) -> str:
    t = re.sub(r"\s+", " ", t.strip()).lower()
    t = re.sub(r"\s*(?:–|:|to)\s*", "-", t) if re.match(rf"^{_WELL.lower()}", t, re.I) else t
    t = re.sub(r"\s*-\s*", "-", t)
    return _TARGET_ALIASES.get(t, t)


def normalize_reagent(r: str) -> str:
    r = re.sub(r"\s+", " ", r.strip()).lower()
    return _REAGENT_ALIASES.get(r, r)


def split_steps(text: str) -> list[tuple[int, int]]:
    """Split protocol text into step clauses; returns (start, end) offsets."""
    bounds: list[tuple[int, int]] = []
    pat = re.compile(r"(?:(?<=^)|(?<=\n)|(?<=[.;!?]\s)|(?<=[.;!?]))\s*(?:\(?\d{1,3}[.)]\s+|[-*•]\s+)?")
    # Simple, transparent rule: numbered items or sentence ends.
    pieces = re.split(r"(\n+|(?<=[.;!?])\s+(?=[A-Z0-9(])|\s+\d{1,3}\.\s+(?=[A-Z]))", text)
    pos = 0
    for p in pieces:
        if p is None:
            continue
        start = text.find(p, pos)
        if start < 0:
            continue
        pos = start + len(p)
        stripped = p.strip()
        if not stripped or re.fullmatch(r"[\n\s]+|\d{1,3}\.", p):
            continue
        lead = len(p) - len(p.lstrip())
        m = re.match(r"\(?\d{1,3}[.)]\s+", p.lstrip())
        if m:
            lead += m.end()
        s, e = start + lead, start + len(p.rstrip())
        if e - s >= 3:
            bounds.append((s, e))
    del pat
    return bounds
