"""S2-hard: deterministic typed-IR builder and scorer for real wet-lab protocol text.

The S2 split in docs/posttrain/reward_ablation.md is saturated by SFT (exact step rate 0.971):
its held-out items are templated robot instructions and solid-state synthesis ledgers. S2-hard
replaces them with real biology protocol text (BioProBench GEN / ORD / ERR / PQA, LAB-Bench
ProtocolQA) and a richer typed IR. Gold IR is produced by `build_ir`, a deterministic rule builder
(annotator ``rule:s2h-v1``); nothing is hand-labelled or sampled from a model. The conventions
below are the label definition, and docs/posttrain/S2_HARD_SPLIT.md documents them.

IR (S2H-IR v1): a JSON list of steps ``{"action": <verb>, "params": {...}}``.

* ``action`` is from ``labpt.schema.ACTION_VOCAB`` (the S2 verb set); bio verbs are mapped by
  ``VERB_MAP`` (e.g. incubate -> wait, vortex -> stir, resuspend -> dissolve, discard -> aspirate).
* Quantity keys ``duration_s``, ``temperature_C``, ``volume_uL``, ``mass_mg``, ``speed_rpm``,
  ``speed_xg`` hold one of: a number in the canonical unit; ``[low, high]`` for a range or an
  interval convention (``high`` may be null for "at least"); or ``null`` (a hole) when the text
  names the quantity only vaguely ("briefly", "until clear", "a few uL", "max speed").
* Shorthand conventions: overnight -> duration ``[43200, 57600]`` (12-16 h); on ice ->
  temperature ``[0, 4]``; RT / room temperature -> temperature ``[20, 25]``; "up to X" ->
  ``[0, X]``; approximate values (~, about, approximately) -> the point value.
* ``repeat`` (int >= 2): "twice", "3 times", "3x", "3 x 5 min"; a "Repeat the wash ..." clause
  copies the most recent step of that verb (or the previous step) and carries its own count.
* ``target``: implicit referents only: pellet, supernatant, mixture, suspension, lysate, eluate,
  flow_through, or same_vessel ("the same tube").
* ``parallel`` (true): the step starts with meanwhile / in the meantime / while ... / during this
  time / simultaneously / in parallel / at the same time.
* ``max_lag_s``: "within N min" (N in seconds) or "immediately" (0).
* Distractor numbers are never bound: labware capacities ("a 1.5 mL tube", "18G needle"),
  concentrations (mg/mL, mM, %), numbers inside notes / expected-result sentences / figure or step
  references / "until ..." conditions, and sentences that do not start with a mapped verb.
* Every other step is one clause that starts with a mapped imperative verb; consecutive steps
  with the same verb are kept (the rule:v0 parser collapses them), and there is no step cap.

Scoring: ``exact_step_rate`` is the S2 metric (position-wise exact step equality). Field-level
fidelity is the F1 over (step, key, value) triples after aligning predicted to gold steps by verb
(Hungarian, position tiebreak); hole F1, fabrication rate (a number where gold has a hole) and
interval accuracy are reported separately. The training reward is
``gate * (0.4 action_f1 + 0.3 order_tau * coverage + 0.3 field_f1)`` with the closed-schema gate.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from labpt.schema import ACTION_VOCAB

BUILDER_VERSION = "rule:s2h-v1"
QTY_KEYS = ("duration_s", "temperature_C", "volume_uL", "mass_mg", "speed_rpm", "speed_xg")
KEY_ORDER = (*QTY_KEYS, "repeat", "target", "parallel", "max_lag_s")
TARGETS = ("pellet", "supernatant", "mixture", "suspension", "lysate", "eluate", "flow_through", "same_vessel")
OVERNIGHT_S = [43200, 57600]
ON_ICE_C = [0, 4]
ROOM_TEMP_C = [20, 25]
MAX_GOLD_STEPS = 40

PROMPT_HEADER = (
    "Convert this lab procedure into a JSON list of structured actions. "
    'Each item: {"action": <verb>, "params": {...}}. '
    "Params (omit when absent): duration_s, temperature_C, volume_uL, mass_mg, speed_rpm, speed_xg as a number "
    "in that unit, [low, high] for a range (high may be null), or null when the text gives no value; "
    "repeat (int); target (pellet|supernatant|mixture|suspension|lysate|eluate|flow_through|same_vessel); "
    "parallel (true); max_lag_s."
)

# surface verb (lowercase, imperative) -> ACTION_VOCAB verb
VERB_MAP: dict[str, str] = {}
for _verb, _forms in {
    "add": "add supplement apply treat fill cover overlay inject spike introduce fix stain counterstain block label "
           "coat dilute complement top mount embed immerse soak submerge infuse administer",
    "transfer": "transfer pipette move load collect harvest place put return replace",
    "dispense": "aliquot dispense distribute seed plate split",
    "pour": "pour",
    "aspirate": "aspirate remove discard decant withdraw drain",
    "wash": "wash rinse",
    "centrifuge": "centrifuge spin pellet microcentrifuge",
    "wait": "incubate store keep leave allow stand hold culture grow maintain equilibrate let rest",
    "stir": "mix vortex shake invert rock agitate stir triturate swirl tap flick rotate",
    "dissolve": "dissolve resuspend reconstitute solubilize",
    "heat": "heat boil warm denature bake thaw melt prewarm pre-warm autoclave",
    "cool": "cool chill freeze snap-freeze",
    "dry": "dry air-dry blot lyophilize desiccate",
    "filter": "filter strain",
    "concentrate": "concentrate evaporate",
    "purify": "purify isolate",
    "extract": "extract elute lyse grind homogenize disrupt sonicate digest",
    "measure": "measure read record image observe quantify analyze analyse count determine check examine photograph "
               "scan detect monitor visualize assess evaluate inspect weigh",
    "open": "open uncap",
    "close": "close seal cap",
    "quench": "quench",
    "degas": "degas purge",
    "crystallize": "crystallize recrystallize",
    "wipe": "wipe clean",
}.items():
    for _f in _forms.split():
        VERB_MAP[_f] = _verb
assert set(VERB_MAP.values()) <= set(ACTION_VOCAB)

_LEAD_ADVERBS = re.compile(
    r"^(?:(?:then|next|finally|subsequently|afterwards|again|now|first|second|lastly|also|carefully|gently|slowly|"
    r"quickly|rapidly|thoroughly|vigorously|briefly|immediately|optionally|optional|always)\b[,:]?\s+)+",
    re.I,
)
_STEP_NUM = re.compile(r"^\s*(?:step\s*\d+[a-z]?\s*[:.)-]?|\(?[0-9]+(?:\.[0-9]+)*[.)]?|[a-z][.)]|[ivx]+[.)]|[-•*])\s+", re.I)
_PARALLEL = re.compile(
    r"^(?:meanwhile|in the meantime|while\b[^,]*|during (?:this|the) (?:time|incubation|step|period)[^,]*|"
    r"simultaneously|in parallel|at the same time)\s*,?\s*",
    re.I,
)
_NOTE_SENT = re.compile(
    r"^\W*(?:notes?|critical(?: step)?|caution|warning|tip|pause point|troubleshooting|important|hint|attention)\b",
    re.I,
)
_ABBREV = re.compile(r"\b(approx|ca|e\.g|i\.e|fig|figs|vol|no|nos|et al|vs|min|sec|hr|hrs|conc|resp|ref|sat|aq|st)\.", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\[])")
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)"
_DASH = r"\s*(?:-|–|—|~|to)\s*"
_WORD_COUNT = {"once": 1, "twice": 2, "thrice": 3, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
               "eight": 8, "nine": 9, "ten": 10}

# Masks for distractor numbers (replaced by spaces so offsets stay aligned).
_LABWARE = (r"(?:tubes?|flasks?|bottles?|plates?|dish(?:es)?|columns?|syringes?|conical|falcon|cuvettes?|reservoirs?|"
            r"beakers?|vials?|eppendorf|microcentrifuge|microfuge|centrifuge tubes?|pcr tubes?|cryovials?|"
            r"cylinders?|needles?|chambers?|containers?|jars?|petri|tips?|loops?|filters?|wells?)")
_MASKS = [
    re.compile(r"\((?:\s*(?:see|fig\b|figure|table|note|ref|e\.g\.|i\.e\.|step|steps|optional|for example|refer)).*?\)", re.I),
    re.compile(r"\[[^\]]*\]"),
    re.compile(_NUM + r"(?:" + _DASH + _NUM + r")?\s*-?\s*(?:nl|µl|μl|ul|ml|l|mL|L|µL|μL|uL|nL)\s*-?\s*" + r"(?:\w+\s+){0,1}" + _LABWARE, re.I),
    re.compile(r"\b\d+\s*-?\s*(?:g|gauge|G)\s+needles?", re.I),
    re.compile(r"\b\d+\s*-?\s*(?:well|cm|mm)\b", re.I),
    re.compile(_NUM + r"\s*(?:mg|g|µg|μg|ug|ng|ml|mL|µl|μl|ul|uL|l|L|mol|mmol|µmol|U|IU|units?|cells?)\s*(?:/|per\s+(?!well|tube|dish|plate|sample|slide|reaction|mouse|animal))", re.I),
    re.compile(r"\buntil\b[^,;.]*", re.I),
    re.compile(r",?\s*\b(?:which|this|it) (?:takes|requires|should|will|typically|usually|may|can)\b.*$", re.I),
    re.compile(r"\b(?:od|od600|ph|a260|a280)\s*(?:of\s*)?(?:=|~)?\s*" + _NUM, re.I),
]

_TIME_UNIT = {"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "min": 60, "mins": 60, "minute": 60,
              "minutes": 60, "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "d": 86400,
              "day": 86400, "days": 86400, "week": 604800, "weeks": 604800}
_VOL_UNIT = {"nl": 1e-3, "µl": 1.0, "μl": 1.0, "ul": 1.0, "ml": 1e3, "l": 1e6}
_MASS_UNIT = {"ng": 1e-6, "µg": 1e-3, "μg": 1e-3, "ug": 1e-3, "mg": 1.0, "g": 1e3, "kg": 1e6}
_TIME_RE = re.compile(r"(?P<a>" + _NUM + r")(?:" + _DASH + r"(?P<b>" + _NUM + r"))?\s*-?\s*(?P<u>seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|hr|h|days?|d|weeks?)\b(?!\s*/)", re.I)
_TEMP_RE = re.compile(r"(?P<a>[-−–]?\s?" + _NUM + r")(?:" + r"\s*(?:-|–|—|to)\s*" + r"(?P<b>[-−]?" + _NUM + r"))?\s*(?:°|º|˚|degrees?)\s*C?\b|(?P<c>[-−–]?" + _NUM + r")\s*℃", re.I)
_VOL_RE = re.compile(r"(?P<a>" + _NUM + r")(?:" + _DASH + r"(?P<b>" + _NUM + r"))?\s*(?P<u>nl|µl|μl|ul|ml|l)\b(?!\s*/)", re.I)
_MASS_RE = re.compile(r"(?P<a>" + _NUM + r")(?:" + _DASH + r"(?P<b>" + _NUM + r"))?\s*(?P<u>ng|µg|μg|ug|mg|kg|g)\b(?!\s*/)(?!\s*(?:needle|gauge))", re.I)
_SPEED_NUM = r"(?:\d{1,3}(?:[,\u00a0\u202f ]\d{3})+|\d+(?:\.\d+)?|\.\d+)"
_RPM_RE = re.compile(r"(?P<a>" + _SPEED_NUM + r")(?:" + _DASH + r"(?P<b>" + _SPEED_NUM + r"))?\s*(?:rpm|r/min)\b", re.I)
_XG_RE = re.compile(r"(?P<a>" + _SPEED_NUM + r")(?:" + _DASH + r"(?P<b>" + _SPEED_NUM + r"))?\s*(?:[x×]\s*g|g-force|rcf)\b", re.I)
_BARE_XG_RE = re.compile(
    r"(?P<a>" + _SPEED_NUM + r")(?:" + _DASH + r"(?P<b>" + _SPEED_NUM + r"))?\s*g\b(?!\s*/)(?!\s*(?:needle|gauge|of\b))",
    re.I,
)
_CENTRIFUGE_CTX_RE = re.compile(
    r"\b(?:(?:micro)?centrifug(?:e[ds]?|ing|ation)?(?!\s+tubes?\b)|spin(?:s|ning)?(?!\s+columns?\b)|"
    r"pellet(?:s|ed|ing)?|rcf|g-force)\b",
    re.I,
)
_RPM_ADJ_SEP_RE = re.compile(
    r"[\s(\[\{,/;:=~≈\-]*(?:or|about|approx\.?|approximately|equivalent to|i\.e\.?)?[\s(\[\{,/;:=~≈\-]*",
    re.I,
)
_RANGE_PREFIX = re.compile(r"(?:up to|at most|no more than|not more than|less than|<|≤)\s*$", re.I)
_LOWER_PREFIX = re.compile(r"(?:at least|no less than|not less than|more than|over|>|≥|a minimum of|minimum of)\s*$", re.I)
_OVERNIGHT = re.compile(r"\bovernight\b|\bo/n\b", re.I)
_ON_ICE = re.compile(r"\bon ice\b", re.I)
_RT = re.compile(r"\broom temperature\b|\bRT\b|\br\.t\.?(?=\s|$|[,;)])|\bambient temperature\b")
_VAGUE_TIME = re.compile(r"\b(?:briefly|brief(?:ly)? spin|quick spin|pulse spin|a few (?:seconds|minutes|hours|days)|"
                         r"several (?:seconds|minutes|hours|days)|a (?:short|brief) (?:time|period)|for a while|"
                         r"as (?:long as )?needed|until\b)", re.I)
_VAGUE_VOL = re.compile(r"\b(?:a few|several|some|a small (?:amount|volume) of|an? (?:appropriate|sufficient|equal) "
                        r"(?:amount|volume)|excess|enough)\s+(?:(?:µl|μl|ul|ml|microliters?|milliliters?|drops?|volume)\b)", re.I)
_VAGUE_SPEED = re.compile(r"\b(?:max(?:imum|imal)?|full|top|high|low) speed\b", re.I)
_REPEAT_WORD = re.compile(r"\b(once|twice|thrice|(?:two|three|four|five|six|seven|eight|nine|ten|\d{1,2})\s+(?:more\s+)?times)\b", re.I)
_REPEAT_X = re.compile(r"(?<![\w.])(\d{1,2})\s*[x×](?=\s*(?:$|[,.;)]|with\b|in\b|for\b|each\b|using\b|and\b|"
                       r"\d+(?:\.\d+)?\s*(?:min|s|sec|h)))|(?<![\w.])[x×]\s*(\d{1,2})(?![\d.]|\s*10)", re.I)
_TARGET_RE = re.compile(r"\bthe (?:cell(?:ular)? |cell-free |resulting |remaining |clear(?:ed)? )?"
                        r"(pellets?|supernatants?|mixtures?|suspensions?|lysates?|eluates?|flow-?through)\b", re.I)
_SAME_RE = re.compile(r"\b(?:the )?same (?:tube|well|plate|dish|flask|vial|column|container|bottle)\b", re.I)
_WITHIN = re.compile(r"\bwithin (" + _NUM + r")\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h)\b", re.I)
_IMMEDIATE = re.compile(r"\bimmediately\b", re.I)
_REPEAT_CLAUSE = re.compile(r"^repeat\b", re.I)
_XREF = re.compile(r"\bsteps?\s+\d", re.I)
_CLAUSE_SPLIT = re.compile(r"\s*(?:,\s*(?:and\s+)?(?:then\s+)?|;\s*(?:then\s+)?|\s+and\s+(?:then\s+)?|\s+then\s+)(?=([A-Za-z-]+)\b)")


def _num(s: str) -> float:
    s = s.replace(",", "").replace("−", "-").replace("–", "-").replace(" ", "")
    return float(s)


def _clean(x: float) -> float | int:
    r = round(float(x), 6)
    return int(r) if r == int(r) and abs(r) < 1e12 else r


class _Clause:
    __slots__ = ("text", "masked", "action", "flags")

    def __init__(self, text: str, masked: str, action: str):
        self.text, self.masked, self.action, self.flags = text, masked, action, []


def _mask(text: str) -> tuple[str, int]:
    """Blank out distractor spans; returns (masked text, number of masked numeric tokens)."""
    out = text
    n = 0
    for rx in _MASKS:
        def _blank(m: re.Match) -> str:
            nonlocal n
            n += len(re.findall(r"\d", m.group(0)) and re.findall(_NUM, m.group(0)))
            return " " * len(m.group(0))
        out = rx.sub(_blank, out)
    return out, n


def _first_word(s: str) -> str:
    m = re.match(r"\s*([A-Za-z][A-Za-z-]*)", s)
    return m.group(1).lower() if m else ""


def segment(passage: str) -> tuple[list[tuple[str, bool]], dict[str, int]]:
    """Split a passage into (clause, parallel) pairs that start with a mapped verb."""
    stats = {"masked_numbers": 0, "skipped_numeric_sentences": 0, "xref": 0}
    clauses: list[tuple[str, bool]] = []
    for line in passage.splitlines():
        line = line.strip()
        if not line:
            continue
        prot = _ABBREV.sub(lambda m: m.group(0)[:-1] + "\x00", line)
        for sent in _SENT_SPLIT.split(prot):
            sent = sent.replace("\x00", ".").strip()
            sent = _STEP_NUM.sub("", sent, count=1).strip()
            if not sent:
                continue
            if _NOTE_SENT.match(sent):
                if re.search(r"\d", sent):
                    stats["skipped_numeric_sentences"] += 1
                continue
            parallel = False
            pm = _PARALLEL.match(sent)
            if pm:
                parallel = True
                sent = sent[pm.end():]
            sent = _LEAD_ADVERBS.sub("", sent)
            # Clause boundaries only where the next word is a mapped verb.
            parts, last = [], 0
            for m in _CLAUSE_SPLIT.finditer(sent):
                if m.group(1).lower() in VERB_MAP or m.group(1).lower() == "repeat":
                    parts.append(sent[last:m.start()])
                    last = m.end()
            parts.append(sent[last:])
            emitted = False
            for i, p in enumerate(parts):
                p = _LEAD_ADVERBS.sub("", p.strip())
                fw = _first_word(p)
                if fw in VERB_MAP or fw == "repeat":
                    if fw == "repeat" and _XREF.search(p):
                        stats["xref"] += 1
                    clauses.append((p, parallel and i == 0))
                    emitted = True
            if not emitted and re.search(r"\d", sent):
                stats["skipped_numeric_sentences"] += 1
    return clauses, stats


def _range_value(m: re.Match, scale: float, text: str, offset: float = 0.0) -> Any:
    a = _num(m.group("a")) * scale + offset
    b = m.groupdict().get("b")
    if b:
        return [_clean(a), _clean(_num(b) * scale + offset)]
    pre = text[max(0, m.start() - 24):m.start()]
    if _RANGE_PREFIX.search(pre):
        return [0, _clean(a)]
    if _LOWER_PREFIX.search(pre):
        return [_clean(a), None]
    return _clean(a)


def _collect(rx: re.Pattern, masked: str, conv) -> list[Any]:
    vals = []
    for m in rx.finditer(masked):
        v = conv(m)
        if v is not None:
            vals.append(v)
    return vals


def clause_params(text: str, action: str) -> tuple[dict[str, Any], dict[str, int]]:
    masked, n_masked = _mask(text)
    info = {"masked_numbers": n_masked, "multi_value": 0}
    p: dict[str, Any] = {}

    # speeds first, and blank them so "x g" (or bare "g" in centrifugation/rpm context) never reads as grams
    xg = _collect(_XG_RE, masked, lambda m: _range_value(m, 1.0, masked))
    masked = _XG_RE.sub(lambda m: " " * len(m.group(0)), masked)
    rpm_matches = list(_RPM_RE.finditer(masked))
    rpm = [_range_value(m, 1.0, masked) for m in rpm_matches]
    masked_after_rpm = _RPM_RE.sub(lambda m: " " * len(m.group(0)), masked)
    is_cent_ctx = action == "centrifuge" or bool(_CENTRIFUGE_CTX_RE.search(text))
    bare_spans: list[tuple[int, int]] = []
    for m in _BARE_XG_RE.finditer(masked_after_rpm):
        adj_rpm = any(
            (0 <= m.start() - rm.end() <= 16 and _RPM_ADJ_SEP_RE.fullmatch(masked[rm.end():m.start()]))
            or (0 <= rm.start() - m.end() <= 16 and _RPM_ADJ_SEP_RE.fullmatch(masked[m.end():rm.start()]))
            for rm in rpm_matches
        )
        if is_cent_ctx or adj_rpm:
            xg.append(_range_value(m, 1.0, masked_after_rpm))
            bare_spans.append((m.start(), m.end()))
    masked = masked_after_rpm
    for s0, s1 in bare_spans:
        masked = masked[:s0] + " " * (s1 - s0) + masked[s1:]

    # repeat counts ("3 x 5 min" is a repeat, not a multiplication)
    rep = None
    m = _REPEAT_X.search(masked)
    if m:
        rep = int(m.group(1) or m.group(2))
        masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
    else:
        m = _REPEAT_WORD.search(masked)
        if m:
            w = m.group(1).lower().split()[0]
            rep = _WORD_COUNT.get(w) or (int(w) if w.isdigit() else None)
    if rep is not None and rep >= 2:
        p["repeat"] = rep

    def _time(m: re.Match):
        return _range_value(m, _TIME_UNIT[m.group("u").lower()], masked)

    within = _WITHIN.search(masked)
    if within:
        p["max_lag_s"] = _clean(_num(within.group(1)) * _TIME_UNIT[within.group(2).lower()])
        masked = masked[:within.start()] + " " * (within.end() - within.start()) + masked[within.end():]
    elif _IMMEDIATE.search(text):
        p["max_lag_s"] = 0

    durs = _collect(_TIME_RE, masked, _time)
    # composite "1 h 30 min" -> one duration
    if len(durs) == 2 and all(isinstance(d, (int, float)) for d in durs) and re.search(
            r"\d\s*(?:h|hr|hours?)\s*(?:and\s*)?\d+\s*(?:min|minutes?)\b", masked, re.I):
        durs = [_clean(durs[0] + durs[1])]
    if durs:
        p["duration_s"] = durs[0]
        if len({json.dumps(d) for d in durs}) > 1:
            info["multi_value"] += 1
    elif _OVERNIGHT.search(text):
        p["duration_s"] = list(OVERNIGHT_S)
    elif _VAGUE_TIME.search(text):
        p["duration_s"] = None

    temps = []
    for m in _TEMP_RE.finditer(masked):
        if m.group("c"):
            temps.append(_clean(_num(m.group("c"))))
        else:
            a = _clean(_num(m.group("a")))
            temps.append([a, _clean(_num(m.group("b")))] if m.group("b") else a)
    if temps:
        p["temperature_C"] = temps[0]
        if len({json.dumps(t) for t in temps}) > 1:
            info["multi_value"] += 1
    elif _ON_ICE.search(text):
        p["temperature_C"] = list(ON_ICE_C)
    elif _RT.search(text):
        p["temperature_C"] = list(ROOM_TEMP_C)

    vols = _collect(_VOL_RE, masked, lambda m: _range_value(m, _VOL_UNIT[m.group("u").lower()], masked))
    if vols:
        p["volume_uL"] = vols[0]
        if len({json.dumps(v) for v in vols}) > 1:
            info["multi_value"] += 1
    elif _VAGUE_VOL.search(text):
        p["volume_uL"] = None
    masked_nov = _VOL_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masses = _collect(_MASS_RE, masked_nov, lambda m: _range_value(m, _MASS_UNIT[m.group("u").lower()], masked_nov))
    if masses:
        p["mass_mg"] = masses[0]
        if len({json.dumps(v) for v in masses}) > 1:
            info["multi_value"] += 1
    if rpm:
        p["speed_rpm"] = rpm[0]
        info["multi_value"] += int(len({json.dumps(v) for v in rpm}) > 1)
    if xg:
        p["speed_xg"] = xg[0]
        info["multi_value"] += int(len({json.dumps(v) for v in xg}) > 1)
    if not rpm and not xg and action in ("centrifuge", "stir") and _VAGUE_SPEED.search(text):
        p["speed_rpm" if action == "stir" else "speed_xg"] = None

    tm = _TARGET_RE.search(text)
    if _SAME_RE.search(text):
        p["target"] = "same_vessel"
    elif tm:
        t = tm.group(1).lower().rstrip("s").replace("-", "")
        p["target"] = "flow_through" if t.startswith("flow") else t
    return p, info


def _ordered(p: dict[str, Any]) -> dict[str, Any]:
    return {k: p[k] for k in KEY_ORDER if k in p}


def build_ir(passage: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic gold IR for a passage. Returns (steps, provenance info)."""
    clauses, stats = segment(passage)
    steps: list[dict[str, Any]] = []
    info = {"builder": BUILDER_VERSION, **stats, "multi_value": 0, "repeat_clauses": 0}
    for text, parallel in clauses:
        fw = _first_word(text)
        if fw == "repeat":
            info["repeat_clauses"] += 1
            src = None
            for verb_word, verb in VERB_MAP.items():
                if re.search(r"\b" + re.escape(verb_word) + r"(?:ing|es|s|ed)?\b", text[6:], re.I):
                    src = next((s for s in reversed(steps) if s["action"] == verb), None)
                    if src is not None:
                        break
            if src is None and steps:
                src = steps[-1]
            if src is None:
                continue
            new = {"action": src["action"], "params": {k: v for k, v in src["params"].items() if k != "repeat"}}
            m = _REPEAT_WORD.search(text) or _REPEAT_X.search(text)
            if m:
                g = m.group(1) if m.re is _REPEAT_WORD else (m.group(1) or m.group(2))
                w = g.lower().split()[0]
                rep = _WORD_COUNT.get(w) or (int(w) if w.isdigit() else 1)
                if rep >= 2:
                    new["params"]["repeat"] = rep
            new["params"] = _ordered(new["params"])
            steps.append(new)
            continue
        action = VERB_MAP[fw]
        p, cinfo = clause_params(text, action)
        info["masked_numbers"] += cinfo["masked_numbers"]
        info["multi_value"] += cinfo["multi_value"]
        if parallel:
            p["parallel"] = True
        steps.append({"action": action, "params": _ordered(p)})
    info["n_steps"] = len(steps)
    return steps, info


def render_prompt(passage: str) -> str:
    return f"{PROMPT_HEADER}\n\n{passage}"


def dumps_ir(steps: list[dict[str, Any]]) -> str:
    return json.dumps(steps, ensure_ascii=False)


# ----------------------------------------------------------------------------------- schema
def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _qty_ok(v) -> bool:
    if v is None or _is_num(v):
        return True
    return (isinstance(v, list) and len(v) == 2 and (_is_num(v[0]))
            and (v[1] is None or (_is_num(v[1]) and float(v[1]) >= float(v[0]))))


def schema_valid_s2h(obj) -> float:
    """Closed-schema gate for S2H-IR v1 (strict JSON list, closed verb set and closed typed keys)."""
    if not isinstance(obj, list) or not obj:
        return 0.0
    for a in obj:
        if not isinstance(a, dict) or set(a) - {"action", "params"} or a.get("action") not in ACTION_VOCAB:
            return 0.0
        p = a.get("params", {})
        if not isinstance(p, dict) or set(p) - set(KEY_ORDER):
            return 0.0
        for k, v in p.items():
            if k in QTY_KEYS and not _qty_ok(v):
                return 0.0
            if k == "repeat" and not (isinstance(v, int) and not isinstance(v, bool) and 2 <= v <= 100):
                return 0.0
            if k == "target" and v not in TARGETS:
                return 0.0
            if k == "parallel" and v is not True:
                return 0.0
            if k == "max_lag_s" and not (_is_num(v) and v >= 0):
                return 0.0
    return 1.0


# ----------------------------------------------------------------------------------- scoring
def _val_eq(a, b, rel_tol: float = 0.01) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if _is_num(a) and _is_num(b):
        return abs(float(a) - float(b)) <= rel_tol * max(abs(float(b)), 1e-9) + 1e-9
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(_val_eq(x, y, rel_tol) for x, y in zip(a, b))
    return a == b


def _step_field_hits(pred: dict, gold: dict) -> tuple[int, int, int]:
    """(correct fields, predicted fields, gold fields) for one aligned step pair."""
    pp, gp = pred.get("params") or {}, gold.get("params") or {}
    hits = sum(1 for k, v in gp.items() if k in pp and _val_eq(pp[k], v))
    return hits, len(pp), len(gp)


def align(pred: list[dict], gold: list[dict]) -> list[tuple[int, int]]:
    """Verb-matched alignment (Hungarian), maximising field agreement with a position tiebreak."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not pred or not gold:
        return []
    s = np.zeros((len(gold), len(pred)))
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if g.get("action") != p.get("action"):
                continue
            h, npf, ngf = _step_field_hits(p, g)
            f = 1.0 if npf + ngf == 0 else 2.0 * h / (npf + ngf)
            s[gi, pi] = 1.0 + f + 1e-3 * (1.0 - abs(gi / len(gold) - pi / len(pred)))
    r, c = linear_sum_assignment(-s)
    return [(int(g), int(p)) for g, p in zip(r, c) if s[g, p] > 0]


def _parse(text: str):
    from labpt.rewards import parse_json_strict

    return parse_json_strict(text)


def score(completion: str, gold: list[dict] | str) -> dict[str, float]:
    """All S2-hard metrics for one completion. Never raises on malformed output."""
    from labpt.rewards import _kendall_tau_indices

    if isinstance(gold, str):
        gold = json.loads(gold)
    obj = _parse(completion)
    gate = schema_valid_s2h(obj)
    pred = [x for x in obj if isinstance(x, dict)] if isinstance(obj, list) else []
    n_g, n_p = len(gold), len(pred)
    exact_pos = sum(1 for i, g in enumerate(gold) if i < n_p and pred[i] == g) if isinstance(obj, list) else 0
    out = {
        "gate": gate,
        "exact_match": float(isinstance(obj, list) and obj == gold),
        "exact_step_rate": exact_pos / max(n_g, n_p, 1),
        "action_f1": 0.0, "order": 0.0, "coverage": 0.0, "field_f1": 0.0, "field_precision": 0.0,
        "field_recall": 0.0, "n_steps": float(n_p), "n_gold_steps": float(n_g),
    }
    gold_holes = sum(1 for g in gold for v in (g.get("params") or {}).values() if v is None)
    gold_intervals = sum(1 for g in gold for v in (g.get("params") or {}).values() if isinstance(v, list))
    pairs = align(pred, gold)
    hits = n_pf = n_gf = 0
    hole_tp = hole_pred = fabricated = interval_hits = 0
    for gi, pi in pairs:
        h, a, b = _step_field_hits(pred[pi], gold[gi])
        hits, n_pf, n_gf = hits + h, n_pf + a, n_gf + b
        gp, pp = gold[gi].get("params") or {}, pred[pi].get("params") or {}
        for k, v in gp.items():
            if v is None and k in pp and pp[k] is not None:
                fabricated += 1
            if v is None and k in pp and pp[k] is None:
                hole_tp += 1
            if isinstance(v, list) and k in pp and _val_eq(pp[k], v):
                interval_hits += 1
        hole_pred += sum(1 for v in pp.values() if v is None)
    # unaligned steps still count toward field precision / recall
    n_pf += sum(len(p.get("params") or {}) for i, p in enumerate(pred) if i not in {pi for _, pi in pairs})
    n_gf += sum(len(g.get("params") or {}) for i, g in enumerate(gold) if i not in {gi for gi, _ in pairs})
    hole_pred += sum(1 for i, p in enumerate(pred) if i not in {pi for _, pi in pairs}
                     for v in (p.get("params") or {}).values() if v is None)
    if pairs:
        tp = len(pairs)
        prec, rec = tp / n_p, tp / n_g
        out["action_f1"] = 2 * prec * rec / (prec + rec)
        out["coverage"] = rec
        if tp > 1:
            by_g = [g for g, _ in sorted(pairs, key=lambda x: x[0])]
            by_p = [g for g, _ in sorted(pairs, key=lambda x: x[1])]
            tau01 = (_kendall_tau_indices(by_g, by_p) + 1.0) / 2.0
        else:
            tau01 = 1.0 if n_g == 1 else 0.0
        out["order"] = tau01 * rec
    if n_gf == 0 and n_pf == 0:
        out["field_f1"] = out["field_precision"] = out["field_recall"] = 1.0 if pairs else 0.0
    else:
        fp = hits / n_pf if n_pf else 0.0
        fr = hits / n_gf if n_gf else 0.0
        out["field_precision"], out["field_recall"] = fp, fr
        out["field_f1"] = 2 * fp * fr / (fp + fr) if fp + fr else 0.0
    out["hole_f1"] = (2 * hole_tp / (gold_holes + hole_pred)) if (gold_holes + hole_pred) else float("nan")
    out["fabrication_rate"] = fabricated / gold_holes if gold_holes else float("nan")
    out["interval_acc"] = interval_hits / gold_intervals if gold_intervals else float("nan")
    out["total"] = gate * (0.4 * out["action_f1"] + 0.3 * out["order"] + 0.3 * out["field_f1"])
    return out


def changed_fields(a: list[dict], b: list[dict]) -> set[tuple]:
    """Fields that differ between two step lists of equal length (position-wise)."""
    if len(a) != len(b):
        return {("__len__",)}
    diff = set()
    for i, (x, y) in enumerate(zip(a, b)):
        if x.get("action") != y.get("action"):
            diff.add((i, "action"))
        px, py = x.get("params") or {}, y.get("params") or {}
        for k in set(px) | set(py):
            if k not in px or k not in py or not _val_eq(px[k], py[k]):
                diff.add((i, k))
    return diff


def counterfactual_pair_metrics(pred_orig: str, pred_cf: str, gold_orig: list[dict], gold_cf: list[dict]) -> dict[str, float]:
    """Sensitivity: the prediction changes in exactly the fields the gold changes in."""
    po, pc = _parse(pred_orig), _parse(pred_cf)
    want = changed_fields(gold_orig, gold_cf)
    if not isinstance(po, list) or not isinstance(pc, list):
        return {"cf_sensitive": 0.0, "cf_exact_change": 0.0, "cf_spurious_flip": 1.0}
    got = changed_fields([x for x in po if isinstance(x, dict)], [x for x in pc if isinstance(x, dict)])
    return {
        "cf_sensitive": float(bool(want & got) or (want == got)),
        "cf_exact_change": float(want == got),
        "cf_spurious_flip": float(bool(got - want)),
    }
