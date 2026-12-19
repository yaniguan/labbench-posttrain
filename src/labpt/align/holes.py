"""Typed holes and provenance-carrying assumptions for untranslatable text.

Policy: nothing in the source is silently dropped and no gap is silently filled.
A span that cannot be turned into a checkable number becomes a Hole of one of
three kinds:

- tacit: a manual skill or manner ("gently", "by inversion").
- endpoint: a stop condition ("until clear"). It must carry a sensor
  obligation and a timeout. The timeout comes from an explicit bound in the
  text ("up to 5 min"), else from the defaults table, else it stays None and
  the hole requires human confirmation.
- judgment: an operator decision ("as needed", "or so").

A proposer (deterministic or a model) may suggest completions. A completion is
only accepted as an Assumption when it carries exactly one valid provenance:
an entry of the versioned defaults table whose interval contains the value, a
sensor check with a non-empty obligation, or an explicit human-confirm flag.
Otherwise the proposer abstains. Assumptions are scored separately from
source-grounded facts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional, Union

from .defaults import DEFAULTS_V1, DEFAULTS_VERSION
from .units import Quantity, contains

HoleKind = Literal["tacit", "endpoint", "judgment"]

TACIT_TERMS = ("gently", "carefully", "slowly", "vigorously", "thoroughly", "by inversion", "by inverting",
               "by gentle pipetting", "by pipetting up and down", "by flicking", "swirl", "dropwise", "drop-wise",
               "with care", "firmly", "quickly")
JUDGMENT_TERMS = ("as needed", "as necessary", "if necessary", "if needed", "or so", "approximately", "approx.",
                  "roughly", "to taste", "until it looks right", "until it looks ready", "eyeball", "a few",
                  "several", "a little", "for a while", "as required")
ENDPOINT_RE = re.compile(
    r"\buntil\s+(?:the\s+)?(?!it looks)([a-z][a-z\- ]{2,40}?)(?=[,.;)]|\s+(?:and|then|or)\b|$)", re.I)

# Sensor obligations for common endpoints.
ENDPOINT_SENSORS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"clear|transparent|clarif", re.I), "turbidity_below_threshold"),
    (re.compile(r"dissolv", re.I), "no_visible_solid"),
    (re.compile(r"colou?rless|colou?r", re.I), "absorbance_change"),
    (re.compile(r"dry|evaporat", re.I), "mass_stable"),
    (re.compile(r"confluen", re.I), "confluence_fraction"),
    (re.compile(r"pellet", re.I), "pellet_visible"),
    (re.compile(r"boil", re.I), "temperature_at_boiling_point"),
)


@dataclass(frozen=True)
class DefaultTableEntry:
    version: str
    key: str


@dataclass(frozen=True)
class SensorCheck:
    obligation: str


@dataclass(frozen=True)
class HumanConfirm:
    reason: str


Provenance = Union[DefaultTableEntry, SensorCheck, HumanConfirm]


@dataclass(frozen=True)
class Assumption:
    quantity: Optional[Quantity]
    provenance: Provenance
    step: Optional[int] = None


@dataclass(frozen=True)
class Abstain:
    reason: str


@dataclass(frozen=True)
class Hole:
    kind: HoleKind
    raw: str
    start: int = -1
    end: int = -1
    sensor_obligation: Optional[str] = None
    timeout_s: Optional[float] = None
    step: Optional[int] = None
    assumptions: tuple[Assumption, ...] = field(default_factory=tuple)

    @property
    def needs_human_confirm(self) -> bool:
        return self.kind == "endpoint" and (self.sensor_obligation is None or self.timeout_s is None)


def provenance_ok(a: Assumption) -> bool:
    """True when an assumption carries exactly one valid provenance."""
    p = a.provenance
    if isinstance(p, DefaultTableEntry):
        entry = DEFAULTS_V1.get(p.key)
        if p.version != DEFAULTS_VERSION or entry is None:
            return False
        return a.quantity is None or contains(entry.quantity, a.quantity, rel_tol=0.0)
    if isinstance(p, SensorCheck):
        return bool(p.obligation.strip())
    if isinstance(p, HumanConfirm):
        return bool(p.reason.strip())
    return False


def sensor_for(text: str) -> Optional[str]:
    for pat, ob in ENDPOINT_SENSORS:
        if pat.search(text):
            return ob
    return None


Proposer = Callable[[Hole], list[Assumption]]


def propose_completions(hole: Hole, proposer: Optional[Proposer] = None) -> Union[list[Assumption], Abstain]:
    """Candidate completions for a hole, each with provenance, or Abstain.

    The deterministic path uses only the defaults table and the sensor table.
    An optional proposer (for example a model) may add candidates, but every
    candidate without valid provenance is dropped.
    """
    out: list[Assumption] = []
    key = hole.raw.lower().strip()
    if key in DEFAULTS_V1:
        out.append(Assumption(DEFAULTS_V1[key].quantity, DefaultTableEntry(DEFAULTS_VERSION, key), hole.step))
    if hole.kind == "endpoint":
        ob = hole.sensor_obligation or sensor_for(hole.raw)
        if ob:
            out.append(Assumption(None, SensorCheck(ob), hole.step))
    if proposer is not None:
        for cand in proposer(hole):
            if provenance_ok(cand):
                out.append(cand)
    if not out:
        return Abstain(f"no provenance for {hole.kind} hole {hole.raw!r}")
    return out
