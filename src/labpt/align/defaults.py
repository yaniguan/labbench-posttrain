"""One versioned table for contested lab shorthand.

Before this table, the same phrase resolved to different values across the lab
repos: "overnight" was 57,600 s, 43,200 s or 720 min, and "on ice" was 0 C or
4 C. Every entry here is an interval. The point default is only used when a
caller must commit to one number, and any number taken from this table enters
the IR as an Assumption that cites the table version and key, never as a
source-grounded fact.
"""
from __future__ import annotations

from dataclasses import dataclass

from .units import Quantity

DEFAULTS_VERSION = "protoir-defaults/1"


@dataclass(frozen=True)
class DefaultEntry:
    key: str
    quantity: Quantity  # interval in canonical units, with point default set
    note: str


def _q(dim: str, unit: str, lo: float, hi: float, pt: float, key: str) -> Quantity:
    return Quantity(dim, unit, lo, hi, "range", raw=key, shorthand=key, point=pt)  # type: ignore[arg-type]


DEFAULTS_V1: dict[str, DefaultEntry] = {
    "overnight": DefaultEntry("overnight", _q("duration", "s", 12 * 3600.0, 18 * 3600.0, 16 * 3600.0, "overnight"),
                              "12-18 h; 16 h point default (assayfold, lab-verify)."),
    "on ice": DefaultEntry("on ice", _q("temperature", "mCel", 0.0, 4000.0, 4000.0, "on ice"),
                           "0-4 C; ice bath 0 C, on-ice samples about 4 C."),
    "room temperature": DefaultEntry("room temperature",
                                     _q("temperature", "mCel", 20000.0, 25000.0, 22000.0, "room temperature"),
                                     "20-25 C; 22 C point default."),
    "briefly": DefaultEntry("briefly", _q("duration", "s", 1.0, 30.0, 10.0, "briefly"),
                            "1-30 s for spins, vortexing and mixing."),
    "ice-cold": DefaultEntry("ice-cold", _q("temperature", "mCel", 0.0, 4000.0, 4000.0, "ice-cold"),
                             "0-4 C."),
    "body temperature": DefaultEntry("body temperature",
                                     _q("temperature", "mCel", 36500.0, 37500.0, 37000.0, "body temperature"),
                                     "37 C incubation."),
}

# Surface forms that map onto a table key.
SHORTHAND_FORMS: dict[str, str] = {
    "overnight": "overnight", "o/n": "overnight",
    "on ice": "on ice", "ice bath": "on ice", "ice-bath": "on ice", "ice-cooled": "on ice",
    "ice cooled": "on ice",
    "ice-cold": "ice-cold", "ice cold": "ice-cold",
    "room temperature": "room temperature", "room temp": "room temperature", "rt": "room temperature",
    "r.t.": "room temperature", "ambient temperature": "room temperature",
    "briefly": "briefly",
}


def lookup_default(key: str) -> DefaultEntry | None:
    return DEFAULTS_V1.get(SHORTHAND_FORMS.get(key.lower().strip(), key.lower().strip()))
