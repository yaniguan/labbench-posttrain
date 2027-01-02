"""Small in-repo unit table (UCUM-style codes) and canonical interval quantities.

Every quantity is stored as a closed interval ``[lo, hi]`` in one canonical unit per
dimension. A point value has ``lo == hi``. Canonical units:

========================  ==========  ===========================================
dimension                 canonical   notes
========================  ==========  ===========================================
volume                    ``nL``      uL, mL, L
mass                      ``mg``      ng, ug, g, kg
concentration (molar)     ``mM``      nM, uM, M
concentration (mass/vol)  ``mg/mL``   ng/uL, ug/mL, g/L
concentration (percent)   ``%``       w/v, v/v
concentration (fold)      ``x``       "1x PBS", "2-fold"
temperature               ``mCel``    milli-degrees Celsius
duration                  ``s``       ms, min, h, d
speed (rotational)        ``rpm``     never compared with ``xg``
speed (relative force)    ``xg``      never compared with ``rpm``
count                     ``1``       cycles, times, repeats
========================  ==========  ===========================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

Dimension = Literal["volume", "mass", "concentration", "temperature", "duration", "speed", "count"]
Bound = Literal["point", "range", "upper", "lower"]

QUANTITY_KINDS: tuple[str, ...] = ("volume", "mass", "concentration", "temperature", "duration", "speed", "count")


@dataclass(frozen=True)
class UnitDef:
    code: str  # UCUM-style code
    dimension: Dimension
    canonical: str
    factor: float  # canonical = value * factor + offset
    offset: float = 0.0


# Keys are lower-cased surface forms. Order of lookup is handled by the extractor (longest first).
UNIT_TABLE: dict[str, UnitDef] = {}


def _reg(forms: tuple[str, ...], code: str, dim: Dimension, canonical: str, factor: float, offset: float = 0.0) -> None:
    for f in forms:
        UNIT_TABLE[f] = UnitDef(code, dim, canonical, factor, offset)


_MU = ("u", "µ", "μ")
_reg(("nl", "nanoliter", "nanoliters", "nanolitre", "nanolitres"), "nL", "volume", "nL", 1.0)
_reg(tuple(f"{m}l" for m in _MU) + ("microliter", "microliters", "microlitre", "microlitres"), "uL", "volume", "nL", 1e3)
_reg(("ml", "milliliter", "milliliters", "millilitre", "millilitres", "cc"), "mL", "volume", "nL", 1e6)
_reg(("l", "liter", "liters", "litre", "litres"), "L", "volume", "nL", 1e9)

_reg(("ng", "nanogram", "nanograms"), "ng", "mass", "mg", 1e-6)
_reg(tuple(f"{m}g" for m in _MU) + ("microgram", "micrograms", "mcg"), "ug", "mass", "mg", 1e-3)
_reg(("mg", "milligram", "milligrams"), "mg", "mass", "mg", 1.0)
_reg(("g", "gram", "grams"), "g", "mass", "mg", 1e3)
_reg(("kg", "kilogram", "kilograms"), "kg", "mass", "mg", 1e6)

_reg(("nm",), "nmol/L", "concentration", "mM", 1e-6)
_reg(tuple(f"{m}m" for m in _MU) + ("micromolar",), "umol/L", "concentration", "mM", 1e-3)
_reg(("mm", "millimolar", "mmol/l"), "mmol/L", "concentration", "mM", 1.0)
_reg(("m", "molar", "mol/l"), "mol/L", "concentration", "mM", 1e3)
_reg(("ng/ul", "ng/µl", "ng/μl", "ug/ml", "µg/ml", "μg/ml", "mg/l"), "ug/mL", "concentration", "mg/mL", 1e-3)
_reg(("mg/ml", "g/l", "ug/ul", "µg/µl", "μg/μl"), "mg/mL", "concentration", "mg/mL", 1.0)
_reg(("%", "% (w/v)", "% (v/v)", "% w/v", "% v/v", "percent"), "%", "concentration", "%", 1.0)
_reg(("x", "×", "fold", "-fold"), "{fold}", "concentration", "x", 1.0)

_reg(("°c", "ºc", "˚c", "℃", "c", "oc", "deg c", "degc", "degrees c", "degree c", "degrees celsius", "celsius",
      "^°c"), "Cel", "temperature", "mCel", 1000.0)
_reg(("°f", "ºf", "degrees f", "fahrenheit"), "[degF]", "temperature", "mCel", 1000.0 * 5.0 / 9.0, -32.0 * 1000.0 * 5.0 / 9.0)

_reg(("ms", "msec", "millisecond", "milliseconds"), "ms", "duration", "s", 1e-3)
_reg(("s", "sec", "secs", "second", "seconds"), "s", "duration", "s", 1.0)
_reg(("min", "mins", "minute", "minutes"), "min", "duration", "s", 60.0)
_reg(("h", "hr", "hrs", "hour", "hours"), "h", "duration", "s", 3600.0)
_reg(("d", "day", "days"), "d", "duration", "s", 86400.0)

_reg(("rpm", "r.p.m.", "r/min"), "{rpm}", "speed", "rpm", 1.0)
_reg(("x g", "xg", "× g", "×g", "g-force", "rcf", "x  g"), "[g]", "speed", "xg", 1.0)

_reg(("times", "time", "cycles", "cycle", "repeats", "repeat", "rounds", "round", "washes", "passes"),
     "{count}", "count", "1", 1.0)


def lookup_unit(surface: str, *, centrifuge_context: bool = False) -> Optional[UnitDef]:
    key = surface.strip().lower()
    if centrifuge_context and key == "g":
        return UNIT_TABLE["xg"]
    return UNIT_TABLE.get(key)


def to_canonical(value: float, unit: str, *, centrifuge_context: bool = False) -> tuple[float, str, Dimension]:
    """Convert ``value`` in surface ``unit`` to (canonical value, canonical unit, dimension)."""
    u = lookup_unit(unit, centrifuge_context=centrifuge_context)
    if u is None:
        raise KeyError(f"unknown unit {unit!r}")
    return value * u.factor + u.offset, u.canonical, u.dimension


# Absolute tolerances in canonical units, used next to the relative tolerance.
ABS_TOL: dict[str, float] = {"mCel": 500.0, "s": 0.5, "nL": 1.0, "mg": 1e-6, "mM": 1e-9, "mg/mL": 1e-9,
                             "%": 1e-6, "x": 1e-6, "rpm": 0.5, "xg": 0.5, "1": 0.0}


@dataclass(frozen=True)
class Quantity:
    """A canonical interval quantity. ``point`` is set for shorthand entries with a point default."""

    dimension: Dimension
    unit: str
    lo: float
    hi: float
    bound: Bound = "point"
    raw: str = ""
    shorthand: Optional[str] = None
    point: Optional[float] = None
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi):
            raise ValueError("NaN quantity")
        if self.lo > self.hi:
            raise ValueError(f"empty interval [{self.lo}, {self.hi}]")

    @property
    def is_point(self) -> bool:
        return self.lo == self.hi

    def to_dict(self) -> dict:
        d = {"dimension": self.dimension, "unit": self.unit, "lo": self.lo, "hi": self.hi, "bound": self.bound}
        if self.raw:
            d["raw"] = self.raw
        if self.shorthand:
            d["shorthand"] = self.shorthand
        if self.point is not None:
            d["point"] = self.point
        return d

    @staticmethod
    def from_dict(d: dict) -> "Quantity":
        return Quantity(dimension=d["dimension"], unit=d["unit"], lo=float(d["lo"]), hi=float(d["hi"]),
                        bound=d.get("bound", "point"), raw=d.get("raw", ""), shorthand=d.get("shorthand"),
                        point=d.get("point"))

    def __str__(self) -> str:
        if self.is_point:
            return f"{_fmt(self.lo)} {self.unit}"
        return f"[{_fmt(self.lo)}, {_fmt(self.hi)}] {self.unit}"


def _fmt(x: float) -> str:
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.6g}"


def point(value: float, unit: str, raw: str = "") -> Quantity:
    """Build a canonical point quantity from a surface value and unit."""
    v, cu, dim = to_canonical(value, unit)
    return Quantity(dim, cu, v, v, "point", raw or f"{value} {unit}")


def interval(lo: float, hi: float, unit: str, raw: str = "", bound: Bound = "range") -> Quantity:
    a, cu, dim = to_canonical(lo, unit)
    b, _, _ = to_canonical(hi, unit)
    return Quantity(dim, cu, min(a, b), max(a, b), bound, raw or f"{lo}-{hi} {unit}")


def comparable(a: Quantity, b: Quantity) -> bool:
    return a.dimension == b.dimension and a.unit == b.unit


def widen(q: Quantity, rel_tol: float) -> tuple[float, float]:
    tol_abs = ABS_TOL.get(q.unit, 0.0)
    lo = q.lo - abs(q.lo) * rel_tol - tol_abs if math.isfinite(q.lo) else q.lo
    hi = q.hi + abs(q.hi) * rel_tol + tol_abs if math.isfinite(q.hi) else q.hi
    return lo, hi


def contains(outer: Quantity, inner: Quantity, rel_tol: float = 0.05) -> bool:
    """True when ``inner`` lies inside ``outer`` widened by the tolerance (same dimension and unit)."""
    if not comparable(outer, inner):
        return False
    lo, hi = widen(outer, rel_tol)
    return lo <= inner.lo and inner.hi <= hi


def relative_gap(a: Quantity, b: Quantity) -> float:
    """Distance between two intervals relative to their magnitude (0 when they overlap)."""
    if not comparable(a, b):
        return math.inf
    if a.hi < b.lo:
        gap = b.lo - a.hi
    elif b.hi < a.lo:
        gap = a.lo - b.hi
    else:
        return 0.0
    finite = [abs(x) for x in (a.lo, a.hi, b.lo, b.hi) if math.isfinite(x)]
    scale = max(max(finite, default=1.0), ABS_TOL.get(a.unit, 0.0), 1e-12)
    return gap / scale
