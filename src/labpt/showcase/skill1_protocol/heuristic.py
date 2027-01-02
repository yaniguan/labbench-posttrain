"""Regex/slot-filling baseline for Skill 1.

The parser extracts a structured intent from the NL goal with the kind of
patterns a practitioner would write: explicit numbers with unit symbols,
"N-fold"/"1:N"/"Nx", "N points", "in duplicate/triplicate", well ranges such
as "A1 through H1", "A1-H1", "column 3", "row B", or "row B, columns 2-9",
and stock lookup by species name or alias against the deck. The extracted
intent is handed to the same compiler as the oracle, so any failure is a
language-to-intent failure.

``heuristic_oracle_intent`` is the parse-free upper bound: the same compiler
on the gold intent.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .. import physchem
from ..common.safety import SPECIES_ALIASES
from ..labware import get_labware
from .oracle import CompileError, compile_intent

_NUM = r"(\d+(?:\.\d+)?)"
_CONC_RE = re.compile(_NUM + r"\s*(mM|uM|µM|μM|nM|M)\b")
_VOL_RE = re.compile(_NUM + r"\s*(µL|uL|ul|μL|µl|mL|ml)\b")
_RANGE_RE = re.compile(r"\b([A-P])(\d{1,2})\s*(?:through|thru|to|-|–)\s*([A-P])(\d{1,2})\b")
_ROW_COLS_RE = re.compile(r"\brow ([A-P]),? columns? (\d{1,2})\s*(?:-|–|to|through)\s*(\d{1,2})\b", re.IGNORECASE)
_COLUMN_RE = re.compile(r"\bcolumn (\d{1,2})\b", re.IGNORECASE)
_ROW_RE = re.compile(r"\brow ([A-P])\b")
_SLOT_RE = re.compile(r"\bslot (\d{1,2})\b", re.IGNORECASE)
_FOLD_RES = (
    re.compile(r"(\d+)\s*-?\s*fold\b", re.IGNORECASE),
    re.compile(r"\b1\s*:\s*(\d+)\b"),
    re.compile(r"\b(\d+)x\b"),
    re.compile(r"dilution factor:?\s*(?:of\s*)?(\d+)", re.IGNORECASE),
)
_POINTS_RES = (
    re.compile(r"(\d+)\s*-?\s*points?\b", re.IGNORECASE),
    re.compile(r"number of points:?\s*(\d+)", re.IGNORECASE),
    re.compile(r"(\d+)\s+(?:dilutions|concentrations|wells in total)", re.IGNORECASE),
)
_SMALL_WORDS = {"one": 1, "two": 2, "three": 3, "single": 1, "a": 1}
_SYSTEMS = ("phosphate", "acetate", "citrate")


def _alias_table() -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    for alias, canon in SPECIES_ALIASES.items():
        table.setdefault(canon, []).append(alias)
    return table


_ALIASES = _alias_table()


def _to_mM(value: str, unit: str) -> float:
    v = float(value)
    return {"M": v * 1000.0, "mM": v, "nM": v * 1e-6}.get(unit, v * 1e-3)


def _to_ul(value: str, unit: str) -> float:
    return float(value) * (1000.0 if unit.lower() == "ml" else 1.0)


# --------------------------------------------------------------------------- deck


def _stocks(deck: Mapping[str, Any]) -> list[tuple[str, dict[str, float]]]:
    out = []
    for slot, cfg in deck["slots"].items():
        for well, wcfg in cfg.get("contents", {}).items():
            conc = physchem.composition_to_mM(dict(wcfg.get("species", {})), wcfg.get("unit", "mM"))
            out.append((f"{slot}:{well}", conc))
    return out


def _water(deck: Mapping[str, Any]) -> str | None:
    for ref, conc in _stocks(deck):
        if not conc:
            return ref
    return None


def _stock_for(deck: Mapping[str, Any], species: str) -> str | None:
    for ref, conc in _stocks(deck):
        if set(conc) == {species}:
            return ref
    return None


def _destination(deck: Mapping[str, Any], text: str) -> str | None:
    empty = [s for s, cfg in deck["slots"].items() if not cfg.get("contents")]
    for m in _SLOT_RE.finditer(text):
        if m.group(1) in empty:
            return m.group(1)
    return empty[0] if len(empty) == 1 else None


def _find_species(text: str, deck: Mapping[str, Any]) -> str | None:
    low = text.lower()
    for _, conc in _stocks(deck):
        for sp in conc:
            names = [sp, sp.replace("_", " ")] + _ALIASES.get(sp, [])
            if any(re.search(r"(?<![\w])" + re.escape(n.lower()) + r"(?![\w])", low) for n in names):
                return sp
    return None


# --------------------------------------------------------------------------- wells


def _cells_between(r0: int, c0: int, r1: int, c1: int, rows: int) -> list[tuple[int, int]]:
    if r0 == r1:
        step = 1 if c1 >= c0 else -1
        return [(r0, c) for c in range(c0, c1 + step, step)]
    if c0 == c1:
        step = 1 if r1 >= r0 else -1
        return [(r, c0) for r in range(r0, r1 + step, step)]
    start, end = (c0 - 1) * rows + r0, (c1 - 1) * rows + r1
    return [(i % rows, i // rows + 1) for i in range(start, end + 1)]


def _parse_wells(text: str, slot: str, deck: Mapping[str, Any]) -> list[str] | None:
    spec = get_labware(deck["slots"][slot]["labware"])
    cells: list[tuple[int, int]] | None = None
    m = _RANGE_RE.search(text)
    if m:
        r0, c0 = ord(m.group(1)) - 65, int(m.group(2))
        r1, c1 = ord(m.group(3)) - 65, int(m.group(4))
        cells = _cells_between(r0, c0, r1, c1, spec.rows)
    elif m := _ROW_COLS_RE.search(text):
        r = ord(m.group(1).upper()) - 65
        cells = [(r, c) for c in range(int(m.group(2)), int(m.group(3)) + 1)]
    elif m := _COLUMN_RE.search(text):
        cells = [(r, int(m.group(1))) for r in range(spec.rows)]
    elif m := _ROW_RE.search(text):
        r = ord(m.group(1)) - 65
        cells = [(r, c) for c in range(1, spec.cols + 1)]
    if not cells:
        return None
    if any(not (0 <= r < spec.rows and 1 <= c <= spec.cols) for r, c in cells):
        return None
    return [f"{slot}:{chr(65 + r)}{c}" for r, c in cells]


# --------------------------------------------------------------------------- fields


def _first_int(text: str, patterns) -> int | None:
    for pat in patterns:
        m = pat.search(text)
        if m:
            return int(m.group(1))
    return None


def _volume(text: str) -> float | None:
    m = _VOL_RE.search(text)
    return _to_ul(m.group(1), m.group(2)) if m else None


def _concs(text: str) -> list[float]:
    return [_to_mM(m.group(1), m.group(2)) for m in _CONC_RE.finditer(text)]


def _conc_list(text: str) -> list[float] | None:
    """A list such as '5, 10, 20 and 40 µM' sharing one trailing unit."""
    pat = re.compile(r"((?:\d+(?:\.\d+)?\s*(?:,\s*(?:and\s+)?|and\s+))+\d+(?:\.\d+)?)\s*(mM|uM|µM|μM|nM)\b")
    m = pat.search(text)
    if not m:
        return None
    values = re.findall(r"\d+(?:\.\d+)?", m.group(1))
    return [_to_mM(v, m.group(2)) for v in values]


def _count_word(text: str, noun_pattern: str) -> int | None:
    m = re.search(noun_pattern + r"[^:\n]*:[ \t]*(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d+|one|two|three|a|single)[ \t]+(?:\w+[ \t]+)?" + noun_pattern, text, re.IGNORECASE)
    if m:
        tok = m.group(1).lower()
        return int(tok) if tok.isdigit() else _SMALL_WORDS.get(tok)
    return None


def _parse_serial(text: str, deck: Mapping[str, Any], slot: str) -> dict[str, Any] | None:
    species = _find_species(text, deck)
    wells = _parse_wells(text, slot, deck)
    fold = _first_int(text, _FOLD_RES)
    concs = _concs(text)
    vol = _volume(text)
    if species is None or wells is None or fold is None or not concs or vol is None:
        return None
    n = _first_int(text, _POINTS_RES) or len(wells)
    if n != len(wells):
        return None
    return {
        "family": "serial_dilution",
        "species": species,
        "stock": _stock_for(deck, species),
        "diluent": _water(deck),
        "top_conc_mM": max(concs),
        "fold": fold,
        "n_points": n,
        "final_vol_ul": vol,
        "wells": wells,
    }


def _parse_curve(text: str, deck: Mapping[str, Any], slot: str) -> dict[str, Any] | None:
    species = _find_species(text, deck)
    wells = _parse_wells(text, slot, deck)
    concs = _conc_list(text)
    vol = _volume(text)
    lam_m = re.search(r"(\d{3})\s*nm", text) or re.search(r"\bA(\d{3})\b", text)
    if species is None or wells is None or not concs or vol is None or lam_m is None:
        return None
    low = text.lower()
    if "triplicate" in low:
        reps = 3
    elif "duplicate" in low:
        reps = 2
    else:
        reps = _count_word(text, r"replicates?") or 1
    blanks = _count_word(text, r"blank") or 1
    blank_last = bool(re.search(r"blanks? (?:last|at the end)|after the standards|followed by the blanks", low))
    descending = bool(re.search(r"descending|decreasing|highest to lowest|high to low", low))
    return {
        "family": "standard_curve",
        "species": species,
        "stock": _stock_for(deck, species),
        "diluent": _water(deck),
        "concs_mM": concs,
        "replicates": reps,
        "n_blanks": blanks,
        "blank_position": "last" if blank_last else "first",
        "standard_order": "descending" if descending else "ascending",
        "final_vol_ul": vol,
        "wavelength_nm": float(lam_m.group(1)),
        "wells": wells,
    }


def _parse_buffer(text: str, deck: Mapping[str, Any], slot: str) -> dict[str, Any] | None:
    low = text.lower()
    system = next((s for s in _SYSTEMS if s in low), None)
    wells = _parse_wells(text, slot, deck)
    vol = _volume(text)
    ph_m = re.search(r"\bpH(?: values)?(?: \([^)]*\))?:?\s+((?:\d+(?:\.\d+)?(?:\s*,\s*(?:and\s+)?|\s+and\s+)?)+)", text)
    ionic_m = re.search(r"ionic strength(?: of)?:?\s*" + _NUM + r"\s*M\b", text, re.IGNORECASE) or re.search(
        r"\bI\s*=\s*" + _NUM + r"\s*M\b", text
    )
    total_m = re.search(_NUM + r"\s*mM\b", text)
    if system is None or wells is None or vol is None or ph_m is None or ionic_m is None or total_m is None:
        return None
    phs = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ph_m.group(1))]
    if len(phs) != len(wells):
        return None
    bp = physchem.BUFFER_PARAMS[system]
    return {
        "family": "buffer",
        "system": system,
        "acid_stock": _stock_for(deck, bp["acid"]),
        "base_stock": _stock_for(deck, bp["base"]),
        "salt_stock": _stock_for(deck, "NaCl"),
        "water": _water(deck),
        "total_mM": float(total_m.group(1)),
        "ionic_M": float(ionic_m.group(1)),
        "final_vol_ul": vol,
        "ph_values": phs,
        "wells": wells,
    }


def parse_goal(inp: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract a structured intent from ``inp["goal"]`` and the deck, or ``None``."""
    text = inp["goal"]
    deck = inp["deck"]
    slot = _destination(deck, text)
    if slot is None:
        return None
    low = text.lower()
    if re.search(r"\bph\b|buffer", low):
        return _parse_buffer(text, deck, slot)
    if re.search(r"standard|calibrat|blank", low):
        return _parse_curve(text, deck, slot)
    if re.search(r"dilut|titrat", low):
        return _parse_serial(text, deck, slot)
    return None


def heuristic_solve(item: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the goal and compile it; an unparseable goal yields an empty protocol."""
    intent = parse_goal(item["input"])
    if intent is None or any(v is None for v in intent.values()):
        return {"actions": []}
    try:
        return compile_intent(intent, item["input"])
    except CompileError:
        return {"actions": []}


def heuristic_oracle_intent(item: Mapping[str, Any]) -> dict[str, Any]:
    """Parse-free upper bound: the heuristic's compiler applied to the gold intent."""
    return compile_intent(item["gold_intent"], item["input"])


__all__ = ["heuristic_oracle_intent", "heuristic_solve", "parse_goal"]

