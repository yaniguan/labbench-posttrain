"""Compact, invertible prompt view of a Skill 2 task input.

The raw public input carries one JSON object per trace step with 5-decimal
sensor values, which made recovery prompts about 9k tokens at the median. The
compact view keeps every observed channel and renders the trace as one
whitespace-separated row per step, with a per-op column schema:

    P step pip pos tip dT                    pick_up_tip
    A step pip src vol tip pk pl lld dl dT   aspirate
    D step pip dst vol tip grav dT           dispense
    X step pip dT                            drop_tip
    R step well abs dT                       read_abs (wavelength in abs_wavelength_nm)
    H step well pH dT                        read_ph
    S well lld dl                            final liquid-level survey

``dl`` is the measured minus the expected liquid level in 0.01 mm.

``pip`` is ``L``/``R`` (left/right), ``tip`` is ``1``/``0``, an aspirate ``vol``
of ``=`` means the sum of the dispense volumes that follow it, pressures are in Pa
(3 significant figures), ``dT`` is the plate temperature minus the setpoint in
0.01 C, ``-`` marks a missing value, and any other op is written as
``J {json}``. Sensor values are rounded to at most about one third of their
noise SD (see ``ROUNDING``), so the diagnostic signal is preserved. The
per-step clock is dropped (no diagnosis uses it; ``clock_end_s`` keeps the run
time). Well targets with the same specification are grouped (their wells
as column-major ranges such as ``6:A10-C10`` when that is exact), tip-rack
``missing`` lists become column-major ranges (``A1-H4``), runs of single-well
``read_abs``/``read_ph`` protocol actions become one action with a ``wells``
list, and integral floats are written as integers.

``compact_input`` builds the view, ``render_compact`` / ``parse_compact`` turn it
into prompt text and back exactly, and ``expand_input`` rebuilds a raw-format
input (rounded values) so the teacher and heuristic can be run on exactly what
the prompt shows.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

PIP = {"left": "L", "right": "R"}
PIP_INV = {v: k for k, v in PIP.items()}
OP_CODES = {"pick_up_tip": "P", "aspirate": "A", "dispense": "D", "drop_tip": "X", "read_abs": "R", "read_ph": "H"}
OP_INV = {v: k for k, v in OP_CODES.items()}
# Decimal places per channel; noise SDs are pressure 1.5% (values ~0.1-1 kPa), level 0.05 mm,
# gravimetry 0.08 mg, absorbance >= 0.002, pH 0.005, temperature 0.05 C, survey 0.03 mm.
# Pressures use significant figures (PRESSURE_SIG, in Pa); dT is an integer in 0.01 C.
ROUNDING = {"lld": 2, "lldx": 2, "grav": 2, "abs": 4, "pH": 3, "survey": 2}
PRESSURE_SIG = 3
COLUMNS = {
    "P": ("step", "pip", "pos", "tip", "dT"),
    "A": ("step", "pip", "src", "vol", "tip", "pk", "pl", "lld", "dl", "dT"),
    "D": ("step", "pip", "dst", "vol", "tip", "grav", "dT"),
    "X": ("step", "pip", "dT"),
    "R": ("step", "well", "abs", "dT"),
    "H": ("step", "well", "pH", "dT"),
}
READ_OPS = ("read_abs", "read_ph")
RAW_KEY = {
    "pip": "pipette",
    "pos": "position",
    "src": "src",
    "dst": "dst",
    "well": "well",
    "vol": "vol_requested",
    "tip": "tip_present",
    "pk": "pressure_peak_kPa",
    "pl": "pressure_plateau_kPa",
    "lld": "lld_height_mm",
    "lldx": "lld_expected_mm",
    "grav": "grav_mg",
    "wl": "wavelength_nm",
}
TRACE_HEADER = "Trace (one row per step; columns per op as in the schema):"
ROWS = "ABCDEFGH"


def _num(v: float, places: int | None = None) -> str:
    if places is not None:
        v = round(float(v), places)
    if float(v) == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(float(v))


def _sig(v: float, digits: int) -> float:
    if v == 0 or not math.isfinite(v):
        return 0.0
    return round(float(v), digits - 1 - int(math.floor(math.log10(abs(v)))))


def _intify(v: Any) -> Any:
    """Integral floats become ints (JSON ``427`` instead of ``427.0``); numerically unchanged."""
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return int(v)
    if isinstance(v, dict):
        return {k: _intify(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_intify(x) for x in v]
    return v


def _group_reads(actions: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for a in actions:
        single = isinstance(a, Mapping) and a.get("op") in READ_OPS and isinstance(a.get("well"), str) and set(a) <= {"op", "well", "wavelength_nm"}
        prev = out[-1] if out else None
        if single and isinstance(prev, Mapping) and "wells" in prev and prev["op"] == a["op"] and prev.get("wavelength_nm") == a.get("wavelength_nm"):
            prev["wells"].append(a["well"])
        elif single:
            g = {"op": a["op"], "wells": [a["well"]]}
            if "wavelength_nm" in a:
                g["wavelength_nm"] = a["wavelength_nm"]
            out.append(g)
        else:
            out.append(a)
    return out


def _ungroup_reads(actions: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for a in actions:
        if isinstance(a, Mapping) and a.get("op") in READ_OPS and "wells" in a:
            for w in a["wells"]:
                r = {"op": a["op"], "well": w}
                if "wavelength_nm" in a:
                    r["wavelength_nm"] = a["wavelength_nm"]
                out.append(r)
        else:
            out.append(a)
    return out


def _parse_num(s: str) -> float | None:
    return None if s == "-" else float(s)


# --------------------------------------------------------------------------- tip racks


def _rack_index(pos: str) -> int:
    return (int(pos[1:]) - 1) * 8 + ROWS.index(pos[0])


def _rack_pos(i: int) -> str:
    return f"{ROWS[i % 8]}{i // 8 + 1}"


def encode_positions(positions: Sequence[str]) -> str | list[str]:
    """Column-major ranges (``A1-H4,A6``) when every position is a 96-rack well, else the list."""
    try:
        idx = [_rack_index(p) for p in positions]
    except (ValueError, IndexError):
        return list(positions)
    if [_rack_pos(i) for i in idx] != list(positions) or idx != sorted(set(idx)):
        return list(positions)
    runs: list[str] = []
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        runs.append(_rack_pos(idx[i]) if i == j else f"{_rack_pos(idx[i])}-{_rack_pos(idx[j])}")
        i = j + 1
    return ",".join(runs)


def decode_positions(enc: str | list[str]) -> list[str]:
    if isinstance(enc, list):
        return list(enc)
    out: list[str] = []
    for run in filter(None, enc.split(",")):
        a, _, b = run.partition("-")
        lo, hi = _rack_index(a), _rack_index(b or a)
        out += [_rack_pos(i) for i in range(lo, hi + 1)]
    return out


# --------------------------------------------------------------------------- trace rows


def _cell(rec: Mapping[str, Any], col: str, setpoint: float) -> str:
    if col == "step":
        return str(int(rec["step"]))
    if col == "dT":
        t = rec.get("temp_c") or []
        return str(int(round((float(t[0]) - setpoint) * 100.0))) if t else "-"
    if col in ("pk", "pl"):
        v = rec.get(RAW_KEY[col])
        return "-" if v is None else _num(_sig(float(v) * 1000.0, PRESSURE_SIG))
    if col == "dl":
        h, e = rec.get("lld_height_mm"), rec.get("lld_expected_mm")
        return "-" if h is None or e is None else _dl(h, e)
    if col in ("abs", "pH"):
        reads = rec.get("abs_reads" if col == "abs" else "ph_reads") or {}
        return _num(next(iter(reads.values())), ROUNDING[col]) if reads else "-"
    v = rec.get(RAW_KEY[col])
    if v is None:
        return "-"
    if col == "pip":
        return PIP[v]
    if col == "tip":
        return "1" if v else "0"
    if col in ("pos", "src", "dst", "well"):
        return str(v)
    return _num(v, ROUNDING.get(col))


def _dl(h: float, e: float) -> str:
    return str(int(round((round(float(h), ROUNDING["lld"]) - float(e)) * 100.0)))


def _row_encodable(rec: Mapping[str, Any], wavelength: float | None) -> bool:
    code = OP_CODES.get(rec.get("op", ""))
    if code is None:
        return False
    if code == "R" and rec.get("wavelength_nm") != wavelength:
        return False
    if code == "A" and (rec.get("lld_height_mm") is None) != (rec.get("lld_expected_mm") is None):
        return False
    cols = COLUMNS[code]
    covered = {"step", "op", "temp_c", "clock_s"} | {RAW_KEY[c] for c in cols if c in RAW_KEY}
    if code == "A":
        covered.add("lld_expected_mm")
    if code == "R":
        covered.add("wavelength_nm")
    if "abs" in cols:
        covered.add("abs_reads")
    if "pH" in cols:
        covered.add("ph_reads")
    if set(rec) - covered:
        return False
    if rec.get("pipette") is not None and rec["pipette"] not in PIP:
        return False
    if len(rec.get("temp_c") or []) > 1:
        return False
    for key in ("abs_reads", "ph_reads"):
        reads = rec.get(key)
        if reads is not None and (len(reads) != 1 or next(iter(reads)) != rec.get("well")):
            return False
    return True


def encode_row(rec: Mapping[str, Any], setpoint: float, wavelength: float | None = None) -> str:
    if not _row_encodable(rec, wavelength):
        return "J " + json.dumps(rec, separators=(",", ":"), sort_keys=True)
    code = OP_CODES[rec["op"]]
    return " ".join([code, *(_cell(rec, c, setpoint) for c in COLUMNS[code])])


def decode_row(line: str, setpoint: float, wavelength: float | None = None) -> dict[str, Any]:
    code, _, rest = line.partition(" ")
    if code == "J":
        return json.loads(rest)
    cells = rest.split(" ")
    cols = COLUMNS[code]
    if len(cells) != len(cols):
        raise ValueError(f"trace row has {len(cells)} cells, expected {len(cols)}: {line!r}")
    rec: dict[str, Any] = {"step": int(cells[0]), "op": OP_INV[code]}
    if code == "R":
        rec["wavelength_nm"] = wavelength
    for col, s in zip(cols[1:], cells[1:], strict=True):
        if s == "-":
            continue
        if col == "dT":
            rec["temp_c"] = [round(setpoint + int(s) / 100.0, 6)]
        elif col in ("pk", "pl"):
            rec[RAW_KEY[col]] = float(s) / 1000.0
        elif col == "dl":
            rec["lld_expected_mm"] = round(rec["lld_height_mm"] - int(s) / 100.0, 6)
        elif col == "abs":
            rec["abs_reads"] = {rec["well"]: float(s)}
        elif col == "pH":
            rec["ph_reads"] = {rec["well"]: float(s)}
        elif col == "pip":
            rec["pipette"] = PIP_INV[s]
        elif col == "tip":
            rec["tip_present"] = s == "1"
        elif col in ("pos", "src", "dst", "well"):
            rec[RAW_KEY[col]] = s
        elif col == "vol" and s == "=":
            rec["vol_requested"] = "="
        else:
            rec[RAW_KEY[col]] = float(s)
    return rec


def _following_dispense_sum(trace: Sequence[Mapping[str, Any]], i: int) -> float | None:
    """Sum (in order) of ``vol_requested`` over the dispense rows right after row ``i``."""
    total, n = 0.0, 0
    for rec in trace[i + 1:]:
        if rec.get("op") != "dispense" or not isinstance(rec.get("vol_requested"), (int, float)):
            break
        total += rec["vol_requested"]
        n += 1
    return total if n else None


def encode_survey(rec: Mapping[str, Any]) -> list[str]:
    exp = rec.get("lld_expected_mm", {})
    places = ROUNDING["survey"]
    return [
        f"S {w} {_num(h, places)} {str(int(round((round(float(h), places) - float(exp[w])) * 100.0))) if w in exp else '-'}"
        for w, h in rec["lld_heights_mm"].items()
    ]


def decode_survey(lines: Sequence[str], step: int) -> dict[str, Any]:
    heights: dict[str, float] = {}
    expected: dict[str, float] = {}
    for line in lines:
        _, w, h, d = line.split(" ")
        heights[w] = float(h)
        if d != "-":
            expected[w] = round(float(h) - int(d) / 100.0, 6)
    return {"step": step, "op": "survey", "lld_heights_mm": heights, "lld_expected_mm": expected}


# --------------------------------------------------------------------------- whole input


def _plate_rows(deck_initial: Mapping[str, Any] | None, slot: str) -> int | None:
    try:
        from ..labware import get_labware

        return int(get_labware(deck_initial["deck"]["slots"][slot]["labware"]).rows)
    except (KeyError, TypeError, ValueError):
        return None


def encode_wells(wells: Sequence[str], deck_initial: Mapping[str, Any] | None) -> str | list[str]:
    """``"6:A10-C10,E10"`` (column-major runs on one plate) when exactly invertible, else the list."""
    slots = {w.partition(":")[0] for w in wells}
    if len(slots) != 1 or not all(":" in w for w in wells):
        return list(wells)
    slot = slots.pop()
    n_rows = _plate_rows(deck_initial, slot)
    if not n_rows or n_rows > 26:
        return list(wells)
    names = [w.partition(":")[2] for w in wells]
    try:
        idx = [(int(n[1:]) - 1) * n_rows + (ord(n[0]) - 65) for n in names]
    except (ValueError, IndexError):
        return list(wells)
    if any(i < 0 for i in idx) or idx != sorted(set(idx)) or [_well_name(i, n_rows) for i in idx] != names:
        return list(wells)
    runs: list[str] = []
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        a, b = _well_name(idx[i], n_rows), _well_name(idx[j], n_rows)
        runs.append(a if i == j else f"{a}-{b}")
        i = j + 1
    return f"{slot}:" + ",".join(runs)


def _well_name(i: int, n_rows: int) -> str:
    return f"{chr(65 + i % n_rows)}{i // n_rows + 1}"


def decode_wells(enc: str | list[str], deck_initial: Mapping[str, Any] | None) -> list[str]:
    if isinstance(enc, list):
        return list(enc)
    slot, _, body = enc.partition(":")
    n_rows = _plate_rows(deck_initial, slot)
    if not n_rows:
        raise ValueError(f"cannot decode well range {enc!r}: unknown labware in slot {slot}")
    out: list[str] = []
    for run in filter(None, body.split(",")):
        a, _, b = run.partition("-")
        lo = (int(a[1:]) - 1) * n_rows + (ord(a[0]) - 65)
        hi = (int((b or a)[1:]) - 1) * n_rows + (ord((b or a)[0]) - 65)
        out += [f"{slot}:{_well_name(i, n_rows)}" for i in range(lo, hi + 1)]
    return out


def _group_targets(targets: Mapping[str, Any], deck_initial: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for well, spec in targets.items():
        key = json.dumps(spec, sort_keys=True)
        groups.setdefault(key, {"wells": [], **spec})["wells"].append(well)
    out = list(groups.values())
    # Ranges only when the grouped order reproduces the original well order exactly.
    if [w for g in out for w in g["wells"]] == list(targets):
        for g in out:
            g["wells"] = encode_wells(g["wells"], deck_initial)
    return out


def _ungroup_targets(groups: Sequence[Mapping[str, Any]], deck_initial: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in groups:
        spec = {k: v for k, v in g.items() if k != "wells"}
        for w in decode_wells(g["wells"], deck_initial):
            out[w] = json.loads(json.dumps(spec))
    return out


def compact_input(inp: Mapping[str, Any]) -> dict[str, Any]:
    """Compact view of a public recovery input (JSON-serializable, see module docstring)."""
    out: dict[str, Any] = {}
    setpoint = float(inp.get("temp_setpoint_c", 25.0))
    for k, v in inp.items():
        if k == "trace":
            continue
        if k == "deck_initial":
            v = json.loads(json.dumps(v))
            for racks in v.get("tipracks", {}).values():
                for rack in racks:
                    if "missing" in rack:
                        rack["missing"] = encode_positions(rack["missing"])
        elif k == "well_targets":
            v = _group_targets(v, inp.get("deck_initial"))
        elif k == "protocol" and isinstance(v, Mapping) and isinstance(v.get("actions"), list):
            v = dict(v, actions=_group_reads(json.loads(json.dumps(v["actions"]))))
        out[k] = _intify(v)
    rows: list[str] = []
    survey_step = None
    trace = list(inp.get("trace", []))
    clocks = [float(r["clock_s"]) for r in trace if "clock_s" in r]
    wls = {r.get("wavelength_nm") for r in trace if r.get("op") == "read_abs"}
    wavelength = wls.pop() if len(wls) == 1 else None
    if wavelength is not None:
        out["abs_wavelength_nm"] = _intify(wavelength)
    for i, rec in enumerate(trace):
        if rec.get("op") == "survey" and set(rec) <= {"step", "op", "lld_heights_mm", "lld_expected_mm"}:
            survey_step = int(rec["step"])
            rows += encode_survey(rec)
            continue
        row = encode_row(rec, setpoint, wavelength)
        if row.startswith("A ") and rec.get("vol_requested") is not None and rec["vol_requested"] == _following_dispense_sum(trace, i):
            cells = row.split(" ")
            cells[1 + COLUMNS["A"].index("vol")] = "="
            row = " ".join(cells)
        rows.append(row)
    if clocks:
        out["clock_end_s"] = round(max(clocks))
    if survey_step is not None:
        out["survey_step"] = survey_step
    out["trace"] = rows
    return out


def expand_input(view: Mapping[str, Any]) -> dict[str, Any]:
    """Raw-format input rebuilt from the compact view (sensor values as rounded in the prompt)."""
    out: dict[str, Any] = {}
    setpoint = float(view.get("temp_setpoint_c", 25.0))
    for k, v in view.items():
        if k in ("trace", "survey_step", "clock_end_s", "abs_wavelength_nm"):
            continue
        if k == "deck_initial":
            v = json.loads(json.dumps(v))
            for racks in v.get("tipracks", {}).values():
                for rack in racks:
                    if "missing" in rack:
                        rack["missing"] = decode_positions(rack["missing"])
        elif k == "well_targets":
            v = _ungroup_targets(v, view.get("deck_initial"))
        elif k == "protocol" and isinstance(v, Mapping) and isinstance(v.get("actions"), list):
            v = dict(v, actions=_ungroup_reads(v["actions"]))
        out[k] = v
    trace = [decode_row(line, setpoint, view.get("abs_wavelength_nm")) for line in view["trace"] if not line.startswith("S ")]
    for i, rec in enumerate(trace):
        if rec.get("vol_requested") == "=":
            rec["vol_requested"] = _following_dispense_sum(trace, i)
    survey = [line for line in view["trace"] if line.startswith("S ")]
    if survey:
        trace.append(decode_survey(survey, int(view["survey_step"])))
    out["trace"] = trace
    return out


def render_compact(view: Mapping[str, Any]) -> str:
    """JSON of everything but the trace, then the trace rows one per line."""
    head = {k: v for k, v in view.items() if k != "trace"}
    return json.dumps(head, separators=(",", ":"), ensure_ascii=True) + "\n" + TRACE_HEADER + "\n" + "\n".join(view["trace"])


def parse_compact(text: str) -> dict[str, Any]:
    head, sep, rows = text.partition("\n" + TRACE_HEADER + "\n")
    if not sep:
        raise ValueError("recovery task text has no trace block")
    view = json.loads(head)
    view["trace"] = rows.split("\n") if rows else []
    return view
