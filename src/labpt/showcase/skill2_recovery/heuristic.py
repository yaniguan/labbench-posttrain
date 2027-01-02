"""Practitioner baseline for Skill 2: per-channel thresholds plus "replace tips and redo failed wells".

Detection uses robust z-scores and fixed thresholds on each telemetry channel:

- aspirate pressure per pipette: high outliers -> ``partial_clog``; low outliers
  -> ``underfilled_source`` when the liquid level is below expectation,
  otherwise ``air_aspiration``;
- liquid-level mismatch on any aspirate -> ``underfilled_source``;
- ``tip_present = false`` -> ``tiprack_misreg``;
- plate temperature off the setpoint -> ``temp_drift``;
- repeated identical maximal absorbance reads -> ``reader_saturation``;
- gravimetric delivery below nominal -> ``pipette_cal_offset``;
- reads off the Beer-Lambert / Henderson-Hasselbalch expectation -> ``mislabeled_stock``;
- edge-only level deficits in the survey -> ``edge_evaporation``.

Recovery drops loaded tips, skips the failed tip position, refills flagged
reservoirs to their label, resets the temperature, empties and rebuilds every
failed or unfinished well from its labeled recipe with fresh tips, tops up
evaporated wells, rereads clipped wells at a fixed 4x dilution, and rereads
everything it touched. It neither recalibrates pipettes nor corrects stock
concentrations.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from typing import Any

from .. import physchem
from ..labware import get_labware, parse_well_ref, well_path_length_cm
from ..skill1_protocol.oracle import pipette_models, plan_strokes, transfer_group
from .faults import GRAV_DENSITY_MG_PER_UL
from .planner import stock_wells

Z_THRESHOLD = 4.0
LLD_MISMATCH_MM = 0.5
TEMP_TOL_C = 1.0
GRAV_LOW_RATIO = 0.975
READ_DEV = 0.06
PH_DEV = 0.05
SURVEY_DEV = 0.03
REREAD_DILUTION = 4.0


def _robust_z(values: list[float]) -> list[float]:
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values) * 1.4826
    scale = max(mad, 0.01 * abs(med), 1e-9)
    return [(v - med) / scale for v in values]


def _label_volume(deck: Mapping[str, Any], ref: str) -> float:
    slot, name = parse_well_ref(ref)
    for w, cfg in deck["slots"][slot].get("contents", {}).items():
        if parse_well_ref(f"{slot}:{w}")[1] == name:
            return float(cfg["vol_ul"])
    return 0.0


def _is_edge(ref: str, deck: Mapping[str, Any]) -> bool:
    slot, name = parse_well_ref(ref)
    spec = get_labware(deck["slots"][slot]["labware"])
    row, col = ord(name[0]) - 65, int(name[1:])
    return row in (0, spec.rows - 1) or col in (1, spec.cols)


def _expected_abs(target: Mapping[str, Any], deck: Mapping[str, Any], ref: str) -> float:
    slot, _ = parse_well_ref(ref)
    spec = get_labware(deck["slots"][slot]["labware"])
    path = well_path_length_cm(spec, float(target["vol_ul"]))
    return physchem.beer_lambert_abs(target.get("species", {}), path, float(target["read"]["wavelength_nm"]), 7.0)


def detect(inp: Mapping[str, Any]) -> tuple[list[dict[str, Any]], set[str], dict[str, Any]]:
    """Threshold detector: ``(diagnosis, affected wells, context for recovery)``."""
    trace = [r for r in inp["trace"] if r.get("op") != "survey"]
    survey = next(r for r in inp["trace"] if r.get("op") == "survey")
    deck = inp["deck_initial"]["deck"]
    targets = inp["well_targets"]
    setpoint = float(inp["temp_setpoint_c"])
    found: dict[tuple[str, str], list[int]] = {}
    affected: set[str] = set()
    ctx: dict[str, Any] = {"refill": {}, "skip": {}, "clipped": set(), "temp": False, "evap": {}}

    def flag(kind: str, key: str, value: str, step: int) -> None:
        found.setdefault((kind, f"{key}={value}"), []).append(step)

    def next_dst(step: int) -> str | None:
        for r in trace:
            if r["step"] > step and r.get("op") == "dispense":
                return r["dst"]
        return None

    asp = [r for r in trace if r.get("op") == "aspirate" and r.get("tip_present")]
    for mount in sorted({r["pipette"] for r in asp}):
        rows = [r for r in asp if r["pipette"] == mount]
        if len(rows) < 3:
            continue
        for r, z in zip(rows, _robust_z([r["pressure_peak_kPa"] for r in rows]), strict=True):
            low_level = r["lld_expected_mm"] - r["lld_height_mm"] > LLD_MISMATCH_MM
            if z > Z_THRESHOLD:
                flag("partial_clog", "pipette", mount, r["step"])
            elif z < -Z_THRESHOLD:
                flag("underfilled_source" if low_level else "air_aspiration", "reservoir", r["src"], r["step"])
                ctx["refill"][r["src"]] = r
            else:
                continue
            dst = next_dst(r["step"])
            if dst in targets:
                affected.add(dst)
    for r in asp:
        if r["lld_expected_mm"] - r["lld_height_mm"] > LLD_MISMATCH_MM:
            flag("underfilled_source", "reservoir", r["src"], r["step"])
            ctx["refill"][r["src"]] = r
    for r in trace:
        if r.get("tip_present") is False:
            if r.get("op") == "pick_up_tip" and r.get("position"):
                flag("tiprack_misreg", "tiprack", parse_well_ref(r["position"])[0], r["step"])
                ctx["skip"][r["pipette"]] = r["position"]
            dst = next_dst(r["step"])
            if r.get("op") == "aspirate" and dst in targets:
                affected.add(dst)
        temps = r.get("temp_c")
        if temps and abs(temps[0] - setpoint) > TEMP_TOL_C:
            flag("temp_drift", "module", "temperature_module", r["step"])
            ctx["temp"] = True

    reads = {}
    for r in trace:
        for ref, v in r.get("abs_reads", {}).items():
            reads[ref] = (r["step"], v, "abs")
        for ref, v in r.get("ph_reads", {}).items():
            reads[ref] = (r["step"], v, "ph")
    abs_vals = [v for _, v, k in reads.values() if k == "abs"]
    if abs_vals:
        top = max(abs_vals)
        clipped = [ref for ref, (_, v, k) in reads.items() if k == "abs" and abs(v - top) < 1e-9]
        if len(clipped) >= 2:
            for ref in clipped:
                flag("reader_saturation", "reader", "plate_reader", reads[ref][0])
            ctx["clipped"] = set(clipped)
            affected |= set(clipped)
    ratios, ph_devs, dev_wells = [], [], []
    for ref, (step, v, kind) in reads.items():
        tgt = targets.get(ref)
        if tgt is None or ref in ctx["clipped"]:
            continue
        if kind == "abs":
            exp = _expected_abs(tgt, deck, ref)
            if exp > 0.05:
                ratios.append(v / exp)
                if abs(v / exp - 1.0) > READ_DEV:
                    dev_wells.append((ref, step))
        else:
            exp = physchem.solution_ph(tgt["species"], setpoint)
            ph_devs.append(v - exp)
            if abs(v - exp) > PH_DEV:
                dev_wells.append((ref, step))
    stocks = stock_wells(deck)
    if (ratios and abs(statistics.median(ratios) - 1.0) > READ_DEV) or (
        ph_devs and abs(statistics.median(ph_devs)) > PH_DEV
    ):
        species = next((s for t in targets.values() for s in t.get("species", {}) if s != "NaCl"), None)
        if species in stocks:
            for ref, step in dev_wells:
                flag("mislabeled_stock", "well", stocks[species], step)
                affected.add(ref)

    for mount in sorted({r["pipette"] for r in trace if "grav_mg" in r}):
        rows = [r for r in trace if "grav_mg" in r and r["pipette"] == mount and r.get("vol_requested")]
        if len(rows) >= 2:
            ratio = statistics.median(r["grav_mg"] / (r["vol_requested"] * GRAV_DENSITY_MG_PER_UL) for r in rows)
            if ratio < GRAV_LOW_RATIO:
                flag("pipette_cal_offset", "pipette", mount, rows[0]["step"])
                affected |= {r["dst"] for r in rows if r["dst"] in targets}

    deficits = {}
    for ref, h in survey["lld_heights_mm"].items():
        exp = survey["lld_expected_mm"][ref]
        tgt_h = exp if exp > 0 else 0.0
        if tgt_h > 0 and (tgt_h - h) / tgt_h > SURVEY_DEV:
            deficits[ref] = h
    edge = [r for r in deficits if _is_edge(r, deck)]
    if edge and len(edge) == len(deficits):
        flag("edge_evaporation", "plate", parse_well_ref(edge[0])[0], survey["step"])
        ctx["evap"] = {r: deficits[r] for r in edge}
        affected |= set(edge)
    elif deficits:
        affected |= set(deficits)

    diagnosis = []
    for (kind, kv), steps in sorted(found.items()):
        key, value = kv.split("=", 1)
        diagnosis.append({"fault": kind, "where": {key: value}, "evidence_steps": sorted(set(steps))[:4]})
    ctx["survey"] = survey
    return diagnosis, affected, ctx


def _loaded_tips(trace: list[dict[str, Any]]) -> list[str]:
    state: dict[str, bool] = {}
    for r in trace:
        if r.get("op") == "pick_up_tip":
            state[r["pipette"]] = True
        elif r.get("op") == "drop_tip":
            state[r["pipette"]] = False
    return sorted(m for m, loaded in state.items() if loaded)


def heuristic_solve(item: Mapping[str, Any]) -> dict[str, Any]:
    """Threshold diagnosis plus the standard 'fresh tips, redo failed wells' recovery."""
    inp = item["input"]
    diagnosis, affected, ctx = detect(inp)
    deck = inp["deck_initial"]["deck"]
    pip = pipette_models(inp["deck_initial"]["pipettes"])
    targets = inp["well_targets"]
    setpoint = float(inp["temp_setpoint_c"])
    stocks = stock_wells(deck)
    water = next(
        (f"{s}:{w}" for s, cfg in deck["slots"].items() for w, c in cfg.get("contents", {}).items() if not c.get("species")),
        None,
    )
    trace = [r for r in inp["trace"] if r.get("op") != "survey"]
    survey = ctx["survey"]

    actions: list[dict[str, Any]] = [{"op": "drop_tip", "pipette": m} for m in _loaded_tips(trace)]
    for mount, pos in sorted(ctx["skip"].items()):
        actions.append({"op": "skip_tips", "pipette": mount, "positions": [pos]})
    for src, rec in sorted(ctx["refill"].items()):
        slot, _ = parse_well_ref(src)
        spec = get_labware(deck["slots"][slot]["labware"])
        current = max(0.0, rec["lld_height_mm"]) * spec.well_area_mm2
        vol = max(100.0, _label_volume(deck, src) - current)
        vol = min(vol, spec.max_vol_ul - current)
        if vol > 0:
            actions.append({"op": "refill_reservoir", "well": src, "vol": round(vol, 1)})
    if ctx["temp"]:
        actions.append({"op": "set_temp", "celsius": setpoint})

    redo = set()
    for ref, tgt in targets.items():
        slot, _ = parse_well_ref(ref)
        spec = get_labware(deck["slots"][slot]["labware"])
        vol_est = survey["lld_heights_mm"][ref] * spec.well_area_mm2
        if ref in ctx["evap"]:
            continue
        if (ref in affected and ref not in ctx["clipped"]) or abs(vol_est / float(tgt["vol_ul"]) - 1.0) > SURVEY_DEV:
            redo.add(ref)

    removals: list[dict[str, Any]] = []
    water_items: list[tuple[str, float]] = []
    species_items: dict[str, list[tuple[str, float]]] = {}
    for ref in sorted(redo):
        tgt = targets[ref]
        slot, _ = parse_well_ref(ref)
        spec = get_labware(deck["slots"][slot]["labware"])
        vol_est = max(0.0, survey["lld_heights_mm"][ref] * spec.well_area_mm2)
        residual = vol_est
        take = vol_est - spec.dead_vol_ul - max(3.0, 0.05 * vol_est)
        if take > 1.5:
            plan = plan_strokes(take, pip)
            if plan is not None:
                mount, strokes = plan
                for v in strokes:
                    removals += [
                        {"op": "pick_up_tip", "pipette": mount},
                        {"op": "aspirate", "pipette": mount, "src": ref, "vol": v},
                        {"op": "drop_tip", "pipette": mount},
                    ]
                residual = vol_est - take
        fill = float(tgt["vol_ul"]) - residual
        if fill <= 0:
            continue
        total_species = 0.0
        for s, c in tgt.get("species", {}).items():
            if s not in stocks:
                continue
            label = physchem.composition_to_mM(*_stock_label(deck, stocks[s]))[s]
            v = c * fill / label
            species_items.setdefault(s, []).append((ref, v))
            total_species += v
        if fill - total_species > 0.5:
            water_items.append((ref, fill - total_species))
    actions += removals
    try:
        if water is not None and water_items:
            actions += transfer_group(water, water_items, pip, "always")
        for s in sorted(species_items):
            actions += transfer_group(stocks[s], species_items[s], pip, "always")
    except ValueError:
        pass
    for ref, h in sorted(ctx["evap"].items()):
        slot, _ = parse_well_ref(ref)
        spec = get_labware(deck["slots"][slot]["labware"])
        deficit = float(targets[ref]["vol_ul"]) - h * spec.well_area_mm2
        if deficit > 0:
            actions.append({"op": "topup", "well": ref, "vol": round(deficit, 2)})
    for ref in sorted(ctx["clipped"]):
        actions.append({"op": "dilute_and_reread", "well": ref, "factor": REREAD_DILUTION})
    reread = set(redo) | set(ctx["evap"])
    if ctx["temp"]:
        reread |= set(targets)
    for ref in sorted(reread - ctx["clipped"]):
        read = targets[ref].get("read")
        if read is None:
            continue
        if read["kind"] == "ph":
            actions.append({"op": "read_ph", "well": ref})
        else:
            actions.append({"op": "read_abs", "well": ref, "wavelength_nm": float(read["wavelength_nm"])})
    return {"diagnosis": diagnosis, "affected_wells": sorted(affected), "recovery": actions}


def _stock_label(deck: Mapping[str, Any], ref: str) -> tuple[dict[str, float], str]:
    slot, name = parse_well_ref(ref)
    for w, cfg in deck["slots"][slot].get("contents", {}).items():
        if parse_well_ref(f"{slot}:{w}")[1] == name:
            return dict(cfg.get("species", {})), cfg.get("unit", "mM")
    raise KeyError(ref)
