"""Model-based recovery planner for Skill 2.

Given a deck state at the failure point (the hidden truth for the oracle, a
hypothesis-simulated estimate for the teacher), the planner

1. fixes the instrument: drops loaded (possibly clogged or phantom) tips,
   skips misregistered tip positions, recalibrates offset pipettes, resets
   the temperature module, and refills stocks that cannot cover the plan;
2. repairs every target well that is out of tolerance with a C1V1 mass
   balance: optionally remove a fraction ``r`` of the well to waste, then add
   each species from its stock (at the stock's true concentration in the
   planning state) and water by ``topup``;
3. re-reads every well whose last read is missing, stale, clipped, or taken
   off the temperature setpoint, diluting the aliquot when the reader would
   saturate;
4. simulates the plan on a copy of the planning state and adds top-ups for
   wells still losing volume (edge evaporation stays active during recovery).

Wells already in tolerance are never touched.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..labware import parse_well_ref
from ..liquid_sim import READER_A_MAX, RECALIBRATE_RANGE, DeckState
from ..skill1_protocol.oracle import plan_strokes, pipette_models, transfer_group
from ..skill1_protocol.verifier import read_is_valid, true_absorbance
from .faults import continue_run

REPAIR_TOL = 0.008
DEFICIT_TOL = 0.0015
MIN_STROKE_UL = 1.2
TOPUP_MIN_UL = 0.01
READ_TARGET_ABS = 0.8
SATURATION_MARGIN = 0.9
REFILL_MARGIN_UL = 100.0
MAX_ITER = 4


def _norm(ref: str) -> str:
    slot, well = parse_well_ref(ref)
    return f"{slot}:{well}"


def stock_wells(deck_cfg: Mapping[str, Any]) -> dict[str, str]:
    """Map each species to the deck well whose label holds only that species."""
    from .. import physchem

    out: dict[str, str] = {}
    for slot, cfg in deck_cfg["slots"].items():
        for well, wcfg in cfg.get("contents", {}).items():
            conc = physchem.composition_to_mM(dict(wcfg.get("species", {})), wcfg.get("unit", "mM"))
            if len(conc) == 1:
                out.setdefault(next(iter(conc)), _norm(f"{slot}:{well}"))
    return out


def well_deviation(state: DeckState, ref: str, target: Mapping[str, Any]) -> float:
    """Largest relative deviation of volume or any target species amount; inf for foreign species."""
    slot, name = parse_well_ref(ref)
    w = state.slots[slot].wells.get(name)
    v_t = float(target["vol_ul"])
    if w is None or w.vol_ul <= 1e-9:
        return math.inf
    dev = abs(w.vol_ul / v_t - 1.0)
    conc = w.conc_mM()
    species = target.get("species", {})
    for s, c in conc.items():
        if s not in species and c > 1e-9:
            return math.inf
    for s, c_t in species.items():
        c = conc.get(s, 0.0)
        if c <= 0.0:
            return math.inf
        dev = max(dev, abs(c / c_t - 1.0))
    return dev


def solve_repair(
    vol: float,
    moles: Mapping[str, float],
    target_vol: float,
    target_conc: Mapping[str, float],
    stock_conc: Mapping[str, float],
    dead_ul: float,
    force_rebuild: bool = False,
) -> tuple[float, dict[str, float], float]:
    """Return ``(removed_ul, {species: stock_ul}, water_ul)`` bringing the well to its target.

    Amounts follow ``m_k (1 - r) + C_k s_k = c_k* V*`` and
    ``V (1 - r) + sum_k s_k + w = V*`` with ``r`` the removed fraction.
    """
    mt = {k: c * target_vol * 1e-3 for k, c in target_conc.items()}
    m = {k: moles.get(k, 0.0) for k in target_conc}
    cs = {k: stock_conc[k] * 1e-3 for k in target_conc}
    r_max = max(0.0, (vol - dead_ul - 1.0) / vol) if vol > 0.0 else 0.0
    r = 0.0
    for k in target_conc:
        if m[k] > mt[k]:
            r = max(r, 1.0 - mt[k] / m[k])
    a = target_vol - sum(mt[k] / cs[k] for k in target_conc)
    b = vol - sum(m[k] / cs[k] for k in target_conc)
    if b > 1e-12 and a < b:
        r = max(r, 1.0 - a / b)
    if force_rebuild:
        r = r_max

    def amounts(rr: float) -> tuple[dict[str, float], float]:
        s = {k: max(0.0, (mt[k] - m[k] * (1.0 - rr)) / cs[k]) for k in target_conc}
        return s, target_vol - vol * (1.0 - rr) - sum(s.values())

    for _ in range(4):
        if 0.0 < r * vol < MIN_STROKE_UL:
            r = min(r_max, MIN_STROKE_UL / vol)
        s, _w = amounts(r)
        bumped = False
        for k, sk in s.items():
            if 0.0 < sk < MIN_STROKE_UL and m[k] > 0.0:
                if sk * cs[k] < 0.002 * mt[k]:
                    continue
                need = 1.0 - (mt[k] - cs[k] * MIN_STROKE_UL) / m[k]
                if need > r + 1e-12:
                    r = min(r_max, need)
                    bumped = True
        if not bumped:
            break
    r = min(r, r_max)
    s, w = amounts(r)
    s = {k: (0.0 if v * cs[k] < 0.002 * mt[k] and v < MIN_STROKE_UL else v) for k, v in s.items()}
    return r * vol, s, max(0.0, w)


def _owner(state: DeckState, rack_slot: str) -> str | None:
    for mount, p in state.pipettes.items():
        if rack_slot in p.tipracks:
            return mount
    return None


def instrument_fixes(state: DeckState, setpoint_c: float) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for mount in sorted(state.pipettes):
        if state.pipettes[mount].tip is not None:
            actions.append({"op": "drop_tip", "pipette": mount})
    for slot in sorted(state.tipracks, key=int):
        rack = state.tipracks[slot]
        bad = sorted(rack.misregistered - rack.used - rack.missing)
        owner = _owner(state, slot)
        if bad and owner is not None:
            actions.append({"op": "skip_tips", "pipette": owner, "positions": [f"{slot}:{w}" for w in bad]})
    for mount in sorted(state.pipettes):
        cal = state.pipettes[mount].cal_factor
        if abs(cal - 1.0) > 1e-4:
            f = min(max(1.0 / cal, RECALIBRATE_RANGE[0]), RECALIBRATE_RANGE[1])
            actions.append({"op": "recalibrate", "pipette": mount, "factor": round(f, 6)})
    if state.temp_module_slot is not None:
        drifting = any(d["active"] for d in state.latent_faults.get("temp_drift", []))
        plate_t = state.slots[state.temp_module_slot].temp_c
        if drifting or abs(plate_t - setpoint_c) > 0.05 or abs(state.temp_module_c - setpoint_c) > 0.05:
            actions.append({"op": "set_temp", "celsius": setpoint_c})
    return actions


def _simulate(state: DeckState, actions: Sequence[Any]) -> DeckState:
    s = state.copy()
    continue_run(s, actions)
    return s


def _read_actions(state: DeckState, targets: Mapping[str, Any], setpoint_c: float) -> list[dict[str, Any]]:
    a_max = state.latent_faults.get("reader_saturation", {}).get("a_max", READER_A_MAX)
    out = []
    for ref, tgt in targets.items():
        read = tgt.get("read")
        if read is None or read_is_valid(state, ref, read, setpoint_c):
            continue
        if read.get("kind") == "ph":
            out.append({"op": "read_ph", "well": ref})
            continue
        lam = float(read["wavelength_nm"])
        a = true_absorbance(state, ref, lam, setpoint_c)
        if a >= SATURATION_MARGIN * min(a_max, READER_A_MAX):
            factor = math.ceil(a / READ_TARGET_ABS * 100.0) / 100.0
            out.append({"op": "dilute_and_reread", "well": ref, "factor": factor, "wavelength_nm": lam})
        else:
            out.append({"op": "read_abs", "well": ref, "wavelength_nm": lam})
    return out


def plan_recovery(
    state: DeckState,
    inp: Mapping[str, Any],
    *,
    force_rebuild: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Recovery actions for ``state`` (not modified). ``force_rebuild`` wells are emptied and remade."""
    deck_cfg = inp["deck_initial"]["deck"]
    pip = pipette_models(inp["deck_initial"]["pipettes"])
    targets = inp["well_targets"]
    setpoint = float(inp["temp_setpoint_c"])
    stocks = stock_wells(deck_cfg)
    forced = {_norm(r) for r in force_rebuild}

    fixes = instrument_fixes(state, setpoint)
    post = _simulate(state, fixes)
    cal = {m: p.cal_factor for m, p in post.pipettes.items()}

    removals: list[dict[str, Any]] = []
    additions: dict[str, list[tuple[str, float]]] = {}
    topups: dict[str, float] = {}
    touched: set[str] = set()
    for ref, tgt in targets.items():
        if ref not in forced and well_deviation(post, ref, tgt) <= REPAIR_TOL:
            continue
        slot, name = parse_well_ref(ref)
        lw = post.slots[slot]
        w = lw.wells.get(name)
        vol = w.vol_ul if w is not None else 0.0
        moles = dict(w.moles_umol) if w is not None else {}
        species = tgt.get("species", {})
        if any(s not in stocks for s in species):
            continue
        conc = {s: post.well(stocks[s]).conc_mM().get(s, 0.0) for s in species}
        if any(c <= 0.0 for c in conc.values()):
            continue
        removed, adds, water = solve_repair(
            vol, moles, float(tgt["vol_ul"]), species, conc, lw.spec.dead_vol_ul, force_rebuild=ref in forced
        )
        if removed > 0.0:
            plan = plan_strokes(removed, pip, cal)
            if plan is not None:
                mount, strokes = plan
                for v in strokes:
                    removals += [
                        {"op": "pick_up_tip", "pipette": mount},
                        {"op": "aspirate", "pipette": mount, "src": ref, "vol": v},
                        {"op": "drop_tip", "pipette": mount},
                    ]
        for s, v in adds.items():
            if v > 0.0:
                additions.setdefault(s, []).append((ref, v))
        if water > TOPUP_MIN_UL:
            topups[ref] = water
        touched.add(ref)

    add_actions: list[dict[str, Any]] = []
    draws: dict[str, float] = {}
    for s in sorted(additions):
        items = additions[s]
        foreign = any(set(targets[r].get("species", {})) - {s} for r, _ in items)
        add_actions += transfer_group(stocks[s], items, pip, "always" if foreign else "once", cal)
        draws[stocks[s]] = draws.get(stocks[s], 0.0) + sum(v for _, v in items)

    refills: list[dict[str, Any]] = []
    for ref, need in sorted(draws.items()):
        slot, name = parse_well_ref(ref)
        lw = post.slots[slot]
        w = lw.wells[name]
        floor = lw.spec.dead_vol_ul + 30.0
        for f in post.latent_faults.get("air_aspiration", []):
            if f["well"] == ref:
                floor = max(floor, (f["z_mm"] + 0.5) * lw.spec.well_area_mm2)
        required = need * 1.03 + floor
        if w.vol_ul < required:
            vol = min(required - w.vol_ul + REFILL_MARGIN_UL, lw.spec.max_vol_ul - w.vol_ul)
            refills.append({"op": "refill_reservoir", "well": ref, "vol": round(vol, 1)})

    evap_wells = {
        _norm(r) for e in state.latent_faults.get("evaporation", []) for r in e["wells"] if _norm(r) in targets
    }
    watch = touched | evap_wells
    base = fixes + refills + removals + add_actions
    for _ in range(MAX_ITER):
        topup_actions = [{"op": "topup", "well": r, "vol": round(v, 3)} for r, v in sorted(topups.items()) if v > TOPUP_MIN_UL]
        pre_read = base + topup_actions
        after = _simulate(state, pre_read)
        reads = _read_actions(after, targets, setpoint)
        final = _simulate(state, pre_read + reads)
        changed = False
        for ref in sorted(watch):
            tgt = targets[ref]
            slot, name = parse_well_ref(ref)
            w = final.slots[slot].wells.get(name)
            if w is None:
                continue
            deficit = float(tgt["vol_ul"]) - w.vol_ul
            if deficit > DEFICIT_TOL * float(tgt["vol_ul"]):
                topups[ref] = topups.get(ref, 0.0) + deficit
                changed = True
        if not changed:
            return pre_read + reads
    topup_actions = [{"op": "topup", "well": r, "vol": round(v, 3)} for r, v in sorted(topups.items()) if v > TOPUP_MIN_UL]
    pre_read = base + topup_actions
    return pre_read + _read_actions(_simulate(state, pre_read), targets, setpoint)

