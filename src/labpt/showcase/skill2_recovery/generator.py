"""Deterministic Skill 2 item generator (run diagnosis and recovery).

``generate_skill2_item(seed, split)``:

1. samples a Skill-1 standard curve or buffer protocol on a 96-well plate that
   sits on a temperature module, with partially used tip racks;
2. samples 1-3 faults (90% one or two in-distribution) with physical
   parameters; OOD items use held-out fault pairs, severities 1.5x beyond the
   training range, or three faults;
3. runs the protocol with the faults, stops at the failure point, snapshots
   the true deck state (latent faults still active), and records the noisy
   observable trace with one red-herring transient;
4. keeps the scenario only if every fault left a signature before the failure
   point and at least one target well is out of spec;
5. plans the generator-truth recovery on the hidden state and keeps the item
   only if that recovery scores >= 0.99 and passes strict verification.

About half of the items get tight recovery limits (tips and time just above
the oracle's) so redoing everything cannot fit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .. import physchem
from ..labware import get_labware, list_wells, liquid_height_mm, parse_well_ref
from ..skill1_protocol.generator import SPLIT_BASE, effective_seed, latent_tuple, make_rng, sample_intent, scenario_signature
from ..skill1_protocol.oracle import buffer_composition, compile_intent, curve_layout
from ..skill1_protocol.verifier import evaluate_well
from .faults import (
    ALARM_FAULTS,
    FAULT_TYPES,
    HELD_OUT_PAIRS,
    compatible,
    contains_held_out_pair,
    fault_location,
    gold_where,
    run_protocol,
    severity_range,
)
from .planner import plan_recovery, stock_wells
from .telemetry import RED_HERRINGS, failure_step, observe, snapshot
from .verifier import classify_wells, verify_skill2

SKILL_TAG = 202
SETPOINTS_C = (20.0, 25.0, 30.0)
OOD_AXES = ("held_out_combo", "severity", "three_faults")
MAX_ATTEMPTS = 200


def _pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(len(seq)))]


# --------------------------------------------------------------------------- base protocol


def _well_targets(intent: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    vol = float(intent["final_vol_ul"])
    out: dict[str, dict[str, Any]] = {}
    if intent["family"] == "standard_curve":
        read = {"kind": "abs", "wavelength_nm": float(intent["wavelength_nm"])}
        for well, c in curve_layout(intent):
            out[well] = {"vol_ul": vol, "species": ({intent["species"]: c} if c > 0 else {}), "read": dict(read)}
    else:
        for well, ph in zip(intent["wells"], intent["ph_values"], strict=True):
            comp = buffer_composition(intent["system"], float(ph), float(intent["total_mM"]), float(intent["ionic_M"]))
            out[well] = {"vol_ul": vol, "species": {k: v for k, v in comp.items() if v > 1e-9}, "read": {"kind": "ph"}}
    return out


def _sample_base(rng: np.random.Generator) -> dict[str, Any]:
    family = "standard_curve" if rng.random() < 0.65 else "buffer"
    kwargs = {"force_plate96": True} if family == "buffer" else {}
    intent, deck, pipettes, tipracks = sample_intent(rng, family, None, **kwargs)
    plate_slot = parse_well_ref(intent["wells"][0])[0]
    setpoint = float(_pick(rng, SETPOINTS_C))
    deck = dict(deck)
    deck["temp_module"] = {"slot": plate_slot, "celsius": setpoint}
    racks: dict[str, list[Any]] = {}
    for mount, slots in tipracks.items():
        rack_wells = list_wells(get_labware("tiprack_300ul"))
        used = int(rng.integers(0, 64))
        racks[mount] = [{"slot": slots[0], "missing": rack_wells[:used]} if used else slots[0]]
    cfg = {"deck": deck, "pipettes": pipettes, "tipracks": racks}
    protocol = compile_intent(intent, {"deck": deck, "pipettes": pipettes})["actions"]
    if family == "buffer":
        protocol = protocol + [{"op": "read_ph", "well": w} for w in intent["wells"]]
    return {
        "family": family,
        "intent": intent,
        "cfg": cfg,
        "protocol": protocol,
        "setpoint": setpoint,
        "plate_slot": plate_slot,
        "well_targets": _well_targets(intent),
    }


# --------------------------------------------------------------------------- fault sets


def _plan_fault_count(rng: np.random.Generator, split: str) -> tuple[int, str | None]:
    """Fix the number of faults and the OOD axis once per item so rejections do not skew the mix."""
    if split == "test_ood":
        axis = _pick(rng, OOD_AXES)
        if axis == "held_out_combo":
            return 2, axis
        if axis == "three_faults":
            return 3, axis
        return (1 if rng.random() < 0.5 else 2), axis
    u = rng.random()
    return (1 if u < 0.45 else (2 if u < 0.90 else 3)), None


def _choose_types(rng: np.random.Generator, family: str, n: int, axis: str | None) -> list[str] | None:
    """Sample ``n`` compatible fault types for ``family`` under the OOD ``axis`` rules."""
    for _ in range(200):
        if axis == "held_out_combo":
            pair = sorted(_pick(rng, HELD_OUT_PAIRS))
            if compatible(pair, family):
                return pair
            continue
        types = sorted(str(t) for t in rng.choice(FAULT_TYPES, size=n, replace=False))
        if not compatible(types, family):
            continue
        if axis != "three_faults" and contains_held_out_pair(types):
            continue
        return types
    return None


def _usage_by_source(trace: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in trace:
        if r.get("op") == "aspirate" and r.get("tip_present", True):
            out[r["src"]] = out.get(r["src"], 0.0) + float(r["vol_actual"])
    return out


def _sev(rng: np.random.Generator, kind: str, shifted: bool) -> float:
    lo, hi = severity_range(kind, shifted)
    return float(rng.uniform(lo, hi))


def _instantiate(
    rng: np.random.Generator, kind: str, base: Mapping[str, Any], ref_run, shifted: bool, used_wells: set[str]
) -> dict[str, Any] | None:
    cfg = base["cfg"]
    trace = ref_run.state.trace
    calls = ref_run.calls
    deck = cfg["deck"]
    usage = _usage_by_source(trace)
    stocks = {ref for ref in usage if ref not in base["well_targets"]}
    if kind == "partial_clog":
        segments: list[tuple[str, list[int]]] = []
        current: dict[str, list[int]] = {}
        for c in calls:
            m = c.get("pipette")
            if c["op"] == "pick_up_tip":
                current[m] = []
            elif c["op"] == "aspirate" and m in current:
                current[m].append(c["step"])
            elif c["op"] == "drop_tip" and m in current:
                segments.append((m, current.pop(m)))
        segments = [(m, s) for m, s in segments if len(s) >= 3]
        if not segments:
            return None
        mount, steps = segments[int(rng.integers(len(segments)))]
        onset = steps[int(rng.integers(0, len(steps) - 2))]
        return {"fault": kind, "pipette": mount, "clog_factor": 1.0 - _sev(rng, kind, shifted), "onset_step": onset}
    if kind == "pipette_cal_offset":
        mounts = sorted({r["pipette"] for r in trace if r.get("op") == "dispense"})
        if not mounts:
            return None
        return {"fault": kind, "pipette": _pick(rng, mounts), "factor": 1.0 - _sev(rng, kind, shifted)}
    if kind in ("underfilled_source", "air_aspiration"):
        cands = sorted(s for s in stocks if s not in used_wells)
        if not cands:
            return None
        ref = _pick(rng, cands)
        slot, name = parse_well_ref(ref)
        spec = get_labware(deck["slots"][slot]["labware"])
        v0 = ref_run_initial_volume(deck, ref)
        u = usage[ref]
        sev = _sev(rng, kind, shifted)
        used_wells.add(ref)
        if kind == "underfilled_source":
            vol = spec.dead_vol_ul + u * (1.0 - sev)
            if vol >= v0:
                return None
            return {"fault": kind, "well": ref, "vol_ul": round(vol, 3)}
        q = float(rng.uniform(0.3, 0.7))
        z = liquid_height_mm(spec, v0 - q * u)
        return {"fault": kind, "well": ref, "z_mm": round(z, 4), "liquid_frac": 1.0 - sev}
    if kind == "temp_drift":
        reads = [c["step"] for c in calls if c["op"] in ("read_abs", "read_ph")]
        if not reads or reads[0] < 4:
            return None
        onset = int(rng.integers(max(1, int(0.3 * reads[0])), reads[0]))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return {"fault": kind, "offset_c": round(sign * _sev(rng, kind, shifted), 3), "onset_step": onset}
    if kind == "reader_saturation":
        reads = [v for r in trace if r.get("op") == "read_abs" for v in r["abs_reads"].values()]
        if not reads or max(reads) < 0.5:
            return None
        return {"fault": kind, "a_max": round(max(reads) * (1.0 - _sev(rng, kind, shifted)), 4)}
    if kind == "tiprack_misreg":
        lo, hi = severity_range(kind, shifted)
        options = []
        for r in trace:
            if r.get("op") == "pick_up_tip" and r.get("position"):
                slot, pos = parse_well_ref(r["position"])
                row, col = ord(pos[0]) - 65, int(pos[1:])
                n_bad = 8 - row
                if lo <= n_bad <= hi + 0.5:
                    options.append((slot, row, col))
        if not options:
            return None
        slot, row, col = options[int(rng.integers(len(options)))]
        positions = [f"{slot}:{chr(65 + rr)}{col}" for rr in range(row, 8)]
        return {"fault": kind, "rack": slot, "positions": positions}
    if kind == "mislabeled_stock":
        cands = sorted(
            s for s in stocks if s not in used_wells and _label(deck, s) and set(_label(deck, s)) != {"NaCl"}
        )
        if not cands:
            return None
        ref = _pick(rng, cands)
        used_wells.add(ref)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return {"fault": kind, "well": ref, "true_factor": round(math.exp(sign * _sev(rng, kind, shifted)), 5)}
    if kind == "edge_evaporation":
        spec = get_labware(deck["slots"][base["plate_slot"]]["labware"])
        edge = []
        for ref in base["well_targets"]:
            _, name = parse_well_ref(ref)
            row, col = ord(name[0]) - 65, int(name[1:])
            if row in (0, spec.rows - 1) or col in (1, spec.cols):
                edge.append(ref)
        if not edge:
            return None
        first_fill: dict[str, float] = {}
        for r in trace:
            if r.get("op") == "dispense" and r["dst"] in edge:
                first_fill.setdefault(r["dst"], r["clock_s"])
        if not first_fill:
            return None
        exposure = ref_run.state.clock_s - min(first_fill.values())
        if exposure <= 1.0:
            return None
        loss_unit = physchem.antoine_evaporation_ul(spec.well_area_mm2, base["setpoint"], exposure, 1.0, 1.0)
        vol = float(next(iter(base["well_targets"].values()))["vol_ul"])
        k = _sev(rng, kind, shifted) * vol / loss_unit
        return {"fault": kind, "plate": base["plate_slot"], "wells": sorted(edge), "k_evap": round(k, 4)}
    raise ValueError(kind)


def _label(deck: Mapping[str, Any], ref: str) -> dict[str, float]:
    slot, name = parse_well_ref(ref)
    for w, cfg in deck["slots"][slot].get("contents", {}).items():
        if parse_well_ref(f"{slot}:{w}")[1] == name:
            return physchem.composition_to_mM(dict(cfg.get("species", {})), cfg.get("unit", "mM"))
    return {}


def ref_run_initial_volume(deck: Mapping[str, Any], ref: str) -> float:
    slot, name = parse_well_ref(ref)
    for w, cfg in deck["slots"][slot].get("contents", {}).items():
        if parse_well_ref(f"{slot}:{w}")[1] == name:
            return float(cfg["vol_ul"])
    return 0.0


# --------------------------------------------------------------------------- identifiability


def _evidence(fault: Mapping[str, Any], true_trace, ref_trace, true_state, ref_state, base) -> list[int]:
    """Steps where ``fault`` left an observable signature before the failure point."""
    kind = fault["fault"]
    ref_by_step = {r["step"]: r for r in ref_trace}
    out: list[int] = []
    for r in true_trace:
        rr = ref_by_step.get(r["step"], {})
        op = r.get("op")
        if kind == "partial_clog" and op == "aspirate" and r.get("pipette") == fault["pipette"] and r.get("tip_present"):
            if r["pressure_peak_kPa"] > 1.05 * rr.get("pressure_peak_kPa", math.inf):
                out.append(r["step"])
        elif kind == "pipette_cal_offset" and op == "dispense" and r.get("pipette") == fault["pipette"]:
            if parse_well_ref(r["dst"])[0] == base["plate_slot"] and r.get("tip_present", True):
                out.append(r["step"])
        elif kind == "underfilled_source" and op == "aspirate" and r.get("src") == fault["well"]:
            out.append(r["step"])
        elif kind == "air_aspiration" and op == "aspirate" and r.get("src") == fault["well"] and r.get("tip_present"):
            if r["vol_actual"] < 0.95 * rr.get("vol_actual", 0.0):
                out.append(r["step"])
        elif kind == "temp_drift" and r["step"] >= fault["onset_step"]:
            out.append(r["step"])
        elif kind == "reader_saturation" and op == "read_abs":
            if any(v >= fault["a_max"] - 1e-9 for v in r["abs_reads"].values()):
                out.append(r["step"])
        elif kind == "tiprack_misreg" and op == "pick_up_tip" and r.get("tip_present") is False:
            out.append(r["step"])
        elif kind == "mislabeled_stock" and op in ("read_abs", "read_ph"):
            well = r.get("well")
            slot, name = parse_well_ref(well)
            w = true_state.slots[slot].wells.get(name)
            if w is not None and f"init:{fault['well']}" in w.provenance:
                out.append(r["step"])
    if kind == "edge_evaporation":
        for ref in fault["wells"]:
            slot, name = parse_well_ref(ref)
            tw = true_state.slots[slot].wells.get(name)
            rw = ref_state.slots[slot].wells.get(name)
            if tw is not None and rw is not None and rw.vol_ul > 0 and (rw.vol_ul - tw.vol_ul) / rw.vol_ul >= 0.015:
                out.append(true_state.step_index)
                break
    need = {"partial_clog": 2, "pipette_cal_offset": 2, "temp_drift": 2, "mislabeled_stock": 2}.get(kind, 1)
    return out if len(out) >= need else []


def _diagnosis(faults: Sequence[Mapping[str, Any]], evidence: Mapping[int, list[int]]) -> list[dict[str, Any]]:
    out = []
    for f in sorted(faults, key=lambda f: FAULT_TYPES.index(f["fault"])):
        out.append({"fault": f["fault"], "where": gold_where(f), "evidence_steps": evidence[id(f)][:4]})
    return out


def _operator_note(rng: np.random.Generator, alarm: Mapping[str, Any] | None, f_step: int) -> str:
    if alarm is not None:
        note = f"The run stopped at step {f_step} after an instrument alarm ({alarm['kind'].replace('_', ' ')})."
    else:
        note = "The run finished, but QC flagged the plate; please review the trace before anything is reused."
    extras = (
        "The lab felt warm this morning.",
        "A new box of tips was opened yesterday.",
        "Someone bumped the deck door during the run.",
        "The reader was serviced last month.",
        "",
    )
    extra = _pick(rng, extras)
    return f"{note} {extra}".strip()


# --------------------------------------------------------------------------- item


def generate_skill2_item(seed: int, split: str) -> dict[str, Any]:
    """Generate one deterministic Skill 2 item whose oracle recovery is verified."""
    eff = effective_seed(seed, split)
    rng = make_rng(SKILL_TAG, eff)
    n_faults, axis = _plan_fault_count(rng, split)
    shifted = axis == "severity"
    for _attempt in range(MAX_ATTEMPTS):
        base = _sample_base(rng)
        cfg = base["cfg"]
        try:
            ref_full = run_protocol(cfg, base["protocol"], ())
        except ValueError:
            continue
        if ref_full.state.hard_violations:
            continue
        types = _choose_types(rng, base["family"], n_faults, axis)
        if types is None:
            continue
        used: set[str] = set()
        faults = [_instantiate(rng, t, base, ref_full, shifted, used) for t in types]
        if any(f is None for f in faults):
            continue
        faults = [f for f in faults if f is not None]
        full = run_protocol(cfg, base["protocol"], faults)
        f_step = failure_step(full)
        true_sim = snapshot(cfg, base["protocol"], faults, f_step)
        ref_sim = snapshot(cfg, base["protocol"], (), f_step)
        evidence = {
            id(f): _evidence(f, true_sim.state.trace, ref_sim.state.trace, true_sim.state, ref_sim.state, base)
            for f in faults
        }
        if any(not ev for ev in evidence.values()):
            continue
        targets = base["well_targets"]
        setpoint = base["setpoint"]
        out_of_spec = [r for r, t in targets.items() if not evaluate_well(true_sim.state, r, t, setpoint)[1]]
        if not out_of_spec:
            continue
        evap = [w for f in faults if f["fault"] == "edge_evaporation" for w in f["wells"]]
        classes = classify_wells(true_sim.state, ref_sim.state, targets, setpoint, evap)
        if not classes["recovery"]:
            continue
        red = _pick(rng, RED_HERRINGS)
        obs_rng = make_rng(SKILL_TAG + 1, eff * 7 + _attempt)
        trace = observe(true_sim.state, ref_sim.state, targets, obs_rng, red)
        alarm = full.alarms[0] if full.alarms else None
        inp = {
            "protocol": {"actions": base["protocol"]},
            "deck_initial": {"deck": cfg["deck"], "pipettes": cfg["pipettes"], "tipracks": cfg["tipracks"]},
            "well_targets": targets,
            "temp_setpoint_c": setpoint,
            "operator_note": _operator_note(rng, alarm, f_step),
            "trace": trace,
            "failure_step": f_step,
            "recovery_limits": {"max_tips": 1000, "time_s": 1e6},
        }
        gold = {"diagnosis": _diagnosis(faults, evidence), "affected_wells": sorted(classes["affected"])}
        item: dict[str, Any] = {
            "id": f"s2-{split}-{eff}",
            "skill": "recovery",
            "split": split,
            "seed": eff,
            "task_family": base["family"],
            "fault_set": sorted(f["fault"] for f in faults),
            "ood_axis": axis,
            "red_herring": red,
            "input": inp,
            "hidden": {"faults": faults},
            "gold": gold,
            "targets": {
                "recovery_wells": classes["recovery"],
                "previously_good": classes["previously_good"],
                "oracle_cost": {"tips": 1, "time_s": 1.0, "reagent_ul": 0.0},
            },
        }
        recovery = plan_recovery(true_sim.state, inp)
        oracle = {"diagnosis": gold["diagnosis"], "affected_wells": gold["affected_wells"], "recovery": recovery}
        check = verify_skill2(item, oracle)
        if not check["strict_pass"]:
            continue
        used_cost = check["used"]
        item["targets"]["oracle_cost"] = {k: round(float(v), 4) for k, v in used_cost.items()}
        tight = bool(rng.random() < 0.5)
        if tight:
            limits = {
                "max_tips": int(used_cost["tips"] + rng.integers(0, 3)),
                "time_s": float(math.ceil(used_cost["time_s"] * 1.25 + 30.0)),
            }
        else:
            limits = {
                "max_tips": int(used_cost["tips"] + rng.integers(15, 31)),
                "time_s": float(math.ceil(used_cost["time_s"] * 3.0 + 300.0)),
            }
        inp["recovery_limits"] = limits
        item["tight_limits"] = tight
        check = verify_skill2(item, oracle)
        if not (check["strict_pass"] and check["total"] >= 0.99):
            continue
        latent = latent_tuple(base["intent"], cfg["deck"]) + [
            [f["fault"], fault_location(f), *[round(float(v), 3) for k, v in sorted(f.items()) if isinstance(v, (int, float))]]
            for f in faults
        ]
        item["latent_tuple"] = latent
        item["scenario_signature"] = scenario_signature("recovery", latent, list(targets))
        item["oracle_output"] = oracle
        return item
    raise RuntimeError(f"could not generate a verified Skill 2 item for seed {seed} ({split})")


__all__ = ["ALARM_FAULTS", "SPLIT_BASE", "generate_skill2_item"]
