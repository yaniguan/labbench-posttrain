"""Run a Skill-1 protocol with latent faults, find the failure point, and capture telemetry.

The run halts at the first instrument alarm (a missing tip or an aspiration
that drew too little liquid), right after the dispense that completes the
alarmed stroke, so the tip is empty. Silent faults let the protocol finish;
the failure point is then the end of the run, when QC reviews the readouts.

The observable trace has one record per executed primitive:
``{step, op, pipette, src|dst|well, vol_requested, pressure_peak_kPa,
pressure_plateau_kPa, lld_height_mm, lld_expected_mm, tip_present, position,
temp_c[], abs_reads{}, ph_reads{}, grav_mg?}`` with benign sensor noise and one
red-herring transient, plus a final liquid-level ``survey`` of the target
wells. Hidden quantities (true delivered volumes, latent parameters) are
never exposed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..labware import liquid_height_mm, parse_well_ref
from ..liquid_sim import DeckState
from .faults import GRAV_DENSITY_MG_PER_UL, FaultySimulator, run_protocol

PRESSURE_REL_SD = 0.015
LLD_SD_MM = 0.05
GRAV_SD_MG = 0.08
ABS_SD = (0.002, 0.005)
PH_SD = 0.005
TEMP_SD_C = 0.05
SURVEY_SD_MM = 0.03
RED_HERRINGS = ("pressure_spike", "temp_blip", "grav_outlier")

_PUBLIC_FIELDS = (
    "step",
    "op",
    "pipette",
    "src",
    "dst",
    "well",
    "vol_requested",
    "reps",
    "position",
    "tip_present",
    "pressure_peak_kPa",
    "pressure_plateau_kPa",
    "lld_height_mm",
    "lld_expected_mm",
    "wavelength_nm",
    "dilution_factor",
    "abs_reads",
    "ph_reads",
    "celsius",
    "seconds",
    "temp_c",
    "clock_s",
)


def failure_step(full_run: FaultySimulator) -> int:
    """Primitive count at the failure point of a completed faulted run."""
    if not full_run.alarms:
        return full_run.state.step_index
    alarm_step = full_run.alarms[0]["step"]
    for call in full_run.calls:
        if call["step"] > alarm_step and call["op"] == "dispense":
            return call["step"] + 1
    return alarm_step + 1


def snapshot(cfg: Mapping[str, Any], protocol: Sequence[Any], faults: Sequence[Mapping[str, Any]], n_steps: int) -> FaultySimulator:
    """Run the first ``n_steps`` primitives; the returned state keeps every latent fault active."""
    return run_protocol(cfg, protocol, faults, max_primitives=n_steps)


def plate_slot_of(well_targets: Mapping[str, Any]) -> str:
    return parse_well_ref(next(iter(well_targets)))[0]


def survey(state: DeckState, reference: DeckState, well_targets: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Noise-free liquid heights of the target wells and their fault-free expectation."""
    heights: dict[str, float] = {}
    expected: dict[str, float] = {}
    for ref in well_targets:
        slot, name = parse_well_ref(ref)
        lw = state.slots[slot]
        w = lw.wells.get(name)
        rw = reference.slots[slot].wells.get(name)
        heights[ref] = liquid_height_mm(lw.spec, w.vol_ul if w is not None else 0.0)
        expected[ref] = liquid_height_mm(lw.spec, rw.vol_ul if rw is not None else 0.0)
    return {"lld_heights_mm": heights, "lld_expected_mm": expected}


def clean_trace(state: DeckState, plate_slot: str) -> list[dict[str, Any]]:
    """Noise-free public trace; plate dispenses carry a gravimetric reading."""
    out = []
    for rec in state.trace:
        pub = {k: rec[k] for k in _PUBLIC_FIELDS if k in rec}
        for key in ("abs_reads", "ph_reads"):
            if key in pub:
                pub[key] = dict(pub[key])
        if "temp_c" in pub:
            pub["temp_c"] = list(pub["temp_c"])
        if rec.get("op") == "dispense" and "vol_actual" in rec and parse_well_ref(rec["dst"])[0] == plate_slot:
            pub["grav_mg"] = rec["vol_actual"] * GRAV_DENSITY_MG_PER_UL
        out.append(pub)
    return out


def add_noise(
    trace: list[dict[str, Any]], rng: np.random.Generator, a_max: float, red_herring: str | None
) -> list[dict[str, Any]]:
    """Apply benign Gaussian sensor noise and at most one red-herring transient."""
    out = []
    for rec in trace:
        r = dict(rec)
        if "pressure_peak_kPa" in r:
            f = 1.0 + PRESSURE_REL_SD * rng.standard_normal()
            r["pressure_peak_kPa"] *= f
            r["pressure_plateau_kPa"] *= f * (1.0 + 0.5 * PRESSURE_REL_SD * rng.standard_normal())
        if "lld_height_mm" in r:
            r["lld_height_mm"] += LLD_SD_MM * rng.standard_normal()
        if "grav_mg" in r:
            r["grav_mg"] += GRAV_SD_MG * rng.standard_normal()
        if "abs_reads" in r:
            r["abs_reads"] = {
                k: (v if v >= a_max - 1e-9 else v + (ABS_SD[0] + ABS_SD[1] * v) * rng.standard_normal())
                for k, v in r["abs_reads"].items()
            }
        if "ph_reads" in r:
            r["ph_reads"] = {k: v + PH_SD * rng.standard_normal() for k, v in r["ph_reads"].items()}
        if "temp_c" in r:
            r["temp_c"] = [t + TEMP_SD_C * rng.standard_normal() for t in r["temp_c"]]
        out.append(r)
    if red_herring is not None:
        key = {"pressure_spike": "pressure_peak_kPa", "temp_blip": "temp_c", "grav_outlier": "grav_mg"}[red_herring]
        idx = [i for i, r in enumerate(out) if key in r]
        if idx:
            i = idx[int(rng.integers(len(idx)))]
            if red_herring == "pressure_spike":
                out[i]["pressure_peak_kPa"] *= float(rng.uniform(1.3, 1.5))
            elif red_herring == "temp_blip":
                out[i]["temp_c"] = [t + float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 4.0)) for t in out[i]["temp_c"]]
            else:
                out[i]["grav_mg"] *= float(rng.uniform(0.85, 0.92))
    for r in out:
        for k, v in list(r.items()):
            if isinstance(v, float):
                r[k] = round(v, 5)
            elif isinstance(v, dict):
                r[k] = {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()}
            elif isinstance(v, list):
                r[k] = [round(x, 5) if isinstance(x, float) else x for x in v]
    return out


def observe(
    state: DeckState,
    reference: DeckState,
    well_targets: Mapping[str, Any],
    rng: np.random.Generator | None,
    red_herring: str | None = None,
) -> list[dict[str, Any]]:
    """Observable trace at the failure point (noise-free when ``rng`` is ``None``)."""
    plate = plate_slot_of(well_targets)
    trace = clean_trace(state, plate)
    sv = survey(state, reference, well_targets)
    a_max = state.latent_faults.get("reader_saturation", {}).get("a_max", float("inf"))
    if rng is not None:
        trace = add_noise(trace, rng, a_max, red_herring)
        sv["lld_heights_mm"] = {k: round(v + SURVEY_SD_MM * rng.standard_normal(), 5) for k, v in sv["lld_heights_mm"].items()}
    sv["lld_expected_mm"] = {k: round(v, 5) for k, v in sv["lld_expected_mm"].items()}
    trace.append({"step": state.step_index, "op": "survey", **sv})
    return trace


def item_cfg(item: Mapping[str, Any]) -> dict[str, Any]:
    d = item["input"]["deck_initial"]
    return {"deck": d["deck"], "pipettes": d["pipettes"], "tipracks": d["tipracks"]}


def replay_to_failure(item: Mapping[str, Any]) -> DeckState:
    """Restore the hidden true deck state at the failure point, latent faults still active."""
    inp = item["input"]
    sim = snapshot(item_cfg(item), inp["protocol"]["actions"], item["hidden"]["faults"], int(inp["failure_step"]))
    return sim.state


def reference_at_failure(item: Mapping[str, Any]) -> DeckState:
    """Fault-free state after the same protocol prefix (computable from public inputs)."""
    inp = item["input"]
    return snapshot(item_cfg(item), inp["protocol"]["actions"], (), int(inp["failure_step"])).state


def remaining_protocol(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Primitives of the protocol that had not run at the failure point, as action dicts."""
    inp = item["input"]
    full = run_protocol(item_cfg(item), inp["protocol"]["actions"], ())
    f_step = int(inp["failure_step"])
    out = []
    for call in full.calls:
        if call["step"] >= f_step:
            out.append({k: v for k, v in call.items() if k != "step"})
    return out
