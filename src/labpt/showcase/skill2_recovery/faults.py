"""Physical fault models for Skill 2 (run diagnosis and recovery).

Every fault is a physical perturbation of the simulated run, never a label:

=====================  ================================================  ===========================
fault                  physics in ``liquid_sim``                         canonical location
=====================  ================================================  ===========================
partial_clog           tip orifice shrinks: delivered volume x f and     pipette mount
                       Hagen-Poiseuille peak pressure x 1/f
air_aspiration         below an immersion height the tip draws air for   reservoir well
                       part of each stroke (pressure collapses)
underfilled_source     stock holds less than its label; LLD mismatch,    reservoir well
                       runs dry
temp_drift             temperature module drifts after an onset step     temperature module
reader_saturation      reader clips absorbance at a lowered A_max        plate reader
tiprack_misreg         positions from one tip down its rack column       tiprack slot
                       cannot be picked (tip_present = false)
mislabeled_stock       true stock concentration = label x factor         stock well
edge_evaporation       Antoine evaporation from edge wells               plate slot
pipette_cal_offset     delivered volume x factor for every stroke        pipette mount
=====================  ================================================  ===========================

Faults persist in the :class:`DeckState`, so a snapshot at the failure point
keeps them active: a clogged tip stays clogged until it is dropped, a
calibration offset persists until ``recalibrate``, drift persists until
``set_temp``, a low reservoir keeps drawing air until it is refilled.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ..labware import delivered_volume_ul, liquid_height_mm, normalize_slot, parse_well_ref
from ..liquid_sim import DeckState, Simulator, build_deck_state

FAULT_TYPES: tuple[str, ...] = (
    "partial_clog",
    "air_aspiration",
    "underfilled_source",
    "temp_drift",
    "reader_saturation",
    "tiprack_misreg",
    "mislabeled_stock",
    "edge_evaporation",
    "pipette_cal_offset",
)
ALARM_FAULTS = frozenset({"air_aspiration", "underfilled_source", "tiprack_misreg"})
READ_DEPENDENT_FAULTS = frozenset({"reader_saturation", "mislabeled_stock"})
SINGLETON_LOCATION_FAULTS = frozenset({"temp_drift", "reader_saturation", "edge_evaporation"})
LOCATION_KEY: Mapping[str, str] = {
    "partial_clog": "pipette",
    "pipette_cal_offset": "pipette",
    "air_aspiration": "reservoir",
    "underfilled_source": "reservoir",
    "mislabeled_stock": "well",
    "tiprack_misreg": "tiprack",
    "temp_drift": "module",
    "reader_saturation": "reader",
    "edge_evaporation": "plate",
}

# In-distribution severity ranges. OOD "severity" items draw from [hi, 1.5 * hi].
# Units: clog and calibration are fractional volume loss; underfilled is the
# missing fraction of the protocol's draw; air is the air fraction of a stroke;
# drift is |offset| in C; saturation is 1 - A_max / A_top; misregistration is the
# number of bad tip positions; mislabeling is |ln(true/label)|; evaporation is
# the fractional loss of the longest-exposed edge well over the protocol.
SEVERITY_ID: Mapping[str, tuple[float, float]] = {
    "partial_clog": (0.10, 0.25),
    "pipette_cal_offset": (0.03, 0.07),
    "underfilled_source": (0.20, 0.50),
    "air_aspiration": (0.30, 0.50),
    "temp_drift": (2.0, 5.0),
    "reader_saturation": (0.10, 0.35),
    "tiprack_misreg": (1.0, 4.0),
    "mislabeled_stock": (0.10, 0.25),
    "edge_evaporation": (0.03, 0.07),
}

# Fault pairs that never co-occur outside the OOD split.
HELD_OUT_PAIRS: tuple[frozenset[str], ...] = (
    frozenset({"partial_clog", "mislabeled_stock"}),
    frozenset({"temp_drift", "edge_evaporation"}),
    frozenset({"air_aspiration", "pipette_cal_offset"}),
    frozenset({"reader_saturation", "pipette_cal_offset"}),
    frozenset({"tiprack_misreg", "edge_evaporation"}),
)

ALARM_LIQUID_FRAC = 0.8
GRAV_DENSITY_MG_PER_UL = 0.997


def severity_range(fault: str, shifted: bool) -> tuple[float, float]:
    lo, hi = SEVERITY_ID[fault]
    return (hi, 1.5 * hi) if shifted else (lo, hi)


def contains_held_out_pair(types: Iterable[str]) -> bool:
    s = set(types)
    return any(pair <= s for pair in HELD_OUT_PAIRS)


def compatible(types: Sequence[str], family: str) -> bool:
    """Fault sets must be identifiable before the failure point."""
    s = set(types)
    if len(s) != len(types):
        return False
    if len(s & ALARM_FAULTS) > 1:
        return False
    if s & ALARM_FAULTS and s & READ_DEPENDENT_FAULTS:
        return False
    if "reader_saturation" in s and family != "standard_curve":
        return False
    return True


# --------------------------------------------------------------------------- locations


def fault_location(fault: Mapping[str, Any]) -> str:
    """Canonical location string used for (fault, location) scoring."""
    kind = fault["fault"]
    if kind in SINGLETON_LOCATION_FAULTS:
        return "*"
    if kind in ("partial_clog", "pipette_cal_offset"):
        return str(fault["pipette"])
    if kind == "tiprack_misreg":
        return normalize_slot(fault["rack"])
    slot, well = parse_well_ref(fault["well"])
    return f"{slot}:{well}"


def normalize_location(kind: str, where: Any) -> str | None:
    """Normalize a predicted ``where`` (dict or string) for fault ``kind``; ``None`` if unusable."""
    if kind in SINGLETON_LOCATION_FAULTS:
        return "*"
    values: list[Any]
    if isinstance(where, Mapping):
        values = list(where.values())
    else:
        values = [where]
    for v in values:
        if not isinstance(v, (str, int)) or isinstance(v, bool):
            continue
        text = str(v).strip()
        if kind in ("partial_clog", "pipette_cal_offset"):
            if text.lower() in ("left", "right"):
                return text.lower()
            continue
        if kind == "tiprack_misreg":
            try:
                return normalize_slot(text.split(":")[0])
            except ValueError:
                continue
        try:
            slot, well = parse_well_ref(text)
            return f"{slot}:{well}"
        except ValueError:
            continue
    return None


def gold_where(fault: Mapping[str, Any]) -> dict[str, str]:
    kind = fault["fault"]
    if kind == "temp_drift":
        return {"module": "temperature_module"}
    if kind == "reader_saturation":
        return {"reader": "plate_reader"}
    if kind == "edge_evaporation":
        return {"plate": str(fault["plate"])}
    return {LOCATION_KEY[kind]: fault_location(fault)}


# --------------------------------------------------------------------------- latent config


def _ref(ref: str) -> str:
    slot, well = parse_well_ref(ref)
    return f"{slot}:{well}"


def to_latent(faults: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Split fault specs into ``liquid_sim`` latent faults and the air-aspiration extension."""
    native: dict[str, Any] = {}
    air: list[dict[str, Any]] = []
    for f in faults:
        kind = f["fault"]
        if kind == "partial_clog":
            native.setdefault("clog", []).append(
                {"pipette": f["pipette"], "clog_factor": f["clog_factor"], "onset_step": f["onset_step"]}
            )
        elif kind == "pipette_cal_offset":
            native.setdefault("cal_offset", []).append({"pipette": f["pipette"], "factor": f["factor"]})
        elif kind == "underfilled_source":
            native.setdefault("underfilled", []).append({"well": f["well"], "vol_ul": f["vol_ul"]})
        elif kind == "mislabeled_stock":
            native.setdefault("mislabeled", []).append({"well": f["well"], "true_factor": f["true_factor"]})
        elif kind == "edge_evaporation":
            native.setdefault("evaporation", []).append({"wells": list(f["wells"]), "edge_factor": 1.0, "k_evap": f["k_evap"]})
        elif kind == "temp_drift":
            native.setdefault("temp_drift", []).append({"offset_c": f["offset_c"], "onset_step": f["onset_step"]})
        elif kind == "reader_saturation":
            native["reader_saturation"] = {"a_max": f["a_max"]}
        elif kind == "tiprack_misreg":
            native.setdefault("tip_misregistered", []).extend(f["positions"])
        elif kind == "air_aspiration":
            air.append({"well": _ref(f["well"]), "z_mm": float(f["z_mm"]), "liquid_frac": float(f["liquid_frac"])})
        else:
            raise ValueError(f"unknown fault {kind!r}")
    return native, air


def build_state(cfg: Mapping[str, Any], faults: Sequence[Mapping[str, Any]] = ()) -> DeckState:
    """True initial deck state with ``faults`` applied (``cfg`` has deck, pipettes, tipracks)."""
    native, air = to_latent(faults)
    state = build_deck_state(cfg["deck"], cfg["pipettes"], cfg["tipracks"], None, native)
    if air:
        state.latent_faults["air_aspiration"] = air
    return state


# --------------------------------------------------------------------------- simulator


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


class FaultySimulator(Simulator):
    """``liquid_sim`` simulator with air aspiration, call logging, and plate temperature on every record.

    ``calls`` lists every executed primitive with its step and arguments, so
    the unexecuted remainder of a protocol can be reconstructed. ``alarms``
    lists steps where the instrument would halt: an aspiration without a tip
    or one that drew less than ``ALARM_LIQUID_FRAC`` of the expected liquid.
    """

    def __init__(self, state: DeckState, max_primitives: int | None = None) -> None:
        super().__init__(state, max_primitives=max_primitives)
        self.calls: list[dict[str, Any]] = []
        self.alarms: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- logging
    def _log(self, op: str, step: int, **kwargs: Any) -> None:
        if self.max_primitives is not None and step >= self.max_primitives:
            return
        self.calls.append({"step": step, "op": op, **kwargs})

    def _plate_temp(self) -> float:
        st = self.state
        if st.temp_module_slot is not None:
            return st.slots[st.temp_module_slot].temp_c
        return 25.0

    def _record(self, step: int, op: str, **fields: Any) -> dict[str, Any]:
        rec = super()._record(step, op, **fields)
        rec.setdefault("temp_c", [self._plate_temp()])
        return rec

    def _pick(self, pip, step):  # type: ignore[override]
        self._log("pick_up_tip", step, pipette=pip.mount)
        return super()._pick(pip, step)

    def dispense(self, pipette: str, dst: str, vol: float | None = None) -> None:
        kw = {"pipette": pipette, "dst": dst} | ({} if vol is None else {"vol": vol})
        self._log("dispense", self.state.step_index, **kw)
        super().dispense(pipette, dst, vol)

    def mix(self, pipette: str, well: str, vol: float, reps: int) -> None:
        self._log("mix", self.state.step_index, pipette=pipette, well=well, vol=vol, reps=reps)
        super().mix(pipette, well, vol, reps)

    def drop_tip(self, pipette: str) -> None:
        self._log("drop_tip", self.state.step_index, pipette=pipette)
        super().drop_tip(pipette)

    def read_abs(self, well: str, wavelength_nm: float) -> None:
        self._log("read_abs", self.state.step_index, well=well, wavelength_nm=wavelength_nm)
        super().read_abs(well, wavelength_nm)

    def read_ph(self, well: str) -> None:
        self._log("read_ph", self.state.step_index, well=well)
        super().read_ph(well)

    def wait(self, seconds: float) -> None:
        self._log("wait", self.state.step_index, seconds=seconds)
        super().wait(seconds)

    def set_temp(self, celsius: float) -> None:
        self._log("set_temp", self.state.step_index, celsius=celsius)
        super().set_temp(celsius)

    # ---------------------------------------------------------------- air aspiration
    def _air_fault(self, src: Any) -> dict[str, Any] | None:
        faults = self.state.latent_faults.get("air_aspiration")
        if not faults or not isinstance(src, str):
            return None
        try:
            ref = _ref(src)
        except ValueError:
            return None
        return next((f for f in faults if f["well"] == ref), None)

    def aspirate(self, pipette: str, src: str, vol: float) -> None:
        st = self.state
        step = st.step_index
        self._log("aspirate", step, pipette=pipette, src=src, vol=vol)
        pip = st.pipettes.get(pipette) if isinstance(pipette, str) else None
        hidden = None
        fault = self._air_fault(src)
        v = _finite(vol)
        if fault is not None and pip is not None and pip.tip is not None and pip.tip.present and v and 0 < v <= pip.spec.max_ul:
            slot, name = parse_well_ref(src)
            lw = st.slots.get(slot)
            w = lw.wells.get(name) if lw is not None else None
            if w is not None and w.vol_ul > 0.0:
                height = liquid_height_mm(lw.spec, w.vol_ul)
                if height <= fault["z_mm"]:
                    actual = delivered_volume_ul(pip.spec, v, pip.cal_factor, pip.tip.clog_factor)
                    excess = w.vol_ul - lw.spec.dead_vol_ul - fault["liquid_frac"] * actual
                    if excess > 0.0:
                        frac = excess / w.vol_ul
                        moles = {s: m * frac for s, m in w.moles_umol.items()}
                        w.vol_ul -= excess
                        for s, m in moles.items():
                            w.moles_umol[s] -= m
                        hidden = (w, excess, moles, height, f"{slot}:{name}")
        n_viol = len(st.hard_violations)
        n_trace = len(st.trace)
        super().aspirate(pipette, src, vol)
        if hidden is not None:
            w, excess, moles, height, ref = hidden
            w.vol_ul += excess
            for s, m in moles.items():
                w.moles_umol[s] = w.moles_umol.get(s, 0.0) + m
            st.hard_violations[n_viol:] = [
                h for h in st.hard_violations[n_viol:] if not (h["kind"] == "dead_volume" and h.get("well") == ref)
            ]
            if len(st.trace) > n_trace and st.trace[-1]["op"] == "aspirate":
                st.trace[-1]["lld_height_mm"] = height
        self._check_alarm(step, n_trace)

    def _check_alarm(self, step: int, n_trace: int) -> None:
        st = self.state
        if len(st.trace) <= n_trace:
            return
        rec = st.trace[-1]
        if rec.get("op") != "aspirate" or rec.get("step") != step:
            return
        if not rec.get("tip_present", True):
            self.alarms.append({"step": step, "kind": "tip_missing", "pipette": rec.get("pipette")})
            return
        pip = st.pipettes[rec["pipette"]]
        if pip.tip is None:
            return
        expected = delivered_volume_ul(pip.spec, rec["vol_requested"], pip.cal_factor, pip.tip.clog_factor)
        if expected > 0.0 and rec["vol_actual"] / expected < ALARM_LIQUID_FRAC:
            self.alarms.append({"step": step, "kind": "low_aspiration", "pipette": rec.get("pipette"), "src": rec.get("src")})


def run_protocol(
    cfg: Mapping[str, Any],
    actions: Sequence[Any],
    faults: Sequence[Mapping[str, Any]] = (),
    max_primitives: int | None = None,
) -> FaultySimulator:
    """Build the faulted deck and run ``actions``; returns the simulator (state, calls, alarms)."""
    sim = FaultySimulator(build_state(cfg, faults), max_primitives=max_primitives)
    sim.run(actions)
    return sim


def continue_run(state: DeckState, actions: Sequence[Any], max_primitives: int | None = None) -> FaultySimulator:
    """Run ``actions`` on ``state`` in place with the fault-aware simulator."""
    sim = FaultySimulator(state, max_primitives=max_primitives)
    sim.run(actions)
    return sim
