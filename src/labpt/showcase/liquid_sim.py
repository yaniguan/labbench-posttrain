"""Deterministic stateful liquid-handling simulator shared by every showcase skill.

The simulator executes structured actions (primitives, macros, and recovery
primitives) against a :class:`DeckState` and records hard violations,
cross-contamination events, and a per-primitive trace. It is exact and
deterministic: the same configuration and actions always produce the same
state.

Physical model
--------------
- A well holds a true volume (uL), solute amounts (umol), provenance tags,
  and a temperature. Water is the solvent and is not tracked as a solute.
- Aspirating ``v`` draws ``v * (1 + eps(v)) * cal_factor * clog_factor`` uL
  (see :func:`labware.delivered_volume_ul`), limited by the source's dead
  volume. Dispensing a nominal volume moves the same fraction of the tip's
  true contents, so volume and solute amounts are conserved exactly.
- A tip "touches" every solute of each liquid it enters. Entering a stock
  well while carrying a solute the stock does not contain is a
  cross-contamination hard violation.
- Each primitive advances the clock by ``overhead + V / flow_rate``.

Latent faults (for run diagnosis and recovery) are part of the state, so a
snapshot taken mid-run keeps them active: a clogged tip stays clogged until
it is replaced and a calibration offset persists until ``recalibrate``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import physchem
from .labware import (
    LabwareSpec,
    PipetteSpec,
    delivered_volume_ul,
    get_labware,
    get_pipette,
    list_wells,
    liquid_height_mm,
    normalize_slot,
    parse_well_ref,
    split_volume,
    well_exists,
    well_path_length_cm,
)

VOL_TOL_UL = 1e-6
CONSERVATION_RTOL = 1e-9
DEFAULT_TEMP_C = 25.0
TIP_PICKUP_S = 4.0
TIP_DROP_S = 3.0
READ_ABS_S = 6.0
READ_PH_S = 10.0
DILUTE_REREAD_S = 30.0
TEMP_RAMP_C_PER_S = 0.5
REFILL_S = 60.0
TOPUP_S = 15.0
RECALIBRATE_S = 30.0
DISCARD_S = 1.0
READER_A_MAX = 3.0
AIR_PRESSURE_FRAC = 0.05
PLATEAU_FRAC = 0.8
MIN_WAVELENGTH_NM = 300.0
MAX_WAVELENGTH_NM = 1000.0
MAX_MIX_REPS = 50
RECALIBRATE_RANGE = (0.8, 1.25)
TEMP_MODULE_RANGE_C = (4.0, 95.0)
GATE_BASE = 0.3
MOUNTS = ("left", "right")


def hard_violation_gate(n_violations: int) -> float:
    """Multiplicative reward gate ``0.3 ** n_violations``."""
    if isinstance(n_violations, bool) or not isinstance(n_violations, int) or n_violations < 0:
        raise ValueError(f"n_violations must be a non-negative integer, got {n_violations!r}")
    return GATE_BASE**n_violations


# --------------------------------------------------------------------------- state


@dataclass
class WellState:
    vol_ul: float = 0.0
    moles_umol: dict[str, float] = field(default_factory=dict)
    provenance: set[str] = field(default_factory=set)
    temp_c: float = DEFAULT_TEMP_C
    discarded: bool = False
    is_stock: bool = False
    nominal_vol_ul: float = 0.0
    label_conc_mM: dict[str, float] = field(default_factory=dict)

    def solutes(self) -> set[str]:
        return {s for s, m in self.moles_umol.items() if m > 0.0}

    def conc_mM(self) -> dict[str, float]:
        if self.vol_ul <= VOL_TOL_UL:
            return {}
        return {s: m / self.vol_ul * 1e3 for s, m in self.moles_umol.items() if m > 0.0}


@dataclass
class LabwareState:
    slot: str
    labware: str
    temp_c: float = DEFAULT_TEMP_C
    wells: dict[str, WellState] = field(default_factory=dict)

    @property
    def spec(self) -> LabwareSpec:
        return get_labware(self.labware)

    def well(self, name: str) -> WellState:
        """Return the state of ``name`` (assumed valid), creating an empty well lazily."""
        w = self.wells.get(name)
        if w is None:
            w = WellState(temp_c=self.temp_c)
            self.wells[name] = w
        return w


@dataclass
class TipState:
    vol_ul: float = 0.0
    nominal_ul: float = 0.0
    moles_umol: dict[str, float] = field(default_factory=dict)
    touched_species: set[str] = field(default_factory=set)
    provenance: set[str] = field(default_factory=set)
    clog_factor: float = 1.0
    present: bool = True
    position: str = ""


@dataclass
class PipetteState:
    mount: str
    model: str
    cal_factor: float = 1.0
    tip: TipState | None = None
    tipracks: list[str] = field(default_factory=list)

    @property
    def spec(self) -> PipetteSpec:
        return get_pipette(self.model)


@dataclass
class TiprackState:
    slot: str
    labware: str
    used: set[str] = field(default_factory=set)
    missing: set[str] = field(default_factory=set)
    misregistered: set[str] = field(default_factory=set)

    @property
    def spec(self) -> LabwareSpec:
        return get_labware(self.labware)

    def available(self) -> list[str]:
        return [w for w in list_wells(self.spec) if w not in self.used and w not in self.missing]

    def next_position(self) -> str | None:
        avail = self.available()
        return avail[0] if avail else None


@dataclass
class DeckState:
    slots: dict[str, LabwareState] = field(default_factory=dict)
    pipettes: dict[str, PipetteState] = field(default_factory=dict)
    tipracks: dict[str, TiprackState] = field(default_factory=dict)
    clock_s: float = 0.0
    tips_used: int = 0
    reagent_used_ul: float = 0.0
    temp_module_c: float = DEFAULT_TEMP_C
    temp_module_slot: str | None = None
    abs_readings: dict[str, float] = field(default_factory=dict)
    abs_wavelengths: dict[str, float] = field(default_factory=dict)
    ph_readings: dict[str, float] = field(default_factory=dict)
    hard_violations: list[dict[str, Any]] = field(default_factory=list)
    contamination_events: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    limits: dict[str, float] = field(default_factory=dict)
    latent_faults: dict[str, Any] = field(default_factory=dict)
    step_index: int = 0
    action_index: int = -1
    initial_volume_ul: float = 0.0
    initial_moles_umol: dict[str, float] = field(default_factory=dict)
    external_added_ul: float = 0.0
    external_added_umol: dict[str, float] = field(default_factory=dict)
    evaporated_ul: float = 0.0
    waste_ul: float = 0.0
    waste_umol: dict[str, float] = field(default_factory=dict)
    budget_flags: set[str] = field(default_factory=set)

    def copy(self) -> DeckState:
        return copy.deepcopy(self)

    def well(self, ref: str) -> WellState:
        slot, name = parse_well_ref(ref)
        return self.slots[slot].well(name)

    def inventory_volume_ul(self) -> float:
        """True liquid volume on the deck, including liquid held in tips."""
        total = sum(w.vol_ul for lw in self.slots.values() for w in lw.wells.values())
        return total + sum(p.tip.vol_ul for p in self.pipettes.values() if p.tip is not None)

    def inventory_moles_umol(self) -> dict[str, float]:
        out: dict[str, float] = {}
        holders: list[dict[str, float]] = [w.moles_umol for lw in self.slots.values() for w in lw.wells.values()]
        holders += [p.tip.moles_umol for p in self.pipettes.values() if p.tip is not None]
        for moles in holders:
            for s, m in moles.items():
                out[s] = out.get(s, 0.0) + m
        return out

    def conservation_residuals(self) -> tuple[float, dict[str, float]]:
        """Residuals of ``inventory + evaporated + waste - (initial + external)`` for volume and moles."""
        vol_res = (
            self.inventory_volume_ul()
            + self.evaporated_ul
            + self.waste_ul
            - self.initial_volume_ul
            - self.external_added_ul
        )
        inv = self.inventory_moles_umol()
        species = set(inv) | set(self.waste_umol) | set(self.initial_moles_umol) | set(self.external_added_umol)
        mol_res = {
            s: inv.get(s, 0.0)
            + self.waste_umol.get(s, 0.0)
            - self.initial_moles_umol.get(s, 0.0)
            - self.external_added_umol.get(s, 0.0)
            for s in sorted(species)
        }
        return vol_res, mol_res


@dataclass
class SimResult:
    state: DeckState
    stopped_early: bool = False

    @property
    def hard_violations(self) -> list[dict[str, Any]]:
        return self.state.hard_violations

    @property
    def n_hard_violations(self) -> int:
        return len(self.state.hard_violations)

    @property
    def gate(self) -> float:
        return hard_violation_gate(self.n_hard_violations)

    @property
    def contamination_events(self) -> list[dict[str, Any]]:
        return self.state.contamination_events

    @property
    def trace(self) -> list[dict[str, Any]]:
        return self.state.trace

    @property
    def clock_s(self) -> float:
        return self.state.clock_s

    @property
    def tips_used(self) -> int:
        return self.state.tips_used

    @property
    def reagent_used_ul(self) -> float:
        return self.state.reagent_used_ul

    def violation_kinds(self) -> list[str]:
        return [v["kind"] for v in self.state.hard_violations]

    def well_volumes(self) -> dict[str, float]:
        return {f"{lw.slot}:{n}": w.vol_ul for lw in self.state.slots.values() for n, w in lw.wells.items()}

    def well_concs_mM(self) -> dict[str, dict[str, float]]:
        return {f"{lw.slot}:{n}": w.conc_mM() for lw in self.state.slots.values() for n, w in lw.wells.items()}


# --------------------------------------------------------------------------- config


def _add_moles(dst: dict[str, float], src: Mapping[str, float], scale: float = 1.0) -> None:
    for s, m in src.items():
        dst[s] = dst.get(s, 0.0) + m * scale


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return list(value)
    return [value]


def _check_keys(where: str, cfg: Mapping[str, Any], allowed: set[str]) -> None:
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(f"{where}: unknown keys {sorted(extra)}")


def _cfg_labware(name: Any) -> LabwareSpec:
    try:
        return get_labware(name)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown labware {name!r}") from exc


def _cfg_pipette(name: Any) -> PipetteSpec:
    try:
        return get_pipette(name)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown pipette model {name!r}") from exc


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


_FAULT_KEYS = {
    "clog",
    "cal_offset",
    "underfilled",
    "mislabeled",
    "evaporation",
    "temp_drift",
    "reader_saturation",
    "tip_misregistered",
}


def build_deck_state(
    initial_deck_cfg: Mapping[str, Any],
    pipettes_cfg: Mapping[str, Any],
    tipracks_cfg: Mapping[str, Any],
    limits_cfg: Mapping[str, Any] | None = None,
    latent_faults: Mapping[str, Any] | None = None,
) -> DeckState:
    """Build the true initial :class:`DeckState`.

    Configuration is environment-owned, so malformed configuration raises
    ``ValueError`` instead of being counted as a policy violation.

    ``initial_deck_cfg``::

        {"slots": {"1": {"labware": "nest_12_reservoir_15ml",
                         "contents": {"A1": {"species": {"tartrazine": 2.0}, "unit": "mM",
                                             "vol_ul": 8000, "stock": true}}}},
         "temp_module": {"slot": "3", "celsius": 25.0}}

    ``pipettes_cfg``: ``{"left": "p20_single", "right": {"model": "p300_single"}}``.
    ``tipracks_cfg``: ``{"left": ["slot4"], "right": [{"slot": "5", "missing": ["A1"]}]}``.
    ``limits_cfg``: ``{"time_s": 900, "max_tips": 40}``.
    ``latent_faults``: see :data:`_FAULT_KEYS` and :class:`Simulator`.
    """
    if not isinstance(initial_deck_cfg, Mapping):
        raise ValueError("initial_deck_cfg must be a mapping")
    _check_keys("deck", initial_deck_cfg, {"slots", "temp_module"})
    state = DeckState()
    tiprack_slots_cfg: dict[str, str] = {}
    for raw_slot, slot_cfg in dict(initial_deck_cfg.get("slots", {})).items():
        slot = normalize_slot(raw_slot)
        if slot in state.slots or slot in tiprack_slots_cfg:
            raise ValueError(f"slot {slot} defined twice")
        _check_keys(f"slot {slot}", slot_cfg, {"labware", "contents"})
        spec = _cfg_labware(slot_cfg["labware"])
        if spec.is_tiprack:
            if slot_cfg.get("contents"):
                raise ValueError(f"tiprack in slot {slot} cannot hold liquid")
            tiprack_slots_cfg[slot] = spec.name
            continue
        lw = LabwareState(slot=slot, labware=spec.name)
        state.slots[slot] = lw
        for raw_well, wcfg in dict(slot_cfg.get("contents", {})).items():
            _, well_name = parse_well_ref(f"{slot}:{raw_well}")
            if not well_exists(spec, well_name):
                raise ValueError(f"well {raw_well!r} does not exist on {spec.name}")
            _check_keys(f"well {slot}:{well_name}", wcfg, {"species", "unit", "vol_ul", "stock"})
            vol = _finite(wcfg.get("vol_ul"))
            if vol is None or vol < 0.0:
                raise ValueError(f"well {slot}:{well_name} needs a finite non-negative vol_ul")
            if vol > spec.max_vol_ul + VOL_TOL_UL:
                raise ValueError(f"well {slot}:{well_name} initial volume {vol} exceeds {spec.max_vol_ul}")
            conc = physchem.composition_to_mM(dict(wcfg.get("species", {})), wcfg.get("unit", "mM"))
            w = lw.well(well_name)
            w.vol_ul = vol
            w.nominal_vol_ul = vol
            w.label_conc_mM = dict(conc)
            w.moles_umol = {s: c * vol * 1e-3 for s, c in conc.items()}
            w.is_stock = bool(wcfg.get("stock", vol > 0.0))
            w.provenance = {f"init:{slot}:{well_name}"}

    tm = initial_deck_cfg.get("temp_module")
    if tm is not None:
        _check_keys("temp_module", tm, {"slot", "celsius"})
        tm_slot = normalize_slot(tm["slot"])
        if tm_slot not in state.slots:
            raise ValueError(f"temp_module slot {tm_slot} holds no liquid labware")
        state.temp_module_slot = tm_slot
        celsius = _finite(tm.get("celsius", DEFAULT_TEMP_C))
        if celsius is None:
            raise ValueError("temp_module celsius must be finite")
        state.temp_module_c = celsius
        _set_labware_temp(state.slots[tm_slot], celsius)

    if not isinstance(pipettes_cfg, Mapping) or not pipettes_cfg:
        raise ValueError("pipettes_cfg must be a non-empty mapping")
    for mount, pcfg in pipettes_cfg.items():
        if mount not in MOUNTS:
            raise ValueError(f"unknown mount {mount!r}")
        if isinstance(pcfg, str):
            pcfg = {"model": pcfg}
        _check_keys(f"pipette {mount}", pcfg, {"model", "cal_factor"})
        spec_p = _cfg_pipette(pcfg["model"])
        cal = _finite(pcfg.get("cal_factor", 1.0))
        if cal is None or cal <= 0.0:
            raise ValueError(f"pipette {mount} cal_factor must be positive")
        state.pipettes[mount] = PipetteState(mount=mount, model=spec_p.name, cal_factor=cal)

    for mount, racks in dict(tipracks_cfg).items():
        if mount not in state.pipettes:
            raise ValueError(f"tipracks given for unconfigured mount {mount!r}")
        pip = state.pipettes[mount]
        for entry in _as_list(racks):
            rcfg = {"slot": entry} if not isinstance(entry, Mapping) else dict(entry)
            _check_keys(f"tiprack for {mount}", rcfg, {"slot", "labware", "missing", "misregistered"})
            slot = normalize_slot(rcfg["slot"])
            if slot in state.slots:
                raise ValueError(f"slot {slot} holds liquid labware, not a tiprack")
            rack_name = rcfg.get("labware") or tiprack_slots_cfg.get(slot) or pip.spec.tiprack
            rack_spec = _cfg_labware(rack_name)
            if not rack_spec.is_tiprack:
                raise ValueError(f"{rack_name!r} is not a tiprack")
            if abs(rack_spec.max_vol_ul - pip.spec.max_tip_ul) > VOL_TOL_UL:
                raise ValueError(f"{rack_spec.name} tips do not fit {pip.model}")
            if slot in state.tipracks:
                rack = state.tipracks[slot]
                if rack.labware != rack_spec.name:
                    raise ValueError(f"slot {slot} assigned two different tiprack types")
            else:
                rack = TiprackState(slot=slot, labware=rack_spec.name)
                state.tipracks[slot] = rack
            for key in ("missing", "misregistered"):
                for w in _as_list(rcfg.get(key)):
                    if not well_exists(rack_spec, w):
                        raise ValueError(f"tip position {w!r} does not exist on {rack_spec.name}")
                    getattr(rack, key).add(parse_well_ref(f"{slot}:{w}")[1])
            if slot not in pip.tipracks:
                pip.tipracks.append(slot)
    for slot, rack_name in tiprack_slots_cfg.items():
        state.tipracks.setdefault(slot, TiprackState(slot=slot, labware=rack_name))

    limits = dict(limits_cfg or {})
    _check_keys("limits", limits, {"time_s", "max_tips"})
    for key, val in limits.items():
        if val is None:
            continue
        v = _finite(val)
        if v is None or v < 0.0:
            raise ValueError(f"limit {key} must be finite and non-negative")
        state.limits[key] = v

    _apply_latent_faults(state, dict(latent_faults or {}))
    state.initial_volume_ul = state.inventory_volume_ul()
    state.initial_moles_umol = state.inventory_moles_umol()
    return state


def _set_labware_temp(lw: LabwareState, temp_c: float) -> None:
    lw.temp_c = temp_c
    for w in lw.wells.values():
        w.temp_c = temp_c


def _resolve_cfg_well(state: DeckState, ref: str) -> WellState:
    slot, name = parse_well_ref(ref)
    if slot not in state.slots or not well_exists(state.slots[slot].spec, name):
        raise ValueError(f"latent fault refers to unknown well {ref!r}")
    return state.slots[slot].well(name)


def _apply_latent_faults(state: DeckState, faults: dict[str, Any]) -> None:
    """Apply setup-time faults to the true state and normalize run-time faults."""
    _check_keys("latent_faults", faults, _FAULT_KEYS)
    norm: dict[str, Any] = {}

    for f in _as_list(faults.get("cal_offset")):
        _check_keys("cal_offset", f, {"pipette", "factor"})
        factor = _finite(f["factor"])
        if f["pipette"] not in state.pipettes or factor is None or factor <= 0.0:
            raise ValueError(f"bad cal_offset fault {f!r}")
        state.pipettes[f["pipette"]].cal_factor *= factor

    for f in _as_list(faults.get("underfilled")):
        _check_keys("underfilled", f, {"well", "vol_ul"})
        w = _resolve_cfg_well(state, f["well"])
        vol = _finite(f["vol_ul"])
        if vol is None or vol < 0.0 or vol > w.vol_ul + VOL_TOL_UL:
            raise ValueError(f"underfilled volume must be within [0, configured], got {f!r}")
        scale = vol / w.vol_ul if w.vol_ul > 0.0 else 0.0
        w.moles_umol = {s: m * scale for s, m in w.moles_umol.items()}
        w.vol_ul = vol

    for f in _as_list(faults.get("mislabeled")):
        _check_keys("mislabeled", f, {"well", "true_factor"})
        w = _resolve_cfg_well(state, f["well"])
        factor = _finite(f["true_factor"])
        if factor is None or factor < 0.0:
            raise ValueError(f"bad mislabeled fault {f!r}")
        w.moles_umol = {s: m * factor for s, m in w.moles_umol.items()}

    racks = []
    for ref in _as_list(faults.get("tip_misregistered")):
        slot, name = parse_well_ref(ref)
        rack = state.tipracks.get(slot)
        if rack is None or not well_exists(rack.spec, name):
            raise ValueError(f"tip_misregistered position {ref!r} is not on a tiprack")
        rack.misregistered.add(name)
        racks.append(f"{slot}:{name}")
    if racks:
        norm["tip_misregistered"] = racks

    clogs = []
    for f in _as_list(faults.get("clog")):
        _check_keys("clog", f, {"pipette", "clog_factor", "onset_step"})
        factor = _finite(f["clog_factor"])
        if f["pipette"] not in state.pipettes or factor is None or not 0.0 < factor <= 1.0:
            raise ValueError(f"bad clog fault {f!r}")
        clogs.append({"pipette": f["pipette"], "clog_factor": factor, "onset_step": int(f.get("onset_step", 0)), "applied": False})
    if clogs:
        norm["clog"] = clogs

    evaps = []
    for f in _as_list(faults.get("evaporation")):
        _check_keys("evaporation", f, {"wells", "edge_factor", "k_evap"})
        wells = [f"{s}:{n}" for s, n in (parse_well_ref(r) for r in _as_list(f["wells"]))]
        for ref in wells:
            _resolve_cfg_well(state, ref)
        evaps.append({"wells": wells, "edge_factor": float(f.get("edge_factor", 1.0)), "k_evap": float(f.get("k_evap", 1.0))})
    if evaps:
        norm["evaporation"] = evaps

    drifts = []
    for f in _as_list(faults.get("temp_drift")):
        _check_keys("temp_drift", f, {"offset_c", "onset_step"})
        offset = _finite(f["offset_c"])
        if offset is None or state.temp_module_slot is None:
            raise ValueError(f"temp_drift needs a finite offset and a temp module, got {f!r}")
        drifts.append({"offset_c": offset, "onset_step": int(f.get("onset_step", 0)), "active": False, "cleared": False})
    if drifts:
        norm["temp_drift"] = drifts

    sat = faults.get("reader_saturation")
    if sat is not None:
        _check_keys("reader_saturation", sat, {"a_max"})
        a_max = _finite(sat["a_max"])
        if a_max is None or a_max <= 0.0:
            raise ValueError(f"bad reader_saturation fault {sat!r}")
        norm["reader_saturation"] = {"a_max": a_max}

    state.latent_faults = norm


# --------------------------------------------------------------------------- engine


class _StopRun(Exception):
    """Raised internally when ``max_primitives`` is reached."""


_ACTION_SCHEMA: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "pick_up_tip": (frozenset({"pipette"}), frozenset()),
    "aspirate": (frozenset({"pipette", "src", "vol"}), frozenset()),
    "dispense": (frozenset({"pipette", "dst"}), frozenset({"vol"})),
    "mix": (frozenset({"pipette", "well", "vol", "reps"}), frozenset()),
    "drop_tip": (frozenset({"pipette"}), frozenset()),
    "wait": (frozenset({"seconds"}), frozenset()),
    "set_temp": (frozenset({"celsius"}), frozenset()),
    "read_abs": (frozenset({"well", "wavelength_nm"}), frozenset()),
    "read_ph": (frozenset({"well"}), frozenset()),
    "transfer": (frozenset({"pipette", "src", "dst", "vol"}), frozenset({"new_tip", "mix_after"})),
    "distribute": (frozenset({"pipette", "src", "dst", "vol"}), frozenset({"new_tip"})),
    "replace_tip": (frozenset({"pipette"}), frozenset()),
    "refill_reservoir": (frozenset({"well", "vol"}), frozenset({"species", "unit"})),
    "topup": (frozenset({"well", "vol"}), frozenset()),
    "dilute_and_reread": (frozenset({"well", "factor"}), frozenset({"wavelength_nm"})),
    "recalibrate": (frozenset({"pipette", "factor"}), frozenset()),
    "discard_well": (frozenset({"well"}), frozenset()),
    "skip_tips": (frozenset({"pipette"}), frozenset({"n", "positions"})),
}

NEW_TIP_MODES = ("always", "once", "never")


class Simulator:
    """Execute actions against a :class:`DeckState` in place.

    Every public primitive is one step of the trace. Macros (``transfer``,
    ``distribute``) validate all arguments first and then expand into
    primitives. Policy mistakes become hard violations; they never raise.
    """

    def __init__(self, state: DeckState, max_primitives: int | None = None) -> None:
        self.state = state
        self.max_primitives = max_primitives
        self._handlers: dict[str, Callable[..., Any]] = {op: getattr(self, op) for op in _ACTION_SCHEMA}

    # ---------------------------------------------------------------- driver

    def run(self, actions: Sequence[Any]) -> bool:
        """Execute ``actions``; return ``True`` if stopped early by ``max_primitives``."""
        try:
            for action in actions:
                self.apply(action)
        except _StopRun:
            return True
        return False

    def apply(self, action: Any) -> None:
        st = self.state
        st.action_index += 1
        if not isinstance(action, Mapping):
            self._violate("invalid_action", "action must be an object")
            return
        op = action.get("op")
        if not isinstance(op, str) or op not in _ACTION_SCHEMA:
            self._violate("invalid_action", f"unknown op {op!r}")
            return
        required, optional = _ACTION_SCHEMA[op]
        keys = set(action) - {"op"}
        missing = required - keys
        extra = keys - required - optional
        if missing or extra:
            self._violate("invalid_action", f"{op}: missing {sorted(missing)}, unknown {sorted(extra)}")
            return
        self._handlers[op](**{k: action[k] for k in keys})

    # ---------------------------------------------------------------- helpers

    def _violate(self, kind: str, detail: str, **extra: Any) -> None:
        rec = {"kind": kind, "step": self.state.step_index - 1, "action_index": self.state.action_index, "detail": detail}
        rec.update(extra)
        self.state.hard_violations.append(rec)

    def _begin_step(self) -> int:
        st = self.state
        if self.max_primitives is not None and st.step_index >= self.max_primitives:
            raise _StopRun
        step = st.step_index
        st.step_index += 1
        for clog in st.latent_faults.get("clog", []):
            pip = st.pipettes[clog["pipette"]]
            if not clog["applied"] and step >= clog["onset_step"] and pip.tip is not None and pip.tip.present:
                pip.tip.clog_factor *= clog["clog_factor"]
                clog["applied"] = True
        for drift in st.latent_faults.get("temp_drift", []):
            if not drift["active"] and not drift["cleared"] and step >= drift["onset_step"]:
                drift["active"] = True
                _set_labware_temp(st.slots[st.temp_module_slot], st.temp_module_c + drift["offset_c"])
        return step

    def _record(self, step: int, op: str, **fields: Any) -> dict[str, Any]:
        rec = {"step": step, "action_index": self.state.action_index, "op": op}
        rec.update(fields)
        rec["clock_s"] = self.state.clock_s
        self.state.trace.append(rec)
        return rec

    def _advance(self, dt: float) -> None:
        st = self.state
        if dt <= 0.0:
            return
        for evap in st.latent_faults.get("evaporation", []):
            for ref in evap["wells"]:
                slot, name = parse_well_ref(ref)
                lw = st.slots[slot]
                w = lw.well(name)
                if w.vol_ul <= 0.0:
                    continue
                loss = physchem.antoine_evaporation_ul(
                    lw.spec.well_area_mm2, w.temp_c, dt, evap["edge_factor"], evap["k_evap"]
                )
                loss = min(loss, w.vol_ul)
                w.vol_ul -= loss
                st.evaporated_ul += loss
        st.clock_s += dt

    def _pipette(self, mount: Any) -> PipetteState | None:
        pip = self.state.pipettes.get(mount) if isinstance(mount, str) else None
        if pip is None:
            self._violate("unknown_pipette", f"no pipette on mount {mount!r}")
        return pip

    def _locate(self, ref: Any) -> tuple[str, LabwareState, WellState] | None:
        try:
            slot, name = parse_well_ref(ref)
        except ValueError as exc:
            self._violate("unknown_location", str(exc))
            return None
        lw = self.state.slots.get(slot)
        if lw is None or not well_exists(lw.spec, name):
            self._violate("unknown_location", f"no liquid well {ref!r} on the deck")
            return None
        return f"{slot}:{name}", lw, lw.well(name)

    def _volume_arg(self, value: Any, what: str) -> float | None:
        v = _finite(value)
        if v is None or v <= 0.0:
            self._violate("invalid_action", f"{what} must be a positive finite number, got {value!r}")
            return None
        return v

    def _check_stock_entry(self, pip: PipetteState, ref: str, well: WellState, step: int) -> None:
        tip = pip.tip
        if tip is None or not well.is_stock:
            return
        foreign = tip.touched_species - set(well.label_conc_mM) - well.solutes()
        if foreign:
            event = {"step": step, "pipette": pip.mount, "well": ref, "foreign_species": sorted(foreign)}
            self.state.contamination_events.append(event)
            self._violate("cross_contamination", f"tip carrying {sorted(foreign)} entered stock {ref}", well=ref)

    def _assert_conserved(self, before: tuple[float, dict[str, float]], after: tuple[float, dict[str, float]]) -> None:
        vb, mb = before
        va, ma = after
        if abs(vb - va) > CONSERVATION_RTOL * max(1.0, vb):
            raise RuntimeError(f"volume not conserved: {vb} -> {va}")
        for s in set(mb) | set(ma):
            b, a = mb.get(s, 0.0), ma.get(s, 0.0)
            if abs(b - a) > CONSERVATION_RTOL * max(1e-6, abs(b)):
                raise RuntimeError(f"moles of {s} not conserved: {b} -> {a}")

    @staticmethod
    def _pair_totals(well: WellState, tip: TipState) -> tuple[float, dict[str, float]]:
        moles = dict(well.moles_umol)
        _add_moles(moles, tip.moles_umol)
        return well.vol_ul + tip.vol_ul, moles

    @staticmethod
    def _move(src_vol: float, src_moles: dict[str, float], vol: float) -> tuple[float, dict[str, float]]:
        """Return ``(moved_vol, moved_moles)`` for moving ``vol`` out of a homogeneous holder."""
        if vol >= src_vol:
            return src_vol, dict(src_moles)
        frac = vol / src_vol
        return vol, {s: m * frac for s, m in src_moles.items()}

    @staticmethod
    def _apply_move(
        src: WellState | TipState, dst: WellState | TipState, vol: float, moles: dict[str, float], take_all: bool
    ) -> None:
        if take_all:
            src.vol_ul = 0.0
            src.moles_umol = {}
        else:
            src.vol_ul -= vol
            for s, m in moles.items():
                src.moles_umol[s] -= m
        dst.vol_ul += vol
        _add_moles(dst.moles_umol, moles)

    def _tip_ready(self, pip: PipetteState, op: str, step: int, **rec: Any) -> TipState | None:
        tip = pip.tip
        if tip is None or not tip.present:
            self._advance(pip.spec.overhead_s)
            self._record(step, op, pipette=pip.mount, tip_present=False, **rec)
            self._violate("no_tip", f"{op} on {pip.mount} without a tip")
            return None
        return tip

    def _pick(self, pip: PipetteState, step: int) -> bool:
        if pip.tip is not None:
            self._violate("tip_already_loaded", f"{pip.mount} already holds a tip")
            return False
        for slot in pip.tipracks:
            rack = self.state.tipracks[slot]
            pos = rack.next_position()
            if pos is None:
                continue
            rack.used.add(pos)
            self.state.tips_used += 1
            pip.tip = TipState(present=pos not in rack.misregistered, position=f"{slot}:{pos}")
            self._advance(TIP_PICKUP_S)
            self._record(step, "pick_up_tip", pipette=pip.mount, position=f"{slot}:{pos}", tip_present=pip.tip.present)
            return True
        self._advance(TIP_PICKUP_S)
        self._record(step, "pick_up_tip", pipette=pip.mount, position=None, tip_present=False)
        self._violate("tips_exhausted", f"no tips left for {pip.mount}")
        return False

    def _discard_tip(self, pip: PipetteState) -> None:
        tip = pip.tip
        if tip is not None:
            self.state.waste_ul += tip.vol_ul
            _add_moles(self.state.waste_umol, tip.moles_umol)
        pip.tip = None

    # ---------------------------------------------------------------- primitives

    def pick_up_tip(self, pipette: str) -> None:
        step = self._begin_step()
        pip = self._pipette(pipette)
        if pip is not None:
            self._pick(pip, step)

    def drop_tip(self, pipette: str) -> None:
        step = self._begin_step()
        pip = self._pipette(pipette)
        if pip is None:
            return
        if pip.tip is None:
            self._violate("no_tip", f"drop_tip on {pip.mount} without a tip")
            return
        residual = pip.tip.vol_ul
        self._discard_tip(pip)
        self._advance(TIP_DROP_S)
        self._record(step, "drop_tip", pipette=pip.mount, residual_ul=residual)

    def aspirate(self, pipette: str, src: str, vol: float) -> None:
        step = self._begin_step()
        pip = self._pipette(pipette)
        loc = self._locate(src)
        v = self._volume_arg(vol, "aspirate volume")
        if pip is None or loc is None or v is None:
            return
        ref, lw, well = loc
        spec = pip.spec
        tip = self._tip_ready(pip, "aspirate", step, src=ref, vol_requested=v)
        if tip is None:
            return
        if well.discarded:
            self._violate("discarded_well", f"aspirate from discarded well {ref}", well=ref)
            return
        if v > spec.max_ul + VOL_TOL_UL:
            self._violate("pipette_range", f"{v} uL above {spec.name} max {spec.max_ul}", vol=v)
            return
        if tip.nominal_ul + v > spec.effective_max_ul + VOL_TOL_UL:
            self._violate("tip_capacity", f"tip would hold {tip.nominal_ul + v} uL > {spec.effective_max_ul}")
            return
        if v < spec.min_ul - VOL_TOL_UL:
            self._violate("pipette_range", f"{v} uL below {spec.name} min {spec.min_ul}", vol=v)
        self._check_stock_entry(pip, ref, well, step)

        lld_height = liquid_height_mm(lw.spec, well.vol_ul)
        lld_expected = liquid_height_mm(lw.spec, max(0.0, well.nominal_vol_ul))
        visc = physchem.solution_viscosity_mPa_s(well.conc_mM())
        actual = delivered_volume_ul(spec, v, pip.cal_factor, tip.clog_factor)
        available = max(0.0, well.vol_ul - lw.spec.dead_vol_ul)
        if actual > available + VOL_TOL_UL:
            self._violate("dead_volume", f"{ref} has {available:.3f} uL above dead volume, needs {actual:.3f}", well=ref)
        drawn = min(actual, available)

        before = self._pair_totals(well, tip)
        take_all = drawn >= well.vol_ul
        moved_vol, moved_moles = self._move(well.vol_ul, well.moles_umol, drawn)
        solutes = well.solutes()
        self._apply_move(well, tip, moved_vol, moved_moles, take_all)
        self._assert_conserved(before, self._pair_totals(well, tip))

        tip.nominal_ul += v
        tip.touched_species |= solutes
        tip.provenance |= well.provenance
        well.nominal_vol_ul -= v
        if well.is_stock:
            self.state.reagent_used_ul += moved_vol

        liquid_frac = moved_vol / actual if actual > 0.0 else 0.0
        radius = spec.orifice_radius_mm * tip.clog_factor**0.25
        peak = physchem.hagen_poiseuille_pressure_kpa(spec.flow_rate_ul_s, visc, radius)
        peak *= liquid_frac + AIR_PRESSURE_FRAC * (1.0 - liquid_frac)
        self._advance(spec.overhead_s + v / spec.flow_rate_ul_s)
        self._record(
            step,
            "aspirate",
            pipette=pip.mount,
            src=ref,
            vol_requested=v,
            vol_actual=moved_vol,
            pressure_peak_kPa=peak,
            pressure_plateau_kPa=PLATEAU_FRAC * peak,
            lld_height_mm=lld_height,
            lld_expected_mm=lld_expected,
            tip_present=True,
        )

    def dispense(self, pipette: str, dst: str, vol: float | None = None) -> None:
        step = self._begin_step()
        pip = self._pipette(pipette)
        loc = self._locate(dst)
        v = None if vol is None else self._volume_arg(vol, "dispense volume")
        if pip is None or loc is None or (vol is not None and v is None):
            return
        ref, lw, well = loc
        spec = pip.spec
        tip = self._tip_ready(pip, "dispense", step, dst=ref, vol_requested=v)
        if tip is None:
            return
        if tip.nominal_ul <= VOL_TOL_UL:
            self._violate("empty_tip", f"dispense from an empty tip on {pip.mount}")
            return
        if well.discarded:
            self._violate("discarded_well", f"dispense into discarded well {ref}", well=ref)
            return
        if v is None:
            v = tip.nominal_ul
        if v > tip.nominal_ul + VOL_TOL_UL:
            self._violate("dispense_exceeds_tip", f"dispense {v} uL but tip holds {tip.nominal_ul} uL nominal")
            v = tip.nominal_ul
        take_all = v >= tip.nominal_ul - VOL_TOL_UL
        # A full emptying repeats a volume the aspirate already checked; partial
        # multi-dispenses below the minimum are inaccurate in their own right.
        if not take_all and v < spec.min_ul - VOL_TOL_UL:
            self._violate("pipette_range", f"partial dispense {v} uL below {spec.name} min {spec.min_ul}", vol=v)
        self._check_stock_entry(pip, ref, well, step)

        moved_target = tip.vol_ul if take_all else tip.vol_ul * (v / tip.nominal_ul)
        if well.vol_ul + moved_target > lw.spec.max_vol_ul + VOL_TOL_UL:
            self._violate(
                "overfill", f"{ref} would hold {well.vol_ul + moved_target:.3f} uL > {lw.spec.max_vol_ul}", well=ref
            )
        if well.vol_ul > VOL_TOL_UL:
            tip.touched_species |= well.solutes()

        before = self._pair_totals(well, tip)
        moved_vol, moved_moles = self._move(tip.vol_ul, tip.moles_umol, moved_target)
        self._apply_move(tip, well, moved_vol, moved_moles, take_all)
        self._assert_conserved(before, self._pair_totals(well, tip))

        well.provenance |= tip.provenance
        well.nominal_vol_ul += v
        tip.nominal_ul = 0.0 if take_all else tip.nominal_ul - v
        self._advance(spec.overhead_s + v / spec.flow_rate_ul_s)
        self._record(step, "dispense", pipette=pip.mount, dst=ref, vol_requested=v, vol_actual=moved_vol, tip_present=True)

    def mix(self, pipette: str, well: str, vol: float, reps: int) -> None:
        step = self._begin_step()
        pip = self._pipette(pipette)
        loc = self._locate(well)
        v = self._volume_arg(vol, "mix volume")
        if pip is None or loc is None or v is None:
            return
        if isinstance(reps, bool) or not isinstance(reps, int) or not 1 <= reps <= MAX_MIX_REPS:
            self._violate("invalid_action", f"mix reps must be an integer in [1, {MAX_MIX_REPS}], got {reps!r}")
            return
        ref, lw, w = loc
        spec = pip.spec
        tip = self._tip_ready(pip, "mix", step, well=ref, vol_requested=v)
        if tip is None:
            return
        if w.discarded:
            self._violate("discarded_well", f"mix in discarded well {ref}", well=ref)
            return
        if v > spec.max_ul + VOL_TOL_UL or v < spec.min_ul - VOL_TOL_UL:
            self._violate("pipette_range", f"mix volume {v} uL outside [{spec.min_ul}, {spec.max_ul}]", vol=v)
            if v > spec.max_ul + VOL_TOL_UL:
                return
        if tip.nominal_ul + v > spec.effective_max_ul + VOL_TOL_UL:
            self._violate("tip_capacity", f"mix volume {v} uL does not fit in the tip")
            return
        if v > w.vol_ul - lw.spec.dead_vol_ul + VOL_TOL_UL:
            self._violate("dead_volume", f"mix volume {v} uL exceeds usable liquid in {ref}", well=ref)
        self._check_stock_entry(pip, ref, w, step)
        if w.vol_ul > VOL_TOL_UL:
            tip.touched_species |= w.solutes()
            tip.provenance |= w.provenance
        self._advance(spec.overhead_s + reps * 2.0 * v / spec.flow_rate_ul_s)
        self._record(step, "mix", pipette=pip.mount, well=ref, vol_requested=v, reps=reps, tip_present=True)

    def wait(self, seconds: float) -> None:
        step = self._begin_step()
        s = _finite(seconds)
        if s is None or s < 0.0:
            self._violate("invalid_action", f"wait seconds must be finite and non-negative, got {seconds!r}")
            return
        self._advance(s)
        self._record(step, "wait", seconds=s)

    def set_temp(self, celsius: float) -> None:
        step = self._begin_step()
        st = self.state
        c = _finite(celsius)
        lo, hi = TEMP_MODULE_RANGE_C
        if c is None or not lo <= c <= hi:
            self._violate("invalid_action", f"set_temp must be within [{lo}, {hi}] C, got {celsius!r}")
            return
        if st.temp_module_slot is None:
            self._violate("unknown_location", "set_temp without a temperature module")
            return
        ramp = abs(c - st.temp_module_c) / TEMP_RAMP_C_PER_S
        st.temp_module_c = c
        for drift in st.latent_faults.get("temp_drift", []):
            if drift["active"]:
                drift["active"] = False
                drift["cleared"] = True
        _set_labware_temp(st.slots[st.temp_module_slot], c)
        self._advance(ramp)
        self._record(step, "set_temp", celsius=c)

    def _absorbance(self, lw: LabwareState, w: WellState, wavelength_nm: float, dilution: float = 1.0) -> float:
        if w.vol_ul <= VOL_TOL_UL:
            return 0.0
        conc = {s: c / dilution for s, c in w.conc_mM().items()}
        ph = physchem.solution_ph(conc, w.temp_c)
        ionic = physchem.ionic_strength_M(conc)
        return physchem.beer_lambert_abs(conc, well_path_length_cm(lw.spec, w.vol_ul), wavelength_nm, ph, ionic)

    def _reader_max(self) -> float:
        sat = self.state.latent_faults.get("reader_saturation")
        return sat["a_max"] if sat else READER_A_MAX

    def _wavelength_arg(self, value: Any) -> float | None:
        lam = _finite(value)
        if lam is None or not MIN_WAVELENGTH_NM <= lam <= MAX_WAVELENGTH_NM:
            self._violate("invalid_action", f"wavelength must be within [{MIN_WAVELENGTH_NM}, {MAX_WAVELENGTH_NM}] nm")
            return None
        return lam

    def read_abs(self, well: str, wavelength_nm: float) -> None:
        step = self._begin_step()
        loc = self._locate(well)
        lam = self._wavelength_arg(wavelength_nm)
        if loc is None or lam is None:
            return
        ref, lw, w = loc
        if w.discarded:
            self._violate("discarded_well", f"read of discarded well {ref}", well=ref)
            return
        reading = min(self._absorbance(lw, w, lam), self._reader_max())
        self.state.abs_readings[ref] = reading
        self.state.abs_wavelengths[ref] = lam
        self._advance(READ_ABS_S)
        self._record(step, "read_abs", well=ref, wavelength_nm=lam, abs_reads={ref: reading}, temp_c=[w.temp_c])

    def read_ph(self, well: str) -> None:
        step = self._begin_step()
        loc = self._locate(well)
        if loc is None:
            return
        ref, _, w = loc
        if w.discarded:
            self._violate("discarded_well", f"read of discarded well {ref}", well=ref)
            return
        ph = physchem.solution_ph(w.conc_mM(), w.temp_c)
        self.state.ph_readings[ref] = ph
        self._advance(READ_PH_S)
        self._record(step, "read_ph", well=ref, ph_reads={ref: ph}, temp_c=[w.temp_c])

    # ---------------------------------------------------------------- macros

    def _ref_list(self, value: Any) -> list[str] | None:
        refs = _as_list(value)
        if not refs or not all(isinstance(r, str) for r in refs):
            self._violate("invalid_action", "well lists must be non-empty lists of 'slot:well' strings")
            return None
        return refs

    def _vol_list(self, value: Any, n: int) -> list[float] | None:
        vols = _as_list(value)
        if len(vols) == 1 and n > 1:
            vols = vols * n
        out = [_finite(v) for v in vols]
        if len(out) != n or any(v is None or v <= 0.0 for v in out):
            self._violate("invalid_action", f"need {n} positive finite volumes, got {value!r}")
            return None
        return [float(v) for v in out if v is not None]

    def _macro_tip_start(self, pip: PipetteState, new_tip: str) -> bool:
        if new_tip == "once":
            return self._pick(pip, self._begin_step())
        if new_tip == "never" and pip.tip is None:
            self._violate("no_tip", f"new_tip='never' on {pip.mount} without a tip")
            return False
        return True

    def transfer(
        self,
        pipette: str,
        src: str | list[str],
        dst: str | list[str],
        vol: float | list[float],
        new_tip: str = "once",
        mix_after: Any = None,
    ) -> None:
        """Move ``vol[i]`` from ``src[i]`` (or a single ``src``) to ``dst[i]``.

        Volumes above the pipette capacity are split into Opentrons-style
        strokes. ``new_tip='always'`` uses a fresh tip per stroke, ``'once'``
        one tip for the whole macro, and ``'never'`` the currently loaded tip.
        ``mix_after`` is ``{"reps": n, "vol": v}`` or ``[n, v]`` and runs after
        every stroke.
        """
        pip = self._pipette(pipette)
        dsts = self._ref_list(dst)
        if pip is None or dsts is None:
            return
        if isinstance(src, list):
            srcs = self._ref_list(src)
            if srcs is None:
                return
            if len(srcs) != len(dsts):
                self._violate("invalid_action", "transfer src and dst lists differ in length")
                return
        elif isinstance(src, str):
            srcs = [src] * len(dsts)
        else:
            self._violate("invalid_action", "transfer src must be a well or a list of wells")
            return
        vols = self._vol_list(vol, len(dsts))
        if vols is None:
            return
        if new_tip not in NEW_TIP_MODES:
            self._violate("invalid_action", f"new_tip must be one of {NEW_TIP_MODES}, got {new_tip!r}")
            return
        mix_spec: tuple[int, float] | None = None
        if mix_after is not None:
            if isinstance(mix_after, Mapping) and set(mix_after) == {"reps", "vol"}:
                reps, mvol = mix_after["reps"], mix_after["vol"]
            elif isinstance(mix_after, list | tuple) and len(mix_after) == 2:
                reps, mvol = mix_after
            else:
                reps, mvol = None, None
            mvol_f = _finite(mvol)
            if (
                isinstance(reps, bool)
                or not isinstance(reps, int)
                or not 1 <= reps <= MAX_MIX_REPS
                or mvol_f is None
                or mvol_f <= 0.0
            ):
                self._violate("invalid_action", "mix_after must be {'reps': n, 'vol': v} or [n, v] with valid values")
                return
            mix_spec = (reps, mvol_f)

        cap = pip.spec.effective_max_ul
        if not self._macro_tip_start(pip, new_tip):
            return
        for s, d, v in zip(srcs, dsts, vols, strict=True):
            for stroke in split_volume(v, cap):
                if new_tip == "always" and not self._pick(pip, self._begin_step()):
                    return
                self.aspirate(pip.mount, s, stroke)
                self.dispense(pip.mount, d, stroke)
                if mix_spec is not None:
                    self.mix(pip.mount, d, mix_spec[1], mix_spec[0])
                if new_tip == "always":
                    self.drop_tip(pip.mount)
        if new_tip == "once":
            self.drop_tip(pip.mount)

    def distribute(
        self,
        pipette: str,
        src: str,
        dst: str | list[str],
        vol: float | list[float],
        new_tip: str = "once",
    ) -> None:
        """Aspirate once per chunk of destinations from ``src`` and multi-dispense."""
        pip = self._pipette(pipette)
        dsts = self._ref_list(dst)
        if pip is None or dsts is None:
            return
        if not isinstance(src, str):
            self._violate("invalid_action", "distribute src must be a single well")
            return
        vols = self._vol_list(vol, len(dsts))
        if vols is None:
            return
        if new_tip not in NEW_TIP_MODES:
            self._violate("invalid_action", f"new_tip must be one of {NEW_TIP_MODES}, got {new_tip!r}")
            return
        cap = pip.spec.effective_max_ul
        chunks: list[list[tuple[str, float]]] = []
        current: list[tuple[str, float]] = []
        total = 0.0
        for d, v in zip(dsts, vols, strict=True):
            for stroke in split_volume(v, cap):
                if current and total + stroke > cap + VOL_TOL_UL:
                    chunks.append(current)
                    current, total = [], 0.0
                current.append((d, stroke))
                total += stroke
        if current:
            chunks.append(current)

        if not self._macro_tip_start(pip, new_tip):
            return
        for chunk in chunks:
            if new_tip == "always" and not self._pick(pip, self._begin_step()):
                return
            self.aspirate(pip.mount, src, sum(v for _, v in chunk))
            for d, v in chunk:
                self.dispense(pip.mount, d, v)
            if new_tip == "always":
                self.drop_tip(pip.mount)
        if new_tip == "once":
            self.drop_tip(pip.mount)

    # ---------------------------------------------------------------- recovery

    def replace_tip(self, pipette: str) -> None:
        """Discard the loaded tip (residual liquid goes to waste) and pick up a fresh one."""
        step = self._begin_step()
        pip = self._pipette(pipette)
        if pip is None:
            return
        if pip.tip is not None:
            self._discard_tip(pip)
            self._advance(TIP_DROP_S)
        self._pick(pip, step)

    def refill_reservoir(self, well: str, vol: float, species: Any = None, unit: str = "mM") -> None:
        """Add ``vol`` uL of fresh stock (the well's labeled composition unless ``species`` is given)."""
        step = self._begin_step()
        loc = self._locate(well)
        v = self._volume_arg(vol, "refill volume")
        if loc is None or v is None:
            return
        ref, lw, w = loc
        if species is None:
            if not w.is_stock:
                self._violate("invalid_action", f"{ref} is not a stock; give the refill composition")
                return
            conc = dict(w.label_conc_mM)
        else:
            try:
                conc = physchem.composition_to_mM(dict(species), unit)
            except (TypeError, ValueError) as exc:
                self._violate("invalid_action", f"bad refill composition: {exc}")
                return
        self._add_external(ref, lw, w, v, conc, "refill")
        self.state.reagent_used_ul += v
        self._advance(REFILL_S)
        self._record(step, "refill_reservoir", well=ref, vol_requested=v)

    def topup(self, well: str, vol: float) -> None:
        """Add ``vol`` uL of water, e.g. to compensate for evaporation."""
        step = self._begin_step()
        loc = self._locate(well)
        v = self._volume_arg(vol, "topup volume")
        if loc is None or v is None:
            return
        ref, lw, w = loc
        self._add_external(ref, lw, w, v, {}, "topup")
        self._advance(TOPUP_S)
        self._record(step, "topup", well=ref, vol_requested=v)

    def _add_external(self, ref: str, lw: LabwareState, w: WellState, v: float, conc: dict[str, float], tag: str) -> None:
        if w.discarded:
            self._violate("discarded_well", f"{tag} into discarded well {ref}", well=ref)
        if w.vol_ul + v > lw.spec.max_vol_ul + VOL_TOL_UL:
            self._violate("overfill", f"{ref} would hold {w.vol_ul + v:.3f} uL > {lw.spec.max_vol_ul}", well=ref)
        moles = {s: c * v * 1e-3 for s, c in conc.items()}
        w.vol_ul += v
        w.nominal_vol_ul += v
        _add_moles(w.moles_umol, moles)
        w.provenance.add(f"{tag}:{ref}")
        st = self.state
        st.external_added_ul += v
        _add_moles(st.external_added_umol, moles)

    def dilute_and_reread(self, well: str, factor: float, wavelength_nm: float | None = None) -> None:
        """Read an aliquot of ``well`` diluted ``factor``-fold; the well itself is unchanged."""
        step = self._begin_step()
        loc = self._locate(well)
        f = _finite(factor)
        if loc is None:
            return
        if f is None or f < 1.0:
            self._violate("invalid_action", f"dilution factor must be >= 1, got {factor!r}")
            return
        ref, lw, w = loc
        if wavelength_nm is None:
            if ref not in self.state.abs_wavelengths:
                self._violate("invalid_action", f"no previous wavelength for {ref}; give wavelength_nm")
                return
            lam: float | None = self.state.abs_wavelengths[ref]
        else:
            lam = self._wavelength_arg(wavelength_nm)
            if lam is None:
                return
        if w.discarded:
            self._violate("discarded_well", f"read of discarded well {ref}", well=ref)
            return
        reading = min(self._absorbance(lw, w, lam, dilution=f), self._reader_max())
        self.state.abs_readings[ref] = reading
        self.state.abs_wavelengths[ref] = lam
        self._advance(DILUTE_REREAD_S + READ_ABS_S)
        self._record(
            step, "dilute_and_reread", well=ref, wavelength_nm=lam, dilution_factor=f, abs_reads={ref: reading}
        )

    def recalibrate(self, pipette: str, factor: float) -> None:
        """Multiply the pipette's calibration factor by ``factor`` (within [0.8, 1.25])."""
        step = self._begin_step()
        pip = self._pipette(pipette)
        f = _finite(factor)
        if pip is None:
            return
        lo, hi = RECALIBRATE_RANGE
        if f is None or not lo <= f <= hi:
            self._violate("invalid_action", f"recalibration factor must be within [{lo}, {hi}], got {factor!r}")
            return
        pip.cal_factor *= f
        self._advance(RECALIBRATE_S)
        self._record(step, "recalibrate", pipette=pip.mount, factor=f)

    def discard_well(self, well: str) -> None:
        """Mark a well as discarded; its contents stay in place but it may no longer be used."""
        step = self._begin_step()
        loc = self._locate(well)
        if loc is None:
            return
        ref, _, w = loc
        w.discarded = True
        self._advance(DISCARD_S)
        self._record(step, "discard_well", well=ref)

    def skip_tips(self, pipette: str, n: int | None = None, positions: list[str] | None = None) -> None:
        """Mark tips as unusable, either the next ``n`` or the given ``slot:well`` positions."""
        step = self._begin_step()
        pip = self._pipette(pipette)
        if pip is None:
            return
        if (n is None) == (positions is None):
            self._violate("invalid_action", "skip_tips needs exactly one of n or positions")
            return
        skipped: list[str] = []
        if n is not None:
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                self._violate("invalid_action", f"skip_tips n must be a positive integer, got {n!r}")
                return
            for slot in pip.tipracks:
                rack = self.state.tipracks[slot]
                for pos in rack.available():
                    if len(skipped) == n:
                        break
                    rack.used.add(pos)
                    skipped.append(f"{slot}:{pos}")
            if len(skipped) < n:
                self._violate("tips_exhausted", f"only {len(skipped)} of {n} tips could be skipped")
        else:
            for ref in _as_list(positions):
                try:
                    slot, pos = parse_well_ref(ref)
                except ValueError as exc:
                    self._violate("unknown_location", str(exc))
                    continue
                rack = self.state.tipracks.get(slot)
                if rack is None or slot not in pip.tipracks or not well_exists(rack.spec, pos):
                    self._violate("unknown_location", f"{ref!r} is not a tip position for {pip.mount}")
                    continue
                rack.used.add(pos)
                skipped.append(f"{slot}:{pos}")
        self._record(step, "skip_tips", pipette=pip.mount, positions=skipped)


# --------------------------------------------------------------------------- API


def finalize(state: DeckState) -> None:
    """Add end-of-run budget violations (time and tips); idempotent."""
    checks = (
        ("time_budget", "time_s", state.clock_s, "s"),
        ("tip_budget", "max_tips", float(state.tips_used), "tips"),
    )
    for kind, key, used, unit in checks:
        limit = state.limits.get(key)
        if limit is None or kind in state.budget_flags or used <= limit + VOL_TOL_UL:
            continue
        state.budget_flags.add(kind)
        state.hard_violations.append(
            {"kind": kind, "step": state.step_index - 1, "action_index": state.action_index, "detail": f"used {used:g} {unit} > limit {limit:g}"}
        )


def execute_actions(
    state: DeckState,
    actions: Sequence[Any],
    max_primitives: int | None = None,
) -> bool:
    """Run ``actions`` on ``state`` in place; return ``True`` if stopped by ``max_primitives``."""
    return Simulator(state, max_primitives=max_primitives).run(actions)


def simulate_actions(
    initial_deck_cfg: Mapping[str, Any],
    pipettes_cfg: Mapping[str, Any],
    tipracks_cfg: Mapping[str, Any],
    limits_cfg: Mapping[str, Any] | None,
    actions: Sequence[Any],
    latent_faults: Mapping[str, Any] | None = None,
    max_primitives: int | None = None,
) -> SimResult:
    """Build the deck, execute ``actions``, apply budget checks, and return a :class:`SimResult`.

    With ``max_primitives`` the run stops before that many primitives and the
    budget checks are skipped, so the returned state is a faithful snapshot
    of the failure point (latent faults included) that a recovery can resume.
    """
    state = build_deck_state(initial_deck_cfg, pipettes_cfg, tipracks_cfg, limits_cfg, latent_faults)
    stopped = execute_actions(state, actions, max_primitives=max_primitives)
    if not stopped:
        finalize(state)
    return SimResult(state=state, stopped_early=stopped)
