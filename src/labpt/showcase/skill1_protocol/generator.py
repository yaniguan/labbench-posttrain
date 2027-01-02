"""Deterministic Skill 1 item generator (NL goal -> verified liquid-handling protocol).

``generate_skill1_item(seed, split)`` samples a structured gold intent, a deck
that holds the needed stocks plus distractors, and an NL goal rendered by a
template family. Targets (per-well volume, composition, pH, ionic strength,
absorbance read) are computed from the intent alone; the oracle protocol is
compiled by :mod:`.oracle` and checked against the targets in ``liquid_sim``
before the item is returned. Time and tip limits are set from the oracle run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .. import physchem
from ..common.safety import assert_benign_text
from ..labware import get_labware, get_pipette, list_wells
from ..liquid_sim import simulate_actions
from . import nl_grammar
from .oracle import CompileError, buffer_composition, compile_intent, curve_layout

SEED_SPAN = 1_000_000
SPLIT_BASE: dict[str, int] = {
    "train_sft": 0,
    "train_grpo": 1_000_000,
    "dev": 2_000_000,
    "test_id": 3_000_000,
    "test_ood": 4_000_000,
}
SPLITS = tuple(SPLIT_BASE)
SKILL_TAG = 101
TASK_FAMILIES = ("serial_dilution", "standard_curve", "buffer")

PLATE96 = "corning_96_wellplate_360ul"
PLATE384 = "corning_384_wellplate_112ul"
RES12 = "nest_12_reservoir_15ml"
RES1 = "nest_1_reservoir_195ml"
TUBES = "opentrons_24_tuberack_1500ul"

DYES = {"tartrazine": 427.0, "brilliant_blue_fcf": 630.0}
MAX_TARGET_ABS = 2.2
MIN_COMPONENT_UL = 2.0
LIQUID_SLOTS = ("1", "2", "3", "5", "6", "8", "9")
TIPRACK_SLOTS = ("4", "7", "10", "11")
STOCK_CHOICES_MM = {
    "tartrazine": (2.0, 5.0, 10.0),
    "brilliant_blue_fcf": (0.5, 1.0, 2.0),
    "NaCl": (1000.0, 2000.0, 4000.0),
    "sucrose": (500.0, 1000.0),
}
DISTRACTOR_STOCKS = {
    "NaCl": 1000.0,
    "KCl": 1000.0,
    "sucrose": 500.0,
    "glycerol": 1000.0,
    "tartrazine": 5.0,
    "brilliant_blue_fcf": 1.0,
}


def effective_seed(seed: int, split: str) -> int:
    """Map ``seed`` into the split's disjoint integer range."""
    if split not in SPLIT_BASE:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return SPLIT_BASE[split] + int(seed) % SEED_SPAN


def make_rng(tag: int, eff_seed: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([tag, eff_seed]))


def _pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(len(seq)))]


def _sig3(x: float) -> float:
    return float(f"{x:.3g}") if x != 0 else 0.0


# --------------------------------------------------------------------------- deck


class _Deck:
    """Incrementally builds the deck: slots, stocks, and pipettes."""

    def __init__(self, rng: np.random.Generator, labware_shift: bool, stock_tubes: bool):
        self.rng = rng
        free = list(LIQUID_SLOTS)
        rng.shuffle(free)
        self.free = free
        self.slots: dict[str, dict[str, Any]] = {}
        self.res_slot = free.pop()
        self.slots[self.res_slot] = {"labware": RES12, "contents": {}}
        self.res_wells = [f"A{i}" for i in range(1, 13)]
        rng.shuffle(self.res_wells)
        self.tube_slot = None
        if stock_tubes:
            self.tube_slot = free.pop()
            self.slots[self.tube_slot] = {"labware": TUBES, "contents": {}}
            self.tube_wells = list_wells(get_labware(TUBES))
            rng.shuffle(self.tube_wells)
        self.water_ref: str
        if labware_shift:
            slot = free.pop()
            self.slots[slot] = {"labware": RES1, "contents": {"A1": {"species": {}, "unit": "mM", "vol_ul": 60000.0}}}
            self.water_ref = f"{slot}:A1"
        else:
            well = self.res_wells.pop()
            self.slots[self.res_slot]["contents"][well] = {"species": {}, "unit": "mM", "vol_ul": 12000.0}
            self.water_ref = f"{self.res_slot}:{well}"

    def add_stock(self, species: str, conc_mM: float) -> str:
        unit, value = "mM", conc_mM
        if conc_mM >= 1000.0 and self.rng.random() < 0.5:
            unit, value = "M", conc_mM / 1000.0
        if self.tube_slot is not None and self.rng.random() < 0.7:
            well = self.tube_wells.pop()
            self.slots[self.tube_slot]["contents"][well] = {"species": {species: value}, "unit": unit, "vol_ul": 1400.0}
            return f"{self.tube_slot}:{well}"
        well = self.res_wells.pop()
        vol = float(_pick(self.rng, (6000.0, 8000.0, 10000.0)))
        self.slots[self.res_slot]["contents"][well] = {"species": {species: value}, "unit": unit, "vol_ul": vol}
        return f"{self.res_slot}:{well}"

    def add_destination(self, labware: str) -> str:
        slot = self.free.pop()
        self.slots[slot] = {"labware": labware}
        return slot

    def add_distractors(self, used: set[str], n: int) -> None:
        pool = [s for s in DISTRACTOR_STOCKS if s not in used]
        self.rng.shuffle(pool)
        for sp in pool[:n]:
            self.add_stock(sp, DISTRACTOR_STOCKS[sp])

    def as_cfg(self) -> dict[str, Any]:
        ordered = {k: self.slots[k] for k in sorted(self.slots, key=int)}
        return {"slots": ordered}


def _pipettes(rng: np.random.Generator, models: tuple[str, str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    mounts = ["left", "right"]
    if rng.random() < 0.5:
        mounts.reverse()
    racks = list(TIPRACK_SLOTS)
    rng.shuffle(racks)
    pipettes = {mounts[0]: models[0], mounts[1]: models[1]}
    tipracks = {mounts[0]: [racks[0]], mounts[1]: [racks[1]]}
    return dict(sorted(pipettes.items())), dict(sorted(tipracks.items()))


def _line_wells(rng: np.random.Generator, slot: str, labware: str, n: int, orientation: str) -> list[str]:
    spec = get_labware(labware)
    if orientation == "col":
        col = int(rng.integers(1, spec.cols + 1))
        r0 = int(rng.integers(0, spec.rows - n + 1))
        return [f"{slot}:{chr(ord('A') + r0 + i)}{col}" for i in range(n)]
    row = int(rng.integers(0, spec.rows))
    c0 = int(rng.integers(1, spec.cols - n + 2))
    return [f"{slot}:{chr(ord('A') + row)}{c0 + i}" for i in range(n)]


def _block_wells(rng: np.random.Generator, slot: str, labware: str, n: int) -> list[str]:
    spec = get_labware(labware)
    n_cols = math.ceil(n / spec.rows)
    c0 = int(rng.integers(1, spec.cols - n_cols + 2))
    names = [f"{chr(ord('A') + r)}{c0 + c}" for c in range(n_cols) for r in range(spec.rows)]
    return [f"{slot}:{w}" for w in names[:n]]


# --------------------------------------------------------------------------- intents


def _sample_serial(rng: np.random.Generator, ood_axis: str | None) -> tuple[dict[str, Any], _Deck, str]:
    labware_shift = ood_axis == "labware"
    plate = PLATE384 if labware_shift else PLATE96
    spec = get_labware(plate)
    n_lo, n_hi = (11, 12) if ood_axis == "long_dilution" else (4, 10)
    for _ in range(200):
        species = _pick(rng, list(STOCK_CHOICES_MM))
        c_stock = float(_pick(rng, STOCK_CHOICES_MM[species]))
        top = c_stock / float(_pick(rng, (1.0, 2.0, 2.5, 4.0, 5.0, 10.0)))
        fold = int(_pick(rng, (2, 3, 5, 10)))
        n = int(rng.integers(n_lo, n_hi + 1))
        vols = (40.0, 50.0, 60.0, 80.0) if labware_shift else (100.0, 120.0, 150.0, 180.0, 200.0)
        vols = [v for v in vols if v + v / (fold - 1) <= 0.95 * spec.max_vol_ul]
        if not vols:
            continue
        vol = float(_pick(rng, vols))
        a = vol / (fold - 1)
        s1 = top * (vol + a) / c_stock
        d1 = vol + a - s1
        if a < MIN_COMPONENT_UL or s1 < MIN_COMPONENT_UL or not (d1 < 1e-9 or d1 >= MIN_COMPONENT_UL):
            continue
        orientation = "col" if n <= spec.rows and rng.random() < 0.4 else "row"
        deck = _Deck(rng, labware_shift, stock_tubes=rng.random() < 0.3)
        stock = deck.add_stock(species, c_stock)
        slot = deck.add_destination(plate)
        deck.add_distractors({species}, int(rng.integers(0, 3)))
        intent = {
            "family": "serial_dilution",
            "species": species,
            "stock": stock,
            "diluent": deck.water_ref,
            "top_conc_mM": top,
            "fold": fold,
            "n_points": n,
            "final_vol_ul": vol,
            "wells": _line_wells(rng, slot, plate, n, orientation),
        }
        return intent, deck, "p20_single/p300_single"
    raise RuntimeError("could not sample a serial dilution")


_CURVE_PATTERNS = (
    (1, 2, 4, 8),
    (1, 2, 3, 4, 5),
    (1, 2, 4, 6, 8, 10),
    (1, 2, 5, 10, 20),
    (2, 3, 4, 5, 6, 7),
    (1, 3, 10, 30),
    (1, 2, 4, 8, 16),
    (1, 1.5, 2, 2.5, 3),
)
_CURVE_UNITS_UM = (0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0)
_CURVE_STOCKS_MM = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0)


def _sample_curve(rng: np.random.Generator, ood_axis: str | None) -> tuple[dict[str, Any], _Deck, str]:
    labware_shift = ood_axis == "labware"
    plate = PLATE384 if labware_shift else PLATE96
    spec = get_labware(plate)
    for _ in range(200):
        species = _pick(rng, list(DYES))
        lam = DYES[species]
        vol = float(_pick(rng, (50.0, 60.0, 80.0) if labware_shift else (100.0, 150.0, 200.0, 250.0)))
        path_cm = vol / spec.well_area_mm2 / 10.0
        eps = physchem.band_absorptivity(physchem.DYE_PARAMS[species]["bands"], lam)
        cap_uM = MAX_TARGET_ABS / (eps * path_cm) * 1e6
        pattern = _pick(rng, _CURVE_PATTERNS)
        units = [u for u in _CURVE_UNITS_UM if 0.3 * cap_uM <= u * max(pattern) <= cap_uM]
        if not units:
            continue
        unit = float(_pick(rng, units))
        concs_mM = [unit * m / 1000.0 for m in pattern]
        stocks = [c for c in _CURVE_STOCKS_MM if 1.05 * max(concs_mM) <= c <= min(concs_mM) * vol / MIN_COMPONENT_UL]
        if not stocks:
            continue
        c_stock = float(_pick(rng, stocks))
        reps = int(rng.integers(1, 4))
        n_blanks = int(rng.integers(1, 4))
        total = n_blanks + reps * len(concs_mM)
        if total > 24:
            continue
        deck = _Deck(rng, labware_shift, stock_tubes=rng.random() < 0.3)
        stock = deck.add_stock(species, c_stock)
        slot = deck.add_destination(plate)
        deck.add_distractors({species}, int(rng.integers(0, 3)))
        if total <= spec.cols and rng.random() < 0.4:
            wells = _line_wells(rng, slot, plate, total, "row")
        else:
            wells = _block_wells(rng, slot, plate, total)
        intent = {
            "family": "standard_curve",
            "species": species,
            "stock": stock,
            "diluent": deck.water_ref,
            "concs_mM": concs_mM,
            "replicates": reps,
            "n_blanks": n_blanks,
            "blank_position": "first" if rng.random() < 0.7 else "last",
            "standard_order": "ascending" if rng.random() < 0.7 else "descending",
            "final_vol_ul": vol,
            "wavelength_nm": lam,
            "wells": wells,
        }
        return intent, deck, "p20_single/p300_single"
    raise RuntimeError("could not sample a standard curve")


_IONIC_CHOICES_M = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
_PH_STEPS = (0.1, 0.2, 0.25, 0.3, 0.5)


def _sample_buffer(rng: np.random.Generator, ood_axis: str | None, force_plate96: bool = False):
    labware_shift = ood_axis == "labware"
    for _ in range(400):
        system = _pick(rng, ("phosphate", "acetate", "citrate"))
        bp = physchem.BUFFER_PARAMS[system]
        c_acid = float(_pick(rng, (200.0, 250.0, 500.0)))
        c_base = float(_pick(rng, (200.0, 250.0, 500.0)))
        c_salt = float(_pick(rng, (1000.0, 2000.0)))
        total = float(_pick(rng, (10.0, 20.0, 25.0, 50.0)))
        if labware_shift:
            dest, vol, models = PLATE384, float(_pick(rng, (60.0, 80.0, 100.0))), "p20_single/p300_single"
        elif not force_plate96 and rng.random() < 0.25:
            dest, vol, models = TUBES, float(_pick(rng, (1000.0, 1200.0))), "p20_single/p1000_single"
        else:
            dest, vol, models = PLATE96, float(_pick(rng, (200.0, 250.0, 300.0))), "p20_single/p300_single"
        ionic = float(_pick(rng, _IONIC_CHOICES_M))
        pka = physchem.apparent_pka(bp["pka0"], ionic, bp["z_acid"], bp["z_base"])
        k = int(rng.integers(2, 7))
        step = float(_pick(rng, _PH_STEPS))
        start = round(pka + rng.uniform(-0.9, 0.3), 1)
        phs = [round(start + i * step, 2) for i in range(k)]
        if phs[0] < pka - 1.0 or phs[-1] > pka + 1.0:
            continue
        ok = True
        for ph in phs:
            comp = buffer_composition(system, ph, total, ionic)
            parts = [comp[bp["acid"]] * vol / c_acid, comp[bp["base"]] * vol / c_base, comp["NaCl"] * vol / c_salt]
            if min(parts) < MIN_COMPONENT_UL or vol - sum(parts) < MIN_COMPONENT_UL:
                ok = False
                break
        if not ok:
            continue
        spec = get_labware(dest)
        deck = _Deck(rng, labware_shift, stock_tubes=False)
        acid_ref = deck.add_stock(bp["acid"], c_acid)
        base_ref = deck.add_stock(bp["base"], c_base)
        salt_ref = deck.add_stock("NaCl", c_salt)
        slot = deck.add_destination(dest)
        deck.add_distractors({bp["acid"], bp["base"], "NaCl"}, int(rng.integers(0, 2)))
        orientation = "col" if k <= spec.rows and rng.random() < 0.4 else "row"
        intent = {
            "family": "buffer",
            "system": system,
            "acid_stock": acid_ref,
            "base_stock": base_ref,
            "salt_stock": salt_ref,
            "water": deck.water_ref,
            "total_mM": total,
            "ionic_M": ionic,
            "final_vol_ul": vol,
            "ph_values": phs,
            "wells": _line_wells(rng, slot, dest, k, orientation),
        }
        return intent, deck, models
    raise RuntimeError("could not sample a buffer")


_SAMPLERS = {"serial_dilution": _sample_serial, "standard_curve": _sample_curve, "buffer": _sample_buffer}


def sample_intent(
    rng: np.random.Generator, family: str, ood_axis: str | None = None, **kwargs: Any
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, list[str]]]:
    """Sample ``(intent, deck_cfg, pipettes_cfg, tipracks_cfg)`` for ``family``."""
    intent, deck, models = _SAMPLERS[family](rng, ood_axis, **kwargs)
    pipettes, tipracks = _pipettes(rng, tuple(models.split("/")))
    return intent, deck.as_cfg(), pipettes, tipracks


# --------------------------------------------------------------------------- targets


def compute_targets(intent: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-well targets computed from the intent alone (no compiler, no simulator)."""
    fam = intent["family"]
    vol = float(intent["final_vol_ul"])
    out: dict[str, dict[str, Any]] = {}
    if fam == "serial_dilution":
        for i, well in enumerate(intent["wells"]):
            c = float(intent["top_conc_mM"]) / float(intent["fold"]) ** i
            out[well] = {"vol_ul": vol, "species": {intent["species"]: c}}
    elif fam == "standard_curve":
        read = {"kind": "abs", "wavelength_nm": float(intent["wavelength_nm"])}
        for well, c in curve_layout(intent):
            out[well] = {"vol_ul": vol, "species": {intent["species"]: c} if c > 0 else {}, "read": dict(read)}
    elif fam == "buffer":
        bp = physchem.BUFFER_PARAMS[intent["system"]]
        for well, ph in zip(intent["wells"], intent["ph_values"], strict=True):
            out[well] = {
                "vol_ul": vol,
                "buffer": {
                    "acid": bp["acid"],
                    "base": bp["base"],
                    "total_mM": float(intent["total_mM"]),
                    "ph": float(ph),
                    "ionic_M": float(intent["ionic_M"]),
                },
                "intended": sorted({bp["acid"], bp["base"], "NaCl"}),
            }
    else:
        raise ValueError(f"unknown family {fam!r}")
    return out


def latent_tuple(intent: Mapping[str, Any], deck: Mapping[str, Any]) -> list[Any]:
    fam = intent["family"]
    dest = deck["slots"][intent["wells"][0].split(":")[0]]["labware"]
    if fam == "serial_dilution":
        vals = [intent["species"], intent["fold"], intent["n_points"], intent["top_conc_mM"], intent["final_vol_ul"]]
    elif fam == "standard_curve":
        vals = [intent["species"], intent["replicates"], intent["n_blanks"], *intent["concs_mM"], intent["final_vol_ul"]]
    else:
        vals = [intent["system"], intent["total_mM"], intent["ionic_M"], *intent["ph_values"], intent["final_vol_ul"]]
    vals = [_sig3(v) if isinstance(v, float) else v for v in vals]
    return [fam, dest, len(intent["wells"]), *vals]


def scenario_signature(skill: str, latent: list[Any], wells: list[str]) -> str:
    payload = json.dumps([skill, latent, wells], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


# --------------------------------------------------------------------------- item


def _ood_axis(rng: np.random.Generator, family: str) -> str:
    axes = ["nl_only", "labware", "long_dilution"] if family == "serial_dilution" else ["nl_only", "labware"]
    return _pick(rng, axes)


def generate_skill1_item(seed: int, split: str) -> dict[str, Any]:
    """Generate one deterministic Skill 1 item for ``split``.

    The returned ``oracle_output`` has been executed in ``liquid_sim`` and
    passes strict verification against ``targets`` under ``input.limits``.
    """
    from .verifier import verify_skill1

    eff = effective_seed(seed, split)
    rng = make_rng(SKILL_TAG, eff)
    ood = split == "test_ood"
    for _attempt in range(50):
        family = _pick(rng, TASK_FAMILIES)
        axis = _ood_axis(rng, family) if ood else None
        intent, deck, pipettes, tipracks = sample_intent(rng, family, axis)
        template = _pick(rng, nl_grammar.families_for(family, held_out=ood))
        goal = nl_grammar.render_goal(template, intent, deck, rng)
        assert_benign_text(goal)
        inp: dict[str, Any] = {"goal": goal, "deck": deck, "pipettes": pipettes, "tipracks": tipracks, "limits": {}}
        try:
            oracle = compile_intent(intent, inp)
        except CompileError:
            continue
        run = simulate_actions(deck, pipettes, tipracks, None, oracle["actions"])
        if run.n_hard_violations:
            continue
        eps = [
            get_pipette(run.state.pipettes[r["pipette"]].model).error_frac(r["vol_requested"])
            for r in run.trace
            if r["op"] == "aspirate"
        ]
        targets = {
            "wells": compute_targets(intent),
            "oracle_tips": run.tips_used,
            "oracle_time_s": round(run.clock_s, 3),
            "oracle_eps_mean": float(np.mean(eps)) if eps else 0.0,
            "setpoint_c": 25.0,
        }
        inp["limits"] = {
            "time_s": float(math.ceil(run.clock_s * rng.uniform(1.25, 1.6) / 10.0) * 10),
            "max_tips": int(run.tips_used + rng.integers(2, 7)),
        }
        latent = latent_tuple(intent, deck)
        item = {
            "id": f"s1-{split}-{eff}",
            "skill": "protocol",
            "split": split,
            "seed": eff,
            "task_family": family,
            "template_family": template,
            "ood_axis": axis,
            "scenario_signature": scenario_signature("protocol", latent, intent["wells"]),
            "latent_tuple": latent,
            "input": inp,
            "gold_intent": intent,
            "targets": targets,
            "oracle_output": oracle,
        }
        check = verify_skill1(item, oracle)
        if check["strict_pass"] and check["total"] >= 0.99:
            return item
    raise RuntimeError(f"could not generate a verified Skill 1 item for seed {seed} ({split})")
