"""Analytic gold-intent compiler for Skill 1 (C1V1 and Henderson-Hasselbalch).

The compiler never runs the simulator. Volumes come from C1V1 mass balances
and buffer compositions from Henderson-Hasselbalch with a Davies activity
correction. Each stroke inverts the published pipette accuracy model,

    delivered(v) = cal * (v * (1 + eps0) + k_err * max_ul),

so the requested nominal volume delivers the planned volume exactly. The same
compiler serves the oracle (gold intent) and the heuristic (parsed intent).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .. import physchem
from ..labware import PipetteSpec, get_labware, get_pipette, parse_well_ref

VOL_DECIMALS = 3
MAX_STROKES = 24
MIX_REPS = 3
MIN_COMPONENT_UL = 1e-6
FAMILIES = ("serial_dilution", "standard_curve", "buffer")


class CompileError(ValueError):
    """Raised when an intent cannot be compiled into a legal protocol."""


# --------------------------------------------------------------------------- strokes


def pipette_models(pipettes_cfg: Mapping[str, Any]) -> dict[str, str]:
    """Normalize ``{"left": "p20_single", "right": {"model": ...}}`` to ``mount -> model``."""
    out: dict[str, str] = {}
    for mount, cfg in pipettes_cfg.items():
        out[mount] = cfg["model"] if isinstance(cfg, Mapping) else str(cfg)
    return out


def nominal_for_delivery(spec: PipetteSpec, target_ul: float, cal: float = 1.0) -> float:
    """Nominal stroke volume whose delivered volume equals ``target_ul``."""
    return (target_ul / cal - spec.k_err * spec.max_ul) / (1.0 + spec.eps0)


def plan_strokes(
    target_ul: float,
    pipettes: Mapping[str, str],
    cal: Mapping[str, float] | None = None,
    max_strokes: int = MAX_STROKES,
) -> tuple[str, list[float]] | None:
    """Return ``(mount, nominal strokes)`` that deliver ``target_ul`` exactly, or ``None``.

    Prefers the fewest strokes, then the smallest systematic error.
    """
    if not math.isfinite(target_ul) or target_ul <= 0.0:
        return None
    best: tuple[tuple[int, float, str], str, list[float]] | None = None
    for mount in sorted(pipettes):
        spec = get_pipette(pipettes[mount])
        c = 1.0 if cal is None else float(cal.get(mount, 1.0))
        for n in range(1, max_strokes + 1):
            v = round(nominal_for_delivery(spec, target_ul / n, c), VOL_DECIMALS)
            if v > spec.effective_max_ul:
                continue
            if v < spec.min_ul:
                break
            key = (n, spec.error_frac(v), mount)
            if best is None or key < best[0]:
                best = (key, mount, [v] * n)
            break
    if best is None:
        return None
    return best[1], best[2]


def mix_volume(spec: PipetteSpec, well_vol_ul: float, dead_vol_ul: float) -> float | None:
    """A legal mixing volume for ``well_vol_ul`` of liquid, or ``None`` if mixing is impossible."""
    v = min(spec.effective_max_ul, 0.5 * well_vol_ul, well_vol_ul - dead_vol_ul - 1.0)
    if v < spec.min_ul:
        return None
    return round(v, 1)


def transfer_group(
    src: str,
    items: Sequence[tuple[str, float]],
    pipettes: Mapping[str, str],
    new_tip: str,
    cal: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """One ``transfer`` macro per mount delivering ``items[i][1]`` uL from ``src`` to ``items[i][0]``."""
    by_mount: dict[str, tuple[list[str], list[float]]] = {}
    for dst, target in items:
        if target <= MIN_COMPONENT_UL:
            continue
        plan = plan_strokes(target, pipettes, cal)
        if plan is None:
            raise CompileError(f"no pipette can deliver {target:.4f} uL")
        mount, strokes = plan
        dsts, vols = by_mount.setdefault(mount, ([], []))
        dsts.extend([dst] * len(strokes))
        vols.extend(strokes)
    return [
        {"op": "transfer", "pipette": m, "src": src, "dst": by_mount[m][0], "vol": by_mount[m][1], "new_tip": new_tip}
        for m in sorted(by_mount)
    ]


# --------------------------------------------------------------------------- deck lookups


def stock_conc_mM(deck: Mapping[str, Any], ref: str, species: str) -> float:
    """Labeled concentration (mM) of ``species`` in the stock well ``ref`` of ``deck``."""
    slot, well = parse_well_ref(ref)
    slot_cfg = deck["slots"].get(slot)
    if slot_cfg is None:
        raise CompileError(f"no labware in slot {slot}")
    for raw_well, wcfg in slot_cfg.get("contents", {}).items():
        if parse_well_ref(f"{slot}:{raw_well}")[1] == well:
            conc = physchem.composition_to_mM(dict(wcfg.get("species", {})), wcfg.get("unit", "mM"))
            c = conc.get(species, 0.0)
            if c <= 0.0:
                raise CompileError(f"stock {ref} holds no {species}")
            return c
    raise CompileError(f"{ref} is not a stock well")


def labware_of(deck: Mapping[str, Any], ref: str):
    slot, _ = parse_well_ref(ref)
    return get_labware(deck["slots"][slot]["labware"])


# --------------------------------------------------------------------------- layouts


def curve_layout(intent: Mapping[str, Any]) -> list[tuple[str, float]]:
    """``(well, conc_mM)`` in fill order: blanks first or last, standards ascending or descending."""
    concs = sorted(float(c) for c in intent["concs_mM"])
    if intent.get("standard_order", "ascending") == "descending":
        concs = concs[::-1]
    reps = int(intent["replicates"])
    standards = [c for c in concs for _ in range(reps)]
    blanks = [0.0] * int(intent["n_blanks"])
    values = blanks + standards if intent.get("blank_position", "first") == "first" else standards + blanks
    wells = list(intent["wells"])
    if len(wells) != len(values):
        raise CompileError(f"layout needs {len(values)} wells, intent gives {len(wells)}")
    return list(zip(wells, values, strict=True))


def buffer_composition(system: str, ph: float, total_mM: float, ionic_M: float) -> dict[str, float]:
    """Acid, base, and NaCl concentrations (mM) reaching ``ph`` at total ``total_mM`` and ionic strength ``ionic_M``."""
    bp = physchem.BUFFER_PARAMS[system]
    ratio = physchem.hh_ratio_for_target_ph(ph, bp["pka0"], ionic_M, bp["z_acid"], bp["z_base"])
    acid = total_mM / (1.0 + ratio)
    base = total_mM - acid
    f = physchem.IONIC_STRENGTH_FACTOR
    ionic_buffer_mM = f[bp["acid"]] * acid + f[bp["base"]] * base
    nacl = (ionic_M * 1e3 - ionic_buffer_mM) / f["NaCl"]
    return {bp["acid"]: acid, bp["base"]: base, "NaCl": nacl}


# --------------------------------------------------------------------------- compilers


def _compile_serial(intent: Mapping[str, Any], inp: Mapping[str, Any], pip: dict[str, str]) -> list[dict[str, Any]]:
    deck = inp["deck"]
    species = intent["species"]
    c_stock = stock_conc_mM(deck, intent["stock"], species)
    fold = float(intent["fold"])
    n = int(intent["n_points"])
    vol = float(intent["final_vol_ul"])
    wells = list(intent["wells"])
    if fold <= 1.0 or n < 2 or len(wells) != n or vol <= 0.0:
        raise CompileError("serial dilution needs fold > 1, n >= 2 points, and one well per point")
    a = vol / (fold - 1.0)
    s1 = float(intent["top_conc_mM"]) * (vol + a) / c_stock
    if s1 > vol + a + 1e-9:
        raise CompileError("top concentration exceeds the stock concentration")
    d1 = vol + a - s1
    actions: list[dict[str, Any]] = []
    water_items = ([(wells[0], d1)] if d1 > MIN_COMPONENT_UL else []) + [(w, vol) for w in wells[1:]]
    actions += transfer_group(intent["diluent"], water_items, pip, "once")
    actions += transfer_group(intent["stock"], [(wells[0], s1)], pip, "once")

    plan = plan_strokes(a, pip)
    if plan is None:
        raise CompileError(f"no pipette can move the {a:.3f} uL serial aliquot")
    mount, strokes = plan
    spec = get_pipette(pip[mount])
    dead = labware_of(deck, wells[0]).dead_vol_ul
    mix_v = mix_volume(spec, vol + a, dead)
    chain: list[dict[str, Any]] = [{"op": "pick_up_tip", "pipette": mount}]
    if mix_v is not None:
        chain.append({"op": "mix", "pipette": mount, "well": wells[0], "vol": mix_v, "reps": MIX_REPS})
    for src, dst in zip(wells[:-1], wells[1:], strict=True):
        for v in strokes:
            chain.append({"op": "aspirate", "pipette": mount, "src": src, "vol": v})
            chain.append({"op": "dispense", "pipette": mount, "dst": dst, "vol": v})
        if mix_v is not None:
            chain.append({"op": "mix", "pipette": mount, "well": dst, "vol": mix_v, "reps": MIX_REPS})
    for i, v in enumerate(strokes):
        if i > 0:
            chain.append({"op": "pick_up_tip", "pipette": mount})
        chain.append({"op": "aspirate", "pipette": mount, "src": wells[-1], "vol": v})
        chain.append({"op": "drop_tip", "pipette": mount})
    return actions + chain


def _compile_curve(intent: Mapping[str, Any], inp: Mapping[str, Any], pip: dict[str, str]) -> list[dict[str, Any]]:
    deck = inp["deck"]
    c_stock = stock_conc_mM(deck, intent["stock"], intent["species"])
    vol = float(intent["final_vol_ul"])
    layout = curve_layout(intent)
    water_items: list[tuple[str, float]] = []
    stock_items: list[tuple[str, float]] = []
    for well, c in layout:
        s = c * vol / c_stock
        if s > vol + 1e-9:
            raise CompileError("standard exceeds the stock concentration")
        water_items.append((well, vol - s))
        stock_items.append((well, s))
    actions = transfer_group(intent["diluent"], water_items, pip, "once")
    actions += transfer_group(intent["stock"], stock_items, pip, "once")
    lam = float(intent["wavelength_nm"])
    actions += [{"op": "read_abs", "well": w, "wavelength_nm": lam} for w, _ in layout]
    return actions


def _compile_buffer(intent: Mapping[str, Any], inp: Mapping[str, Any], pip: dict[str, str]) -> list[dict[str, Any]]:
    deck = inp["deck"]
    system = intent["system"]
    bp = physchem.BUFFER_PARAMS[system]
    vol = float(intent["final_vol_ul"])
    wells = list(intent["wells"])
    phs = [float(p) for p in intent["ph_values"]]
    if len(wells) != len(phs):
        raise CompileError("buffer intent needs one well per pH value")
    c_acid = stock_conc_mM(deck, intent["acid_stock"], bp["acid"])
    c_base = stock_conc_mM(deck, intent["base_stock"], bp["base"])
    salt_ref = intent.get("salt_stock")
    c_salt = stock_conc_mM(deck, salt_ref, "NaCl") if salt_ref else None
    parts: dict[str, list[tuple[str, float]]] = {"water": [], "acid": [], "base": [], "salt": []}
    for well, ph in zip(wells, phs, strict=True):
        comp = buffer_composition(system, ph, float(intent["total_mM"]), float(intent["ionic_M"]))
        v_acid = comp[bp["acid"]] * vol / c_acid
        v_base = comp[bp["base"]] * vol / c_base
        v_salt = 0.0
        if comp["NaCl"] < -1e-6:
            raise CompileError("target ionic strength is below the buffer's own ionic strength")
        if comp["NaCl"] > 1e-6:
            if c_salt is None:
                raise CompileError("an NaCl stock is needed to reach the ionic strength")
            v_salt = comp["NaCl"] * vol / c_salt
        v_water = vol - v_acid - v_base - v_salt
        if v_water < -1e-6:
            raise CompileError("stocks are too dilute for the requested buffer")
        parts["water"].append((well, v_water))
        parts["acid"].append((well, v_acid))
        parts["base"].append((well, v_base))
        parts["salt"].append((well, v_salt))
    # Water first with one tip; the first solute stock enters water-only wells and
    # may reuse its tip; later stocks touch foreign solutes and need fresh tips.
    actions = transfer_group(intent["water"], parts["water"], pip, "once")
    actions += transfer_group(intent["acid_stock"], parts["acid"], pip, "once")
    actions += transfer_group(intent["base_stock"], parts["base"], pip, "always")
    if salt_ref:
        actions += transfer_group(salt_ref, parts["salt"], pip, "always")
    return actions


_COMPILERS = {
    "serial_dilution": _compile_serial,
    "standard_curve": _compile_curve,
    "buffer": _compile_buffer,
}


def compile_intent(intent: Mapping[str, Any], inp: Mapping[str, Any]) -> dict[str, Any]:
    """Compile a structured intent into ``{"actions": [...]}`` for the deck in ``inp``.

    Raises :class:`CompileError` if the intent is incomplete or infeasible.
    """
    family = intent.get("family")
    if family not in _COMPILERS:
        raise CompileError(f"unknown task family {family!r}")
    try:
        actions = _COMPILERS[family](intent, inp, pipette_models(inp["pipettes"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        if isinstance(exc, CompileError):
            raise
        raise CompileError(f"cannot compile intent: {exc}") from exc
    return {"actions": actions}


def oracle_output(item: Mapping[str, Any]) -> dict[str, Any]:
    """Gold-intent compilation for a generated item."""
    return compile_intent(item["gold_intent"], item["input"])
