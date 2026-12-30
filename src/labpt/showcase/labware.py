"""Pipette and labware specifications for the showcase simulator.

Volume ranges, flow rates, and grid geometry are vendored from the auto-lab
Opentrons catalog (gen2 pipettes), so this package does not depend on
``autolab``. Dead volumes, well areas, and the accuracy-model coefficients are
showcase modeling choices documented next to each table.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class PipetteSpec:
    """Single-channel pipette with a deterministic systematic accuracy model.

    The relative delivery error for a stroke of ``v`` uL is
    ``eps(v) = eps0 + k_err * max_ul / v``, so small volumes on a large
    pipette are legal but inaccurate.
    """

    name: str
    min_ul: float
    max_ul: float
    flow_rate_ul_s: float
    overhead_s: float
    eps0: float
    k_err: float
    max_tip_ul: float
    tiprack: str
    orifice_radius_mm: float

    def error_frac(self, vol_ul: float) -> float:
        """Relative systematic error ``eps(v)`` for a stroke of ``vol_ul``."""
        if not math.isfinite(vol_ul) or vol_ul <= 0.0:
            raise ValueError(f"stroke volume must be positive and finite, got {vol_ul!r}")
        return self.eps0 + self.k_err * self.max_ul / vol_ul

    @property
    def effective_max_ul(self) -> float:
        return min(self.max_ul, self.max_tip_ul)


@dataclass(frozen=True)
class LabwareSpec:
    """Rectangular-grid labware. Tipracks use ``max_vol_ul`` as the tip capacity."""

    name: str
    rows: int
    cols: int
    max_vol_ul: float
    dead_vol_ul: float
    well_area_mm2: float
    is_tiprack: bool = False
    load_name: str = ""

    @property
    def n_wells(self) -> int:
        return self.rows * self.cols


PIPETTES: Mapping[str, PipetteSpec] = MappingProxyType(
    {
        "p20_single": PipetteSpec(
            name="p20_single",
            min_ul=1.0,
            max_ul=20.0,
            flow_rate_ul_s=7.56,
            overhead_s=2.0,
            eps0=0.002,
            k_err=0.0025,
            max_tip_ul=20.0,
            tiprack="tiprack_20ul",
            orifice_radius_mm=0.20,
        ),
        "p300_single": PipetteSpec(
            name="p300_single",
            min_ul=20.0,
            max_ul=300.0,
            flow_rate_ul_s=92.86,
            overhead_s=2.0,
            eps0=0.002,
            k_err=0.003,
            max_tip_ul=300.0,
            tiprack="tiprack_300ul",
            orifice_radius_mm=0.30,
        ),
        "p1000_single": PipetteSpec(
            name="p1000_single",
            min_ul=100.0,
            max_ul=1000.0,
            flow_rate_ul_s=274.7,
            overhead_s=2.5,
            eps0=0.002,
            k_err=0.004,
            max_tip_ul=1000.0,
            tiprack="tiprack_1000ul",
            orifice_radius_mm=0.40,
        ),
    }
)

_PIPETTE_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "p20_single_gen2": "p20_single",
        "p300_single_gen2": "p300_single",
        "p1000_single_gen2": "p1000_single",
    }
)

# Well areas: 96-well flat bottom 6.86 mm diameter; 384-well 3.63 mm square;
# 12-channel reservoir trough 8.2 x 71.2 mm; 1-well reservoir 107 x 71 mm;
# 1.5 mL snap-cap tube approximated as an 8.7 mm diameter cylinder.
LABWARE: Mapping[str, LabwareSpec] = MappingProxyType(
    {
        "nest_12_reservoir_15ml": LabwareSpec(
            "nest_12_reservoir_15ml", 1, 12, 15000.0, 300.0, 583.84, load_name="nest_12_reservoir_15ml"
        ),
        "nest_1_reservoir_195ml": LabwareSpec(
            "nest_1_reservoir_195ml", 1, 1, 195000.0, 10000.0, 7597.0, load_name="nest_1_reservoir_195ml"
        ),
        "corning_96_wellplate_360ul": LabwareSpec(
            "corning_96_wellplate_360ul", 8, 12, 360.0, 5.0, 36.96, load_name="corning_96_wellplate_360ul_flat"
        ),
        "corning_384_wellplate_112ul": LabwareSpec(
            "corning_384_wellplate_112ul", 16, 24, 112.0, 3.0, 13.18, load_name="corning_384_wellplate_112ul_flat"
        ),
        "opentrons_24_tuberack_1500ul": LabwareSpec(
            "opentrons_24_tuberack_1500ul",
            4,
            6,
            1500.0,
            20.0,
            59.45,
            load_name="opentrons_24_tuberack_nest_1.5ml_snapcap",
        ),
        "tiprack_20ul": LabwareSpec(
            "tiprack_20ul", 8, 12, 20.0, 0.0, 0.0, is_tiprack=True, load_name="opentrons_96_tiprack_20ul"
        ),
        "tiprack_300ul": LabwareSpec(
            "tiprack_300ul", 8, 12, 300.0, 0.0, 0.0, is_tiprack=True, load_name="opentrons_96_tiprack_300ul"
        ),
        "tiprack_1000ul": LabwareSpec(
            "tiprack_1000ul", 8, 12, 1000.0, 0.0, 0.0, is_tiprack=True, load_name="opentrons_96_tiprack_1000ul"
        ),
    }
)

_LABWARE_ALIASES: Mapping[str, str] = MappingProxyType(
    {spec.load_name: key for key, spec in LABWARE.items() if spec.load_name and spec.load_name != key}
)


def get_pipette(name: str) -> PipetteSpec:
    """Resolve a pipette model name (short or Opentrons gen2 form) or raise ``KeyError``."""
    key = _PIPETTE_ALIASES.get(name, name)
    if key not in PIPETTES:
        raise KeyError(f"unknown pipette model {name!r}")
    return PIPETTES[key]


def get_labware(name: str) -> LabwareSpec:
    """Resolve a labware name (short or Opentrons load name) or raise ``KeyError``."""
    key = _LABWARE_ALIASES.get(name, name)
    if key not in LABWARE:
        raise KeyError(f"unknown labware {name!r}")
    return LABWARE[key]


def row_label(row: int) -> str:
    if not 0 <= row < 26:
        raise ValueError(f"row index out of range: {row}")
    return chr(ord("A") + row)


def list_wells(spec: LabwareSpec) -> list[str]:
    """Well names in Opentrons order (column-major: A1, B1, ..., A2, ...)."""
    return [f"{row_label(r)}{c + 1}" for c in range(spec.cols) for r in range(spec.rows)]


def well_exists(spec: LabwareSpec, well: str) -> bool:
    m = _WELL_RE.fullmatch(well)
    if m is None:
        return False
    row = ord(m.group(1).upper()) - ord("A")
    col = int(m.group(2))
    return 0 <= row < spec.rows and 1 <= col <= spec.cols


_SLOT_RE = re.compile(r"(?:slot)?\s*(\d{1,2})", re.IGNORECASE)
_WELL_RE = re.compile(r"([A-Za-z])0*(\d{1,2})")


def normalize_slot(slot: str | int) -> str:
    """Normalize ``"slot4"``, ``"4"``, or ``4`` to ``"4"``."""
    if isinstance(slot, bool):
        raise ValueError("slot must be a string or integer")
    if isinstance(slot, int):
        text = str(slot)
    elif isinstance(slot, str):
        text = slot.strip()
    else:
        raise ValueError(f"slot must be a string or integer, got {type(slot).__name__}")
    m = _SLOT_RE.fullmatch(text)
    if m is None or int(m.group(1)) < 1:
        raise ValueError(f"malformed slot {slot!r}")
    return str(int(m.group(1)))


def parse_well_ref(ref: str) -> tuple[str, str]:
    """Parse ``"slot:well"`` into ``(slot, well)``, e.g. ``"2:a01" -> ("2", "A1")``."""
    if not isinstance(ref, str):
        raise ValueError(f"well reference must be a string, got {type(ref).__name__}")
    parts = ref.split(":")
    if len(parts) != 2:
        raise ValueError(f"well reference must look like 'slot:well', got {ref!r}")
    slot = normalize_slot(parts[0])
    m = _WELL_RE.fullmatch(parts[1].strip())
    if m is None:
        raise ValueError(f"malformed well name in {ref!r}")
    return slot, f"{m.group(1).upper()}{int(m.group(2))}"


def format_well_ref(slot: str, well: str) -> str:
    return f"{slot}:{well}"


def well_path_length_cm(spec: LabwareSpec, vol_ul: float) -> float:
    """Vertical optical path length (cm) of ``vol_ul`` in a flat-bottom well of ``spec``."""
    if spec.well_area_mm2 <= 0.0:
        raise ValueError(f"labware {spec.name!r} has no optical well geometry")
    if not math.isfinite(vol_ul) or vol_ul < 0.0:
        raise ValueError(f"volume must be finite and non-negative, got {vol_ul!r}")
    return vol_ul / spec.well_area_mm2 / 10.0


def liquid_height_mm(spec: LabwareSpec, vol_ul: float) -> float:
    """Liquid height (mm) for ``vol_ul`` in a well of ``spec`` (1 uL = 1 mm^3)."""
    return 10.0 * well_path_length_cm(spec, vol_ul)


def delivered_volume_ul(
    pipette: PipetteSpec,
    requested_ul: float,
    cal_factor: float = 1.0,
    clog_factor: float = 1.0,
) -> float:
    """Deterministic delivered volume ``v * (1 + eps(v)) * cal_factor * clog_factor``."""
    if not math.isfinite(requested_ul) or requested_ul < 0.0:
        raise ValueError(f"requested volume must be finite and non-negative, got {requested_ul!r}")
    for label, f in (("cal_factor", cal_factor), ("clog_factor", clog_factor)):
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"{label} must be finite and non-negative, got {f!r}")
    if requested_ul == 0.0:
        return 0.0
    return requested_ul * (1.0 + pipette.error_frac(requested_ul)) * cal_factor * clog_factor


def split_volume(volume_ul: float, cap_ul: float) -> list[float]:
    """Split a transfer into strokes the way Opentrons does.

    Take full ``cap_ul`` strokes while more than two full strokes remain, then
    split the remainder in half when it still exceeds ``cap_ul``. This never
    leaves a tiny trailing stroke below the pipette minimum.
    """
    if not math.isfinite(cap_ul) or cap_ul <= 0.0:
        raise ValueError(f"stroke capacity must be positive and finite, got {cap_ul!r}")
    if not math.isfinite(volume_ul) or volume_ul <= 0.0:
        raise ValueError(f"volume must be positive and finite, got {volume_ul!r}")
    rem = float(volume_ul)
    parts: list[float] = []
    while rem > 2.0 * cap_ul:
        parts.append(cap_ul)
        rem -= cap_ul
    if rem > cap_ul:
        rem /= 2.0
        parts.append(rem)
    parts.append(rem)
    return parts
