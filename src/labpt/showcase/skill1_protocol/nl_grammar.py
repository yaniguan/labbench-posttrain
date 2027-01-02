"""Deterministic combinatorial natural-language grammar for Skill 1 goals.

Each template family renders a structured intent into a goal sentence or
block. Families vary clause order, synonyms, unit forms (mM/uM/uM-with-mu,
mL/uL), well-range phrasing ("A1 through H1", "column 1", "row B, columns
2-9"), and how implicit quantities are stated (endpoints instead of point
counts, words instead of digits, pH ranges instead of lists). Sixteen
families are used for in-distribution splits and eight are held out for the
OOD split; the held-out families also use held-out well-range and unit
phrasings.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..labware import get_labware, parse_well_ref

_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
    9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}
_FOLD_FRACTION = {2: "half", 3: "one third", 4: "one quarter", 5: "one fifth", 10: "one tenth"}
_REP_WORDS = {1: "single wells", 2: "duplicate", 3: "triplicate"}
_REP_ADVERB = {1: "once", 2: "twice", 3: "three times"}

SPECIES_NAMES_ID: Mapping[str, Sequence[str]] = {
    "tartrazine": ("tartrazine", "tartrazine", "Yellow 5"),
    "brilliant_blue_fcf": ("brilliant blue FCF", "Brilliant Blue FCF", "Blue 1"),
    "NaCl": ("NaCl", "sodium chloride"),
    "sucrose": ("sucrose",),
}
SPECIES_NAMES_OOD: Mapping[str, Sequence[str]] = {
    "tartrazine": ("E102", "FD&C Yellow No. 5"),
    "brilliant_blue_fcf": ("E133", "FD&C Blue No. 1"),
    "NaCl": ("saline", "sodium chloride"),
    "sucrose": ("table sugar", "saccharose"),
}
SYSTEM_NAMES: Mapping[str, Sequence[str]] = {
    "phosphate": ("phosphate", "sodium phosphate"),
    "acetate": ("acetate", "sodium acetate"),
    "citrate": ("citrate", "sodium citrate"),
}
DILUENT_NAMES = ("water", "deionized water", "DI water")

DISTRACTORS_ID = (
    "Leave the plate on the deck when you are done.",
    "The stocks were prepared this morning.",
    "Label the plate before it leaves the robot.",
    "Room temperature today is about 22 C.",
    "Keep the reservoir lid off during the run.",
)
DISTRACTORS_OOD = (
    "Someone else will seal the plate afterwards.",
    "Last week we used 3 plates for the same job, so be economical.",
    "The bench log says the reservoir was cleaned at 9 am.",
    "Please don't worry about the barcode.",
)


def fmt_num(x: float) -> str:
    """Format with at most 4 significant digits and no exponent or trailing zeros."""
    x = float(x)
    if x == 0.0:
        return "0"
    x = float(f"{x:.4g}")
    return f"{x:.6f}".rstrip("0").rstrip(".")


def _join(items: Sequence[str], conj: str = "and") -> str:
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


class Fmt:
    """Formatting helpers bound to one RNG and one intent."""

    def __init__(self, rng: np.random.Generator, intent: Mapping[str, Any], deck: Mapping[str, Any], ood: bool):
        self.rng = rng
        self.it = intent
        self.deck = deck
        self.ood = ood
        self.slot = parse_well_ref(intent["wells"][0])[0]
        self.spec = get_labware(deck["slots"][self.slot]["labware"])

    # ------------------------------------------------------------ primitives
    def pick(self, options: Sequence[Any]) -> Any:
        return options[int(self.rng.integers(len(options)))]

    def coin(self, p: float = 0.5) -> bool:
        return bool(self.rng.random() < p)

    def word(self, n: int) -> str:
        return _WORDS.get(int(n), str(n))

    def conc(self, c_mM: float, styles: Sequence[str] | None = None) -> str:
        if styles is None:
            styles = ("millimolar", "micromolar", "uM", "mM") if self.ood else ("mM", "uM", "µM")
        style = self.pick(styles)
        milli = style in ("mM", "millimolar", "M")
        if milli and c_mM < 0.1:
            milli = False
        if not milli and c_mM >= 100.0:
            milli = True
        if milli:
            if style == "M" or (c_mM >= 1000.0 and self.coin(0.5)):
                return f"{fmt_num(c_mM / 1000.0)} M"
            return f"{fmt_num(c_mM)} {'millimolar' if style == 'millimolar' else 'mM'}"
        unit = {"uM": "uM", "µM": "µM", "micromolar": "micromolar"}.get(style, "µM")
        return f"{fmt_num(c_mM * 1000.0)} {unit}"

    def vol(self, v_ul: float) -> str:
        styles = ("microliters", "microlitres", "ul", "µl") if self.ood else ("µL", "uL", "mL")
        style = self.pick(styles)
        if style == "mL" and v_ul < 100.0:
            style = "µL"
        if style == "mL":
            return f"{fmt_num(v_ul / 1000.0)} mL"
        return f"{fmt_num(v_ul)} {style}"

    def species(self, sp: str) -> str:
        names = SPECIES_NAMES_OOD if self.ood and self.coin(0.6) else SPECIES_NAMES_ID
        return self.pick(names.get(sp, (sp,)))

    def diluent(self) -> str:
        return self.pick(DILUENT_NAMES)

    def system(self) -> str:
        return self.pick(SYSTEM_NAMES[self.it["system"]])

    def ph_list(self) -> str:
        return _join([fmt_num(p) for p in self.it["ph_values"]])

    # ------------------------------------------------------------ wells
    def _geometry(self) -> tuple[str, list[tuple[int, int]]]:
        cells = []
        for ref in self.it["wells"]:
            name = parse_well_ref(ref)[1]
            cells.append((ord(name[0]) - ord("A"), int(name[1:])))
        rows = {r for r, _ in cells}
        cols = {c for _, c in cells}
        if len(rows) == 1 and len(cells) > 1:
            return "row", cells
        if len(cols) == 1:
            return "col", cells
        return "block", cells

    def wells(self) -> str:
        kind, cells = self._geometry()
        first = parse_well_ref(self.it["wells"][0])[1]
        last = parse_well_ref(self.it["wells"][-1])[1]
        n = len(cells)
        r0, c0 = cells[0]
        rl, cl = cells[-1]
        row_letter = chr(ord("A") + r0)
        options: list[str] = []
        if self.ood and self.coin(0.7):
            direction = {"row": "to the right", "col": "down the column", "block": "down each column in turn"}[kind]
            options.append(f"starting at {first} and moving {direction} for {n} wells")
            options.append(f"{first.lower()}:{last.lower()}")
            if kind == "row":
                options.append(f"positions {c0} to {cl} of row {row_letter}")
            elif kind == "col":
                options.append(f"rows {row_letter} to {chr(ord('A') + rl)} of column {c0}")
            return self.pick(options)
        if kind == "block" and self.ood:
            return f"{first} through {last}, filling down each column in turn"
        if kind == "block":
            base = self.pick((f"{first} through {last}", f"wells {first} to {last}"))
            return base + self.pick((" (filling each column from top to bottom)", " (column by column, top to bottom)"))
        options += [f"{first} through {last}", f"{first}-{last}", f"wells {first} to {last}"]
        if kind == "col":
            if r0 == 0 and rl == self.spec.rows - 1:
                options += [f"column {c0}", f"column {c0}"]
            elif r0 == 0:
                options.append(f"the first {n} wells of column {c0}")
        if kind == "row":
            if c0 == 1 and cl == self.spec.cols:
                options += [f"row {row_letter}", f"row {row_letter}"]
            else:
                options.append(f"row {row_letter}, columns {c0}-{cl}")
            if c0 == 1:
                options.append(f"the first {n} wells of row {row_letter}")
        return self.pick(options)

    def plate(self) -> str:
        kind = "tube rack" if self.spec.rows * self.spec.cols == 24 else f"{self.spec.rows * self.spec.cols}-well plate"
        return self.pick((f"the plate in slot {self.slot}", f"slot {self.slot}", f"the {kind} in slot {self.slot}"))


# --------------------------------------------------------------------------- serial dilution


def _sd_parts(f: Fmt) -> dict[str, str]:
    it = f.it
    fold = int(it["fold"])
    n = int(it["n_points"])
    top = float(it["top_conc_mM"])
    return {
        "sp": f.species(it["species"]),
        "fold": str(fold),
        "n": str(n),
        "top": f.conc(top),
        "bottom": f.conc(top / fold ** (n - 1)),
        "V": f.vol(float(it["final_vol_ul"])),
        "wells": f.wells(),
        "plate": f.plate(),
        "dil": f.diluent(),
    }


def sd_classic(f: Fmt) -> str:
    p = _sd_parts(f)
    return (
        f"Prepare a {p['n']}-point, {p['fold']}-fold serial dilution of {p['sp']} in {p['wells']} of {p['plate']}, "
        f"starting from {p['top']}. Use {p['dil']} as the diluent and leave {p['V']} in every well."
    )


def sd_bullets(f: Fmt) -> str:
    p = _sd_parts(f)
    lines = [
        f"- analyte: {p['sp']}",
        f"- highest concentration: {p['top']}",
        f"- dilution factor: {p['fold']}",
        f"- number of points: {p['n']}",
        f"- final volume per well: {p['V']}",
        f"- destination: {p['wells']} ({p['plate']})",
        f"- diluent: {p['dil']}",
    ]
    head, body = lines[:2], lines[2:]
    f.rng.shuffle(body)
    return "Serial dilution request:\n" + "\n".join(head + body)


def sd_ratio(f: Fmt) -> str:
    p = _sd_parts(f)
    return (
        f"Using {p['dil']} as the diluent, titrate {p['sp']} 1:{p['fold']} across {p['wells']} ({p['plate']}). "
        f"The first well is {p['top']}, there are {p['n']} wells in total, and each well finishes at {p['V']}."
    )


def sd_endpoints(f: Fmt) -> str:
    p = _sd_parts(f)
    return (
        f"Make a {p['fold']}-fold dilution series of {p['sp']} running from {p['top']} down to {p['bottom']}, "
        f"one concentration per well in {p['wells']} on {p['plate']}. Every well should hold {p['V']}; dilute with {p['dil']}."
    )


def sd_words(f: Fmt) -> str:
    p = _sd_parts(f)
    fold = int(f.it["fold"])
    return (
        f"I need {f.word(int(f.it['n_points']))} {p['sp']} solutions in {p['wells']}, each at {_FOLD_FRACTION[fold]} "
        f"the concentration of the previous one. Start at {p['top']}, dilute with {p['dil']}, and finish with {p['V']} per well."
    )


def sd_compact(f: Fmt) -> str:
    p = _sd_parts(f)
    return (
        f"{p['V']} per well, {p['n']} points, {p['fold']}x steps: serial dilution of {p['sp']} from {p['top']} "
        f"into {p['wells']} on {p['plate']} (diluent: {p['dil']})."
    )


# --------------------------------------------------------------------------- standard curve


def _sc_concs_single_unit(f: Fmt, word_units: bool = False) -> str:
    concs = sorted(float(c) for c in f.it["concs_mM"])
    micro = concs[0] < 0.1 or f.coin(0.7)
    if word_units:
        unit = "micromolar" if micro else "millimolar"
    else:
        unit = f.pick(("µM", "uM")) if micro else "mM"
    scale = 1000.0 if micro else 1.0
    return _join([fmt_num(c * scale) for c in concs]) + f" {unit}"


def _sc_concs_mixed(f: Fmt) -> str:
    concs = sorted(float(c) for c in f.it["concs_mM"])
    out = []
    for i, c in enumerate(concs):
        if i % 2 == 0:
            out.append(f"{fmt_num(c * 1000.0)} {f.pick(('µM', 'uM'))}")
        else:
            out.append(f"{fmt_num(c)} mM")
    return _join(out)


def _sc_parts(f: Fmt) -> dict[str, Any]:
    it = f.it
    return {
        "sp": f.species(it["species"]),
        "reps": int(it["replicates"]),
        "nb": int(it["n_blanks"]),
        "V": f.vol(float(it["final_vol_ul"])),
        "wells": f.wells(),
        "plate": f.plate(),
        "lam": fmt_num(float(it["wavelength_nm"])),
        "dil": f.diluent(),
        "blanks_first": it["blank_position"] == "first",
        "asc": it["standard_order"] == "ascending",
    }


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def sc_classic(f: Fmt) -> str:
    p = _sc_parts(f)
    order = "from lowest to highest" if p["asc"] else "from highest to lowest"
    return (
        f"Prepare a {p['sp']} standard curve at {_sc_concs_single_unit(f)} with {_plural(p['reps'], 'replicate')} per "
        f"standard and {_plural(p['nb'], 'blank well')} of {p['dil']}, {p['V']} per well, in {p['wells']} of {p['plate']}. "
        f"Put the blanks {'first' if p['blanks_first'] else 'last'} and order the standards {order}, keeping replicates "
        f"next to each other. Then read the absorbance of every well at {p['lam']} nm."
    )


def sc_table(f: Fmt) -> str:
    p = _sc_parts(f)
    return "\n".join(
        [
            "Standard curve setup",
            f"compound: {p['sp']}",
            f"standards: {_sc_concs_single_unit(f)}",
            f"replicates per standard: {p['reps']}",
            f"blanks: {p['nb']} ({'before' if p['blanks_first'] else 'after'} the standards)",
            f"standard order: {'ascending' if p['asc'] else 'descending'}",
            f"volume per well: {p['V']}",
            f"wells: {p['wells']} ({p['plate']})",
            f"readout: absorbance at {p['lam']} nm",
        ]
    )


def sc_replicate_words(f: Fmt) -> str:
    p = _sc_parts(f)
    blanks = f"{f.word(p['nb'])} blank{'s' if p['nb'] > 1 else ''}"
    order = "in increasing order" if p["asc"] else "in decreasing order"
    where = "after the blanks" if p["blanks_first"] else "followed by the blanks"
    return (
        f"Set up {blanks} and {p['sp']} standards of {_sc_concs_single_unit(f)} in {_REP_WORDS[p['reps']]} "
        f"({p['wells']}, {p['plate']}). Each well gets {p['V']}. Standards go {order}, {where}. "
        f"Read A{p['lam']} at the end."
    )


def sc_mixed_units(f: Fmt) -> str:
    p = _sc_parts(f)
    return (
        f"Calibration plate for {p['sp']}: standards at {_sc_concs_mixed(f)}, {_plural(p['reps'], 'replicate')} each, "
        f"{_plural(p['nb'], 'blank')} {'first' if p['blanks_first'] else 'last'}, standards "
        f"{'ascending' if p['asc'] else 'descending'}. Use {p['wells']} on {p['plate']} with {p['V']} per well and read "
        f"absorbance at {p['lam']} nm."
    )


def sc_narrative(f: Fmt) -> str:
    p = _sc_parts(f)
    order = "from low to high" if p["asc"] else "from high to low"
    return (
        f"We need to calibrate the reader for {p['sp']}. Fill {p['wells']} on {p['plate']}: "
        f"{_plural(p['nb'], 'blank')} {'first' if p['blanks_first'] else 'last'} and the standards "
        f"({_sc_concs_single_unit(f)}) {order}, {_plural(p['reps'], 'replicate')} each. Every well should contain "
        f"{p['V']}. Finish by reading absorbance at {p['lam']} nm."
    )


# --------------------------------------------------------------------------- buffers


def _bf_parts(f: Fmt) -> dict[str, Any]:
    it = f.it
    ionic = float(it["ionic_M"])
    return {
        "system": f.system(),
        "phs": f.ph_list(),
        "k": len(it["ph_values"]),
        "total": f.conc(float(it["total_mM"]), ("mM",)),
        "I": fmt_num(ionic),
        "I_mM": fmt_num(ionic * 1000.0),
        "V": f.vol(float(it["final_vol_ul"])),
        "wells": f.wells(),
        "plate": f.plate(),
    }


def bf_classic(f: Fmt) -> str:
    p = _bf_parts(f)
    return (
        f"Prepare {p['k']} {p['system']} buffers at pH {p['phs']} in {p['wells']} ({p['plate']}), one buffer per well "
        f"in that order. Each should contain {p['total']} total {p['system']} and have an ionic strength of {p['I']} M, "
        f"made up with NaCl. Final volume {p['V']}."
    )


def bf_table(f: Fmt) -> str:
    p = _bf_parts(f)
    lines = [
        f"system: {p['system']}",
        f"pH values (in well order): {p['phs']}",
        f"total buffer concentration: {p['total']}",
        f"ionic strength: {p['I']} M (adjust with NaCl)",
        f"volume per well: {p['V']}",
        f"wells: {p['wells']} on {p['plate']}",
    ]
    f.rng.shuffle(lines)
    return "Buffer preparation\n" + "\n".join(lines)


def bf_series(f: Fmt) -> str:
    p = _bf_parts(f)
    phs = [float(x) for x in f.it["ph_values"]]
    step = phs[1] - phs[0]
    return (
        f"Make a {p['system']} buffer pH series from {fmt_num(phs[0])} to {fmt_num(phs[-1])} in steps of "
        f"{fmt_num(step)} across {p['wells']}. Total buffer {p['total']}, ionic strength {p['I_mM']} mM adjusted with "
        f"NaCl, {p['V']} per well."
    )


def bf_narrative(f: Fmt) -> str:
    p = _bf_parts(f)
    return (
        f"Our assay needs {p['system']} buffer at {p['total']}. Please fill {p['wells']} on {p['plate']} with {p['V']} "
        f"each; the pH values, in order, are {p['phs']}. Use the NaCl stock so that every well reaches I = {p['I']} M, "
        f"and start each well with water."
    )


def bf_compact(f: Fmt) -> str:
    p = _bf_parts(f)
    return f"Ionic strength {p['I']} M, {p['total']} {p['system']}, {p['V']}: one well per pH in {p['phs']}, wells {p['wells']}."


# --------------------------------------------------------------------------- held-out (OOD) families


def ood_sd_ladder(f: Fmt) -> str:
    p = _sd_parts(f)
    fold = int(f.it["fold"])
    return (
        f"Could you lay down a dilution ladder of {p['sp']} in which every rung is {_FOLD_FRACTION[fold]} as concentrated "
        f"as the one above it? The top rung is {p['top']}, and there are {f.word(int(f.it['n_points']))} rungs of {p['V']} "
        f"each, {p['wells']}."
    )


def ood_sd_passive(f: Fmt) -> str:
    p = _sd_parts(f)
    return (
        f"A series of {f.word(int(f.it['n_points']))} {p['sp']} solutions is to be prepared by successive dilution, each "
        f"step reducing the concentration by a factor of {f.word(int(f.it['fold']))}, the most concentrated being "
        f"{p['top']}. The solutions are to occupy {p['wells']}, with {p['V']} remaining in each; {p['dil']} serves as diluent."
    )


def ood_sd_decades(f: Fmt) -> str:
    p = _sd_parts(f)
    fold = int(f.it["fold"])
    n = int(f.it["n_points"])
    if fold == 10:
        return (
            f"Cover {f.word(n - 1)} decades of {p['sp']} concentration starting at {p['top']}: one well per decade, "
            f"{p['wells']}, {p['V']} apiece."
        )
    return (
        f"Starting at {p['top']}, dilute {p['sp']} {f.word(fold)}-fold from well to well until {f.word(n)} wells are "
        f"filled ({p['wells']}); each ends with {p['V']}."
    )


def ood_sc_list(f: Fmt) -> str:
    p = _sc_parts(f)
    concs = sorted(float(c) * 1000.0 for c in f.it["concs_mM"])
    order = ("blanks, then the standards from low to high" if p["asc"] else "blanks, then the standards from high to low")
    if not p["blanks_first"]:
        order = "standards " + ("low to high" if p["asc"] else "high to low") + ", then the blanks"
    return (
        f"Calibration standards for {p['sp']} (concentrations in micromolar): {', '.join(fmt_num(c) for c in concs)}. "
        f"Blanks: {f.word(p['nb'])}. Each standard measured {_REP_ADVERB[p['reps']]}. Fill {p['wells']} with {p['V']} "
        f"each, in the order {order}. Measure absorbance at {p['lam']} nm afterwards."
    )


def ood_sc_story(f: Fmt) -> str:
    p = _sc_parts(f)
    order = "ascending" if p["asc"] else "descending"
    blanks = "the blanks go in before any standard" if p["blanks_first"] else "the blanks are placed after every standard"
    return (
        f"The plate reader has to be calibrated with {p['sp']}. We want {_sc_concs_single_unit(f, word_units=True)} "
        f"({_REP_ADVERB[p['reps']]} each) together with {f.word(p['nb'])} {p['dil']}-only blank"
        f"{'s' if p['nb'] > 1 else ''}. Arrange it all {p['wells']}; {blanks}, and the standards are {order}. "
        f"Every well should finish at {p['V']}, then read at {p['lam']} nm."
    )


def ood_sc_terse(f: Fmt) -> str:
    p = _sc_parts(f)
    return (
        f"{p['sp']} cal | stds {_sc_concs_single_unit(f, word_units=True)} | x{p['reps']} | blanks={p['nb']} "
        f"({'leading' if p['blanks_first'] else 'trailing'}) | {'low->high' if p['asc'] else 'high->low'} | {p['V']} | "
        f"{p['wells']} | read {p['lam']} nm"
    )


def ood_bf_question(f: Fmt) -> str:
    p = _bf_parts(f)
    total = fmt_num(float(f.it["total_mM"]))
    return (
        f"What would it take to get {p['system']}-buffered solutions at pH {p['phs']}? Please make them: {total} "
        f"millimolar of buffer species in total, ionic strength {p['I_mM']} millimolar adjusted with sodium chloride, "
        f"{p['V']} each, {p['wells']}."
    )


def ood_bf_terse(f: Fmt) -> str:
    p = _bf_parts(f)
    return f"{p['system']} buffer | pH {p['phs']} | total {p['total']} | I = {p['I']} mol/L | {p['V']} each | {p['wells']}"


# --------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class TemplateFamily:
    name: str
    task_family: str
    held_out: bool
    render: Callable[[Fmt], str]


_ALL = [
    TemplateFamily("sd_classic", "serial_dilution", False, sd_classic),
    TemplateFamily("sd_bullets", "serial_dilution", False, sd_bullets),
    TemplateFamily("sd_ratio", "serial_dilution", False, sd_ratio),
    TemplateFamily("sd_endpoints", "serial_dilution", False, sd_endpoints),
    TemplateFamily("sd_words", "serial_dilution", False, sd_words),
    TemplateFamily("sd_compact", "serial_dilution", False, sd_compact),
    TemplateFamily("sc_classic", "standard_curve", False, sc_classic),
    TemplateFamily("sc_table", "standard_curve", False, sc_table),
    TemplateFamily("sc_replicate_words", "standard_curve", False, sc_replicate_words),
    TemplateFamily("sc_mixed_units", "standard_curve", False, sc_mixed_units),
    TemplateFamily("sc_narrative", "standard_curve", False, sc_narrative),
    TemplateFamily("bf_classic", "buffer", False, bf_classic),
    TemplateFamily("bf_table", "buffer", False, bf_table),
    TemplateFamily("bf_series", "buffer", False, bf_series),
    TemplateFamily("bf_narrative", "buffer", False, bf_narrative),
    TemplateFamily("bf_compact", "buffer", False, bf_compact),
    TemplateFamily("ood_sd_ladder", "serial_dilution", True, ood_sd_ladder),
    TemplateFamily("ood_sd_passive", "serial_dilution", True, ood_sd_passive),
    TemplateFamily("ood_sd_decades", "serial_dilution", True, ood_sd_decades),
    TemplateFamily("ood_sc_list", "standard_curve", True, ood_sc_list),
    TemplateFamily("ood_sc_story", "standard_curve", True, ood_sc_story),
    TemplateFamily("ood_sc_terse", "standard_curve", True, ood_sc_terse),
    TemplateFamily("ood_bf_question", "buffer", True, ood_bf_question),
    TemplateFamily("ood_bf_terse", "buffer", True, ood_bf_terse),
]

TEMPLATE_FAMILIES: Mapping[str, TemplateFamily] = {t.name: t for t in _ALL}
ID_TEMPLATE_FAMILIES: tuple[str, ...] = tuple(t.name for t in _ALL if not t.held_out)
OOD_TEMPLATE_FAMILIES: tuple[str, ...] = tuple(t.name for t in _ALL if t.held_out)


def families_for(task_family: str, held_out: bool) -> list[str]:
    return [t.name for t in _ALL if t.task_family == task_family and t.held_out == held_out]


def render_goal(template_family: str, intent: Mapping[str, Any], deck: Mapping[str, Any], rng: np.random.Generator) -> str:
    """Render ``intent`` with ``template_family``; optional distractor sentences are added around it."""
    fam = TEMPLATE_FAMILIES[template_family]
    if fam.task_family != intent["family"]:
        raise ValueError(f"template {template_family!r} renders {fam.task_family}, not {intent['family']}")
    f = Fmt(rng, intent, deck, fam.held_out)
    text = fam.render(f)
    pool = DISTRACTORS_OOD if fam.held_out else DISTRACTORS_ID
    if f.coin(0.6 if fam.held_out else 0.35):
        sentence = f.pick(pool)
        text = f"{sentence} {text}" if f.coin(0.5) else f"{text} {sentence}"
    return text
