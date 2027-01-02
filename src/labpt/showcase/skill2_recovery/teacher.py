"""Likelihood-based teacher for Skill 2, using only public inputs.

1. Simulate the fault-free protocol prefix to the failure step and compare it
   with the observed trace channel by channel.
2. Propose fault candidates from the residuals (moment estimates of each
   physical parameter: clog factor from pressure, calibration from
   gravimetry, true stock volume from the first liquid-level reading,
   immersion height and air fraction from the collapsed strokes, drift onset
   and offset from temperature, reader ceiling from clipped reads, stock
   factor from read ratios, evaporation rate from the level survey).
3. Score every candidate on a small severity grid, then every pair of the
   best candidates, by a robust (Student-t) log-likelihood of the full
   observed trace under the simulated hypothesis, with a per-fault penalty.
   Hypotheses are bounded to at most two simultaneous faults.
4. Plan the recovery on the state simulated under the best hypothesis.

The teacher never reads ``item["hidden"]``, ``item["gold"]``, or ``item["targets"]``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from .. import physchem
from ..labware import get_labware, liquid_height_mm, parse_well_ref
from .faults import gold_where, run_protocol
from .planner import plan_recovery, stock_wells
from .telemetry import observe
from .verifier import classify_wells

NU = 3.0
FAULT_PENALTY = 8.0
MIN_GAIN = 8.0
TOP_K = 6
SIGMAS = {"pressure": 0.015, "lld": 0.05, "grav": 0.08, "ph": 0.005, "temp": 0.05, "survey": 0.03}


def _rho(z: float) -> float:
    return -(NU + 1.0) / 2.0 * math.log1p(z * z / NU)


class _Model:
    """Simulates hypotheses for one item and scores them against the observed trace."""

    def __init__(self, item: Mapping[str, Any], max_sim_calls: int):
        inp = item["input"]
        d = inp["deck_initial"]
        self.inp = inp
        self.cfg = {"deck": d["deck"], "pipettes": d["pipettes"], "tipracks": d["tipracks"]}
        self.protocol = inp["protocol"]["actions"]
        self.f_step = int(inp["failure_step"])
        self.targets = inp["well_targets"]
        self.setpoint = float(inp["temp_setpoint_c"])
        self.obs = {r["step"]: r for r in inp["trace"] if r.get("op") != "survey"}
        self.obs_survey = next(r for r in inp["trace"] if r.get("op") == "survey")
        self.calls = 0
        self.budget = max_sim_calls
        self.ref_state = self._run(())
        self.ref = self._predict_from(self.ref_state)
        self.cache: dict[str, float] = {}

    def _run(self, faults: Sequence[Mapping[str, Any]]):
        self.calls += 1
        return run_protocol(self.cfg, self.protocol, faults, max_primitives=self.f_step).state

    def _predict_from(self, state) -> dict[str, Any]:
        tr = observe(state, self.ref_state, self.targets, None)
        return {"records": {r["step"]: r for r in tr if r.get("op") != "survey"}, "survey": tr[-1]}

    def loglik(self, faults: Sequence[Mapping[str, Any]]) -> float:
        key = repr(sorted(repr(sorted(f.items())) for f in faults))
        if key in self.cache:
            return self.cache[key]
        if self.calls >= self.budget:
            return -math.inf
        try:
            pred = self._predict_from(self._run(faults))
        except (ValueError, KeyError):
            self.cache[key] = -math.inf
            return -math.inf
        ll = 0.0
        for step, o in self.obs.items():
            p = pred["records"].get(step)
            if p is None:
                ll -= 50.0
                continue
            if o.get("tip_present") is not None and o.get("tip_present") != p.get("tip_present"):
                ll -= 50.0
            if "pressure_peak_kPa" in o and "pressure_peak_kPa" in p and p["pressure_peak_kPa"] > 0:
                ll += _rho(math.log(o["pressure_peak_kPa"] / p["pressure_peak_kPa"]) / SIGMAS["pressure"])
            if "lld_height_mm" in o and "lld_height_mm" in p:
                ll += _rho((o["lld_height_mm"] - p["lld_height_mm"]) / SIGMAS["lld"])
            if "grav_mg" in o and "grav_mg" in p:
                ll += _rho((o["grav_mg"] - p["grav_mg"]) / SIGMAS["grav"])
            for k, v in o.get("abs_reads", {}).items():
                pv = p.get("abs_reads", {}).get(k, 0.0)
                ll += _rho((v - pv) / (0.002 + 0.005 * abs(pv)))
            for k, v in o.get("ph_reads", {}).items():
                ll += _rho((v - p.get("ph_reads", {}).get(k, 7.0)) / SIGMAS["ph"])
            if o.get("temp_c") and p.get("temp_c"):
                ll += _rho((o["temp_c"][0] - p["temp_c"][0]) / SIGMAS["temp"])
        for ref, h in self.obs_survey["lld_heights_mm"].items():
            ll += _rho((h - pred["survey"]["lld_heights_mm"][ref]) / SIGMAS["survey"])
        self.cache[key] = ll
        return ll


# --------------------------------------------------------------------------- candidates


def _grid(base: Mapping[str, Any], key: str, factors: Sequence[float], lo: float | None = None, hi: float | None = None):
    out = []
    for f in factors:
        h = dict(base)
        v = float(base[key]) * f
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        h[key] = v
        out.append(h)
    return out


def _segments(obs: Mapping[int, Mapping[str, Any]]) -> list[tuple[str, list[int]]]:
    segs: list[tuple[str, list[int]]] = []
    cur: dict[str, list[int]] = {}
    for step in sorted(obs):
        r = obs[step]
        m = r.get("pipette")
        if r.get("op") == "pick_up_tip":
            if m in cur:
                segs.append((m, cur.pop(m)))
            cur[m] = []
        elif r.get("op") == "aspirate" and m in cur:
            cur[m].append(step)
        elif r.get("op") == "drop_tip" and m in cur:
            segs.append((m, cur.pop(m)))
    segs += list(cur.items())
    return segs


def propose(model: _Model) -> list[list[dict[str, Any]]]:
    """Candidate faults, each as a short grid of parameter values."""
    obs, ref = model.obs, model.ref["records"]
    deck = model.cfg["deck"]
    cands: list[list[dict[str, Any]]] = []

    def ratio(step: int, key: str) -> float | None:
        o, p = obs.get(step, {}), ref.get(step, {})
        if key in o and key in p and p[key] > 0:
            return o[key] / p[key]
        return None

    clog_steps: set[int] = set()
    for mount, steps in _segments(obs):
        rs = [(s, ratio(s, "pressure_peak_kPa")) for s in steps]
        rs = [(s, r) for s, r in rs if r is not None and obs[s].get("tip_present")]
        for i, (s, r) in enumerate(rs):
            later = [x for _, x in rs[i:]]
            if r > 1.06 and len(later) >= 2 and sum(x > 1.06 for x in later) >= max(2, len(later) // 2 + 1):
                f = min(0.99, 1.0 / statistics.median([x for x in later if x > 1.06]))
                clog_steps |= {t for t, _ in rs[i:]}
                base = {"fault": "partial_clog", "pipette": mount, "clog_factor": f, "onset_step": s}
                cands.append(_grid(base, "clog_factor", (0.97, 1.0, 1.03), 0.3, 0.999))
                break

    grav: dict[str, list[float]] = {}
    for step, o in obs.items():
        if o.get("op") == "dispense" and step - 1 not in clog_steps:
            r = ratio(step, "grav_mg")
            if r is not None:
                grav.setdefault(o["pipette"], []).append(r)
    for mount, rs in sorted(grav.items()):
        if len(rs) >= 2:
            med = statistics.median(rs)
            if abs(med - 1.0) > 0.008:
                base = {"fault": "pipette_cal_offset", "pipette": mount, "factor": med}
                cands.append(_grid(base, "factor", (0.99, 1.0, 1.01)))

    seen_src: dict[str, list[int]] = {}
    for step in sorted(obs):
        o = obs[step]
        if o.get("op") == "aspirate" and o.get("tip_present"):
            seen_src.setdefault(o["src"], []).append(step)
    for src, steps in sorted(seen_src.items()):
        slot, _ = parse_well_ref(src)
        spec = get_labware(deck["slots"][slot]["labware"])
        first = steps[0]
        gap = ref[first]["lld_height_mm"] - obs[first]["lld_height_mm"]
        if gap > 0.25:
            base = {"fault": "underfilled_source", "well": src, "vol_ul": max(1.0, obs[first]["lld_height_mm"] * spec.well_area_mm2)}
            cands.append(_grid(base, "vol_ul", (0.98, 1.0, 1.02)))
            continue
        prev_h = None
        for s in steps:
            r = ratio(s, "pressure_peak_kPa")
            if r is not None and r < 0.85 and abs(obs[s]["lld_height_mm"] - ref[s]["lld_height_mm"]) < 0.25:
                h = obs[s]["lld_height_mm"]
                z_hi = prev_h if prev_h is not None else h + 0.5
                phi = min(0.95, max(0.02, (r - 0.05) / 0.95))
                for z in (h + 0.25 * (z_hi - h), h + 0.75 * (z_hi - h)):
                    base = {"fault": "air_aspiration", "well": src, "z_mm": z, "liquid_frac": phi}
                    cands.append(_grid(base, "liquid_frac", (0.9, 1.0, 1.1), 0.01, 0.99))
                break
            prev_h = obs[s]["lld_height_mm"]

    for step in sorted(obs):
        o = obs[step]
        if o.get("op") == "pick_up_tip" and o.get("tip_present") is False and o.get("position"):
            slot, pos = parse_well_ref(o["position"])
            row, col = ord(pos[0]) - 65, int(pos[1:])
            positions = [f"{slot}:{chr(65 + r)}{col}" for r in range(row, 8)]
            cands.append([{"fault": "tiprack_misreg", "rack": slot, "positions": positions}])
            break

    devs = []
    for step in sorted(obs):
        o, p = obs[step], ref.get(step, {})
        if o.get("temp_c") and p.get("temp_c"):
            devs.append((step, o["temp_c"][0] - p["temp_c"][0]))
    for i, (step, d) in enumerate(devs):
        if abs(d) > 0.4 and i + 1 < len(devs) and abs(devs[i + 1][1]) > 0.4:
            offset = statistics.median(x for _, x in devs[i:])
            base = {"fault": "temp_drift", "offset_c": offset, "onset_step": step}
            cands.append(_grid(base, "offset_c", (0.97, 1.0, 1.03)))
            break

    reads_o: dict[str, float] = {}
    reads_p: dict[str, float] = {}
    phs: list[float] = []
    for step, o in obs.items():
        for k, v in o.get("abs_reads", {}).items():
            reads_o[k] = v
            reads_p[k] = ref.get(step, {}).get("abs_reads", {}).get(k, 0.0)
        for k, v in o.get("ph_reads", {}).items():
            phs.append(v - ref.get(step, {}).get("ph_reads", {}).get(k, v))
    clipped: list[str] = []
    if reads_o:
        top = max(reads_o.values())
        clipped = [k for k, v in reads_o.items() if abs(v - top) < 1e-9 and reads_p[k] > top + 0.02]
        if clipped:
            cands.append([{"fault": "reader_saturation", "a_max": top}])
    stocks = stock_wells(deck)
    ratios = [reads_o[k] / reads_p[k] for k in reads_o if k not in clipped and reads_p[k] > 0.05]
    species = [s for t in model.targets.values() for s in t.get("species", {})]
    if ratios and abs(statistics.median(ratios) - 1.0) > 0.02:
        dye = next((s for s in species if s in physchem.DYE_PARAMS), None)
        if dye in stocks:
            base = {"fault": "mislabeled_stock", "well": stocks[dye], "true_factor": statistics.median(ratios)}
            cands.append(_grid(base, "true_factor", (0.98, 1.0, 1.02)))
    if phs and abs(statistics.median(phs)) > 0.02:
        dph = statistics.median(phs)
        for s, sign in (("acid", -1.0), ("base", 1.0)):
            name = next((bp[s] for bp in physchem.BUFFER_PARAMS.values() if bp[s] in species), None)
            if name in stocks:
                base = {"fault": "mislabeled_stock", "well": stocks[name], "true_factor": 10.0 ** (sign * dph)}
                cands.append(_grid(base, "true_factor", (0.97, 1.0, 1.03)))

    survey_o = model.obs_survey["lld_heights_mm"]
    survey_p = model.ref["survey"]["lld_heights_mm"]
    plate = parse_well_ref(next(iter(model.targets)))[0]
    spec = get_labware(deck["slots"][plate]["labware"])
    edge = []
    for ref_w in model.targets:
        _, name = parse_well_ref(ref_w)
        row, col = ord(name[0]) - 65, int(name[1:])
        if row in (0, spec.rows - 1) or col in (1, spec.cols):
            edge.append(ref_w)
    losses = [(survey_p[w] - survey_o[w]) / survey_p[w] for w in edge if survey_p[w] > 0]
    if edge and losses and max(losses) > 0.01:
        unit = {"fault": "edge_evaporation", "plate": plate, "wells": sorted(edge), "k_evap": 1.0}
        st = model._run([unit])
        pred_unit = [
            survey_p[w] - liquid_height_mm(spec, st.well(w).vol_ul) for w in edge if survey_p[w] > 0
        ]
        obs_loss = [survey_p[w] - survey_o[w] for w in edge if survey_p[w] > 0]
        ks = [o / p for o, p in zip(obs_loss, pred_unit, strict=True) if p > 1e-6 and o > 0]
        if ks:
            base = dict(unit, k_evap=statistics.median(ks))
            cands.append(_grid(base, "k_evap", (0.85, 1.0, 1.15)))
    return cands


def _best(model: _Model, grid: Sequence[dict[str, Any]], others: Sequence[dict[str, Any]] = ()) -> tuple[float, dict[str, Any]]:
    best = (-math.inf, grid[0])
    for h in grid:
        ll = model.loglik([*others, h])
        if ll > best[0]:
            best = (ll, h)
    return best


def search(item: Mapping[str, Any], max_sim_calls: int = 3000) -> tuple[list[dict[str, Any]], _Model]:
    """Best hypothesis (at most two faults) under the penalized robust likelihood."""
    model = _Model(item, max_sim_calls)
    l0 = model.loglik([])
    singles = []
    for grid in propose(model):
        ll, h = _best(model, grid)
        if ll - l0 > MIN_GAIN:
            singles.append((ll, h, grid))
    singles.sort(key=lambda t: -t[0])
    singles = singles[:TOP_K]
    best_score, best_h = l0, []
    for ll, h, _ in singles:
        if ll - FAULT_PENALTY > best_score:
            best_score, best_h = ll - FAULT_PENALTY, [h]
    for i in range(len(singles)):
        for j in range(i + 1, len(singles)):
            hi, gi = singles[i][1], singles[i][2]
            gj = singles[j][2]
            if hi["fault"] == singles[j][1]["fault"]:
                continue
            ll, hj = _best(model, gj, [hi])
            ll2, hi2 = _best(model, gi, [hj])
            if ll2 - 2 * FAULT_PENALTY > best_score:
                best_score, best_h = ll2 - 2 * FAULT_PENALTY, [hi2, hj]
    return best_h, model


def teacher_solve(item: Mapping[str, Any], max_sim_calls: int = 3000) -> dict[str, Any]:
    """Diagnosis, affected wells, and recovery from the maximum-likelihood hypothesis."""
    faults, model = search(item, max_sim_calls)
    state = model._run(faults)
    evap = [w for f in faults if f["fault"] == "edge_evaporation" for w in f["wells"]]
    classes = classify_wells(state, model.ref_state, model.targets, model.setpoint, evap)
    diagnosis = [
        {
            "fault": f["fault"],
            "where": gold_where(f),
            "evidence_steps": [int(f["onset_step"])] if "onset_step" in f else [],
        }
        for f in faults
    ]
    return {
        "diagnosis": diagnosis,
        "affected_wells": sorted(classes["affected"]),
        "recovery": plan_recovery(state, model.inp),
    }
