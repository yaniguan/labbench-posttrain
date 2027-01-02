import pytest

from labpt.align import (Abstain, Assumption, DefaultTableEntry, Hole, HumanConfirm, SensorCheck, align, build_ir,
                         check_order, check_vacuity, coverage_report, extract_spans, from_actions, from_dict,
                         from_protocol_dag_dict, propose_completions, protoir_reward, provenance_ok, verify_pair)
from labpt.align.defaults import DEFAULTS_V1, DEFAULTS_VERSION
from labpt.align.mutations import MUTATION_TYPES, mutate
from labpt.align.units import Quantity, point


def _q(text):
    return [s.quantity for s in extract_spans(text) if s.kind == "quantity"]


@pytest.mark.parametrize("text, dim, lo, hi", [
    ("add 200 uL", "volume", 200_000, 200_000), ("add 0.2 mL", "volume", 200_000, 200_000),
    ("add 200 µl", "volume", 200_000, 200_000), ("for 0.5 h", "duration", 1800, 1800),
    ("for 30 min", "duration", 1800, 1800), ("5-10 min", "duration", 300, 600),
    ("up to 5 min", "duration", 0, 300), ("at 12,000 x g", "speed", 12_000, 12_000),
    ("at 3000 rpm", "speed", 3000, 3000), ("at 37 °C", "temperature", 37_000, 37_000),
    ("heat to 100 C", "temperature", 100_000, 100_000), ("wash twice", "count", 2, 2),
    ("50 mM Tris", "concentration", 50, 50),
])
def test_quantities(text, dim, lo, hi):
    q = _q(text)
    assert q and q[0].dimension == dim and q[0].lo == pytest.approx(lo) and q[0].hi == pytest.approx(hi)


def test_rpm_and_xg_never_compare():
    assert _q("3000 rpm")[0].unit != _q("3000 x g")[0].unit


def test_shorthand_intervals():
    on = _q("incubate overnight")[0]
    assert (on.lo, on.hi, on.point) == (43_200, 64_800, 57_600)
    ice = _q("keep on ice")[0]
    assert (ice.lo, ice.hi) == (0, 4000)


def test_hole_kinds():
    kinds = {s.value for s in extract_spans("Mix gently, add buffer as needed, incubate until clear.") if s.kind == "hole"}
    assert kinds == {"tacit", "judgment", "endpoint"}


def test_endpoint_hole_gets_sensor_and_timeout():
    ir = build_ir("Incubate until the lysate appears clear, up to 5 min.")
    h = [h for h in ir.holes if h.kind == "endpoint"][0]
    assert h.sensor_obligation == "turbidity_below_threshold" and h.timeout_s == 300


def test_endpoint_without_sensor_requires_human_confirm():
    ir = build_ir("Grow the embryos until they reach the gastrula stage.")
    h = [h for h in ir.holes if h.kind == "endpoint"][0]
    assert any(isinstance(a.provenance, HumanConfirm) for a in h.assumptions)


def test_provenance_rules():
    on = DEFAULTS_V1["overnight"].quantity
    good = Assumption(Quantity("duration", "s", 57_600, 57_600), DefaultTableEntry(DEFAULTS_VERSION, "overnight"))
    out_of_range = Assumption(Quantity("duration", "s", 86_400, 86_400), DefaultTableEntry(DEFAULTS_VERSION, "overnight"))
    wrong_version = Assumption(on, DefaultTableEntry("other/0", "overnight"))
    assert provenance_ok(good) and not provenance_ok(out_of_range) and not provenance_ok(wrong_version)
    assert provenance_ok(Assumption(None, SensorCheck("turbidity_below_threshold")))
    assert not provenance_ok(Assumption(None, SensorCheck(" ")))


def test_proposer_without_provenance_abstains():
    hole = Hole("tacit", "gently")
    bogus = lambda h: [Assumption(point(3, "min"), HumanConfirm(""))]  # noqa: E731
    assert isinstance(propose_completions(hole, bogus), Abstain)


def test_gold_is_faithful_and_round_trips():
    src = "1. Add 50 uL PBS to A1. 2. Incubate overnight on ice. 3. Mix gently until dissolved."
    ir = build_ir(src)
    assert align(src, ir).issues() == []
    again = from_dict(ir.to_dict())
    assert align(src, again).issues() == []


def test_coverage_and_vacuity():
    src = "1. Add 50 uL PBS to A1. 2. Centrifuge at 500 x g for 5 min."
    ir = build_ir(src)
    rep = coverage_report(align(src, ir))
    assert rep.complete and rep.source_coverage == 1.0 and rep.ir_support == 1.0
    assert check_vacuity(from_dict({"steps": []}), src).vacuous
    assert not check_vacuity(ir, src).vacuous


def test_order_check():
    src = "1. Add 50 uL PBS to A1. 2. Centrifuge at 500 x g for 5 min."
    ir = build_ir(src)
    ir.steps.reverse()
    assert not check_order(src, ir).ok


def test_verify_pair_deterministic():
    src = "Add 50 uL PBS to A1."
    ir = build_ir(src)
    assert verify_pair(src, ir.steps[0]).label == "entailed"
    ir.steps[0].quantities = [point(5, "ul")]
    assert verify_pair(src, ir.steps[0]).label == "contradicted"


def test_adapters():
    from labpt.protocol_parser import parse_procedure
    acts = parse_procedure("The solution was stirred at 80 °C for 2 h and filtered.")
    ir = from_actions(acts)
    assert ir.steps and any(q.dimension == "temperature" for s in ir.steps for q in s.quantities)
    dag = {"nodes": [{"op": "transfer", "volume_nl": 50_000, "well_deltas": [{"well": "plate:A1"}]}]}
    d = from_protocol_dag_dict(dag)
    assert d.steps[0].targets == ["a1"] and d.steps[0].quantities[0].lo == 50_000


def test_reward_formula():
    assert protoir_reward(True, 1, 1, 1, 0) == 1.0
    assert protoir_reward(False, 1, 1, 1, 0) == 0.0
    assert protoir_reward(False, 1, 1, 1, 1) == -0.5
    assert protoir_reward(True, 0.5, 0.5, 0.5, 0) == pytest.approx(0.5)


@pytest.mark.parametrize("kind", MUTATION_TYPES)
def test_each_mutation_is_flagged(kind):
    src = ("1. Transfer 100 uL from A1 to A2 and mix gently. 2. Transfer 100 uL from A2 to A3. "
           "3. Incubate the plate overnight at 37 C until the solution is clear, up to 20 h. "
           "4. Centrifuge at 3000 rpm for 5 min.")
    ir = build_ir(src)
    m = mutate(ir, kind, 1)
    assert m is not None
    from labpt.align import alignment_score
    assert not alignment_score(src, m.ir).faithful


@pytest.mark.parametrize("text, expected_lo, expected_hi", [
    ("Centrifuge at 5,000g for 20 s", 5000.0, 5000.0),
    ("Centrifuge at 12000 g for 10 min.", 12000.0, 12000.0),
    ("Spin at 5000 × g for 5 min.", 5000.0, 5000.0),
    ("Spin at 1000 x g for 5 min.", 1000.0, 1000.0),
    ("Pellet cells at 300–500g for 5 min at RT.", 300.0, 500.0),
    ("Centrifuge at 12000 rpm (13000 g) for 20 min.", 13000.0, 13000.0),
    ("Shake at 12000 rpm (13000 g) for 5 min.", 13000.0, 13000.0),
])
def test_centrifuge_g_force_spellings_align_ir(text, expected_lo, expected_hi):
    ir = build_ir(text)
    xg = [q for s in ir.steps for q in s.quantities if q.dimension == "speed" and q.unit == "xg"]
    masses = [q for s in ir.steps for q in s.quantities if q.dimension == "mass"]
    assert xg and xg[0].lo == pytest.approx(expected_lo) and xg[0].hi == pytest.approx(expected_hi)
    assert not masses


@pytest.mark.parametrize("text, expected_mg", [
    ("Add 5 g of NaCl.", 5000.0),
    ("Add 20 mg of BSA.", 20.0),
    ("Add 5 g NaCl to a 50 mL centrifuge tube.", 5000.0),
    ("Stir 5 g NaCl in 100 mL water at 300 rpm for 10 min.", 5000.0),
])
def test_mass_not_misread_as_g_force_align_ir(text, expected_mg):
    ir = build_ir(text)
    masses = [q for s in ir.steps for q in s.quantities if q.dimension == "mass"]
    xg = [q for s in ir.steps for q in s.quantities if q.dimension == "speed" and q.unit == "xg"]
    assert masses and masses[0].lo == pytest.approx(expected_mg)
    assert not xg


def test_mixed_mass_and_centrifuge_g_force_align_ir():
    ir = build_ir("1. Add 5 g of NaCl. 2. Centrifuge 20 mg of powder at 5,000g for 20 s.")
    assert len(ir.steps) == 2
    assert any(q.dimension == "mass" and q.lo == pytest.approx(5000.0) for q in ir.steps[0].quantities)
    assert not any(q.unit == "xg" for q in ir.steps[0].quantities)
    assert any(q.dimension == "mass" and q.lo == pytest.approx(20.0) for q in ir.steps[1].quantities)
    assert any(q.dimension == "speed" and q.unit == "xg" and q.lo == pytest.approx(5000.0) for q in ir.steps[1].quantities)
