"""GEN v4 quantity canonicaliser: unit synonyms, scale, thousands separators, case-sensitive molarity."""
import json

import pytest

from bioenvs import make_env
from bioenvs.base import DATA_DIR
from bioenvs.gen import (
    _UNIT_SYNONYMS,
    CONCENTRATION_UNIT_SYNONYMS,
    quantities,
    quantities_v4,
)


@pytest.mark.parametrize("a, b", [
    ("10 min", "10 minutes"),
    ("10 min", "600 s"),
    ("2 h", "120 min"),
    ("1 hour", "3600 sec"),
    ("100,000×g", "100000 x g"),
    ("300xg", "300 × g"),
    ("5 mL", "5000 µL"),      # U+00B5 micro sign
    ("5000 µL", "5000 μl"),   # U+03BC Greek mu
    ("5000 uL", "5 ml"),
    ("37°C", "37 °C"),
    ("37 ℃", "37°C"),
    ("1 mg/mL", "1000 μg/mL"),
    ("0.5 M", "500 mM"),
    ("1x PBS", "1× PBS"),
])
def test_equivalent_quantities_match(a, b):
    assert quantities_v4(a) == quantities_v4(b)
    assert quantities_v4(a) and all(dim for _, dim in quantities_v4(a))


def test_molarity_is_case_sensitive():
    assert quantities_v4("1 mM") == {(0.001, "M")}
    assert quantities_v4("1 mm") == {(0.001, "m")}
    assert quantities_v4("1 mM") != quantities_v4("1 mm")
    # the v3 string match conflates them
    assert quantities("1 mM") == quantities("1 mm")


def test_unknown_tokens_are_unitless():
    assert quantities_v4("1:100 dilution") == {(1.0, ""), (100.0, "")}
    assert quantities_v4("Add 3 drops") == {(3.0, "")}
    assert quantities("1:100 dilution") == {"1", "100dilu"}   # the v3 junk unit this replaces


def test_number_boundaries():
    assert quantities_v4("spin at 100,000 x g") == {(100000.0, "xg")}
    assert quantities_v4("record 1,000, then stop") == {(1000.0, "")}
    assert quantities_v4("lanes 1,2") == {(1.0, ""), (2.0, "")}
    assert quantities_v4("add 2.5 mL") == {(0.0025, "L")}
    assert quantities_v4("2 x glass beads") == {(2.0, "x")}


def test_leading_step_labels_are_not_quantities():
    assert quantities_v4("1.2. Incubate for 1 h at RT.") == quantities_v4("Incubate for 1 h at RT.") == {(3600.0, "s")}
    assert quantities_v4("Step 3: Add 5 mL") == {(0.005, "L")}
    assert quantities_v4("0.5 M NaCl") == quantities_v4("2. 500 mM NaCl") == {(0.5, "M")}


def test_v4_scores_unit_paraphrase_v3_does_not():
    sample = make_env("gen", split="test", seed=1).sample(0)
    ref = ["Centrifuge the lysate at 100,000×g for 10 min at 4 °C.",
           "Resuspend the pellet in 5 mL of buffer with 1 mM DTT.",
           "Incubate the resuspended pellet at 37°C for 2 h with shaking."]
    sample.info = {**sample.info, "ref": ref}
    para = "\n".join(["1. Centrifuge the lysate at 100000 x g for 10 minutes at 4°C.",
                      "2. Resuspend the pellet in 5000 µL of buffer with 1 mM DTT.",
                      "3. Incubate the resuspended pellet at 37 °C for 120 min with shaking."])
    wrong = para.replace("1 mM", "1 mm")
    v3 = make_env("gen", split="test", seed=1, reward_version="v3").score(sample, para)
    v4 = make_env("gen", split="test", seed=1, reward_version="v4")
    assert v3.components["numeric"] < 0.5
    assert v4.score(sample, para).components["numeric"] == 1.0
    assert v4.score(sample, wrong).components["numeric"] == pytest.approx(6 / 7)


def test_every_parsed_unit_is_canonical():
    dims = {d for d, _ in _UNIT_SYNONYMS.values()} | {d for d, _ in CONCENTRATION_UNIT_SYNONYMS.values()} | {""}
    for split in ("train", "test"):
        for row in json.loads((DATA_DIR / f"GEN_{split}.json").read_text(encoding="utf-8")):
            for step in row["output"]:
                assert {d for _, d in quantities_v4(step)} <= dims


def test_v4_oracle_numeric_is_one_on_gen_test():
    env = make_env("gen", split="test", seed=1, reward_version="v4")
    v3 = make_env("gen", split="test", seed=1, reward_version="v3")
    plain_v3, plain_v4 = [], []
    for i in range(len(env)):
        s = env.sample(i)
        ref = s.info["ref"]
        r = env.score(s, "\n".join(f"{j + 1}. {x}" for j, x in enumerate(ref)))
        assert r.value == pytest.approx(1.0, abs=1e-6)
        assert r.components["numeric"] in (1.0, -1.0)
        # unnumbered copy: split_steps strips one more outline level ('1.2. Add' -> '2. Add' -> 'Add')
        for env_, out in ((v3, plain_v3), (env, plain_v4)):
            numeric = env_.score(s, "\n".join(ref)).components["numeric"]
            if numeric >= 0:
                out.append(numeric)
    assert sum(plain_v3) / len(plain_v3) < 0.9
    assert sum(plain_v4) / len(plain_v4) > 0.99


def test_v4_keeps_err_v3_behaviour():
    v3 = make_env("err", split="test", seed=1, reward_version="v3")
    v4 = make_env("err", split="test", seed=1, reward_version="v4")
    assert [r["id"] for r in v3.rows] == [r["id"] for r in v4.rows]
    for i in range(30):
        s = v3.sample(i)
        for c in ("[ANSWER_START]True[ANSWER_END]", "[ANSWER_START]False || fixed step[ANSWER_END]"):
            assert v3.score(s, c).value == v4.score(s, c).value


@pytest.mark.parametrize("name", ["pqa", "ord", "err"])
def test_v4_equals_v3_outside_gen(name):
    from bioenvs.audit import POLICIES
    v3 = make_env(name, split="test", seed=1, reward_version="v3")
    v4 = make_env(name, split="test", seed=1, reward_version="v4")
    for pol in POLICIES[name].values():
        for i in range(40):
            s = v3.sample(i)
            assert v3.score(s, pol(s)).value == v4.score(s, pol(s)).value
