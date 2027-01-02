"""Tests for Skill 1 (NL goal -> verified liquid-handling protocol)."""

from __future__ import annotations

import copy
import json
import statistics
from functools import lru_cache

import pytest

from labpt.showcase.common.safety import assert_benign_text
from labpt.showcase.skill1_protocol import (
    effective_seed,
    generate_skill1_item,
    heuristic_oracle_intent,
    heuristic_solve,
    verify_skill1,
)
from labpt.showcase.skill1_protocol.nl_grammar import ID_TEMPLATE_FAMILIES, OOD_TEMPLATE_FAMILIES, TEMPLATE_FAMILIES

N_PER_SPLIT = 40


@lru_cache(maxsize=None)
def _items(split: str, n: int = N_PER_SPLIT) -> tuple[dict, ...]:
    return tuple(generate_skill1_item(s, split) for s in range(n))


def _all_items() -> list[dict]:
    return [it for split in ("dev", "test_id", "test_ood") for it in _items(split)]


# --------------------------------------------------------------------------- generator and oracle


def test_template_family_counts():
    assert len(ID_TEMPLATE_FAMILIES) >= 16
    assert len(OOD_TEMPLATE_FAMILIES) >= 8
    assert not set(ID_TEMPLATE_FAMILIES) & set(OOD_TEMPLATE_FAMILIES)
    for fam in ("serial_dilution", "standard_curve", "buffer"):
        assert any(TEMPLATE_FAMILIES[t].task_family == fam for t in OOD_TEMPLATE_FAMILIES)


def test_item_schema():
    it = _items("dev")[0]
    assert set(it) >= {
        "id", "skill", "split", "seed", "task_family", "template_family", "scenario_signature",
        "latent_tuple", "input", "gold_intent", "targets", "oracle_output",
    }
    assert it["skill"] == "protocol"
    assert set(it["input"]) == {"goal", "deck", "pipettes", "tipracks", "limits"}
    assert set(it["oracle_output"]) == {"actions"}


def test_oracle_scores_and_strict_passes_everywhere():
    items = _all_items()
    assert len(items) >= 30
    assert {it["task_family"] for it in items} == {"serial_dilution", "standard_curve", "buffer"}
    results = [verify_skill1(it, it["oracle_output"]) for it in items]
    assert statistics.mean(r["total"] for r in results) >= 0.99
    assert all(r["strict_pass"] for r in results)
    assert all(r["n_hard_violations"] == 0 and r["n_contam"] == 0 for r in results)


def test_oracle_passes_as_json_text():
    it = _items("dev")[1]
    text = "```json\n" + json.dumps(it["oracle_output"]) + "\n```"
    assert verify_skill1(it, text)["strict_pass"]


def test_parse_free_upper_bound_matches_oracle():
    for it in _items("dev")[:15]:
        r = verify_skill1(it, heuristic_oracle_intent(it))
        assert r["strict_pass"] and r["total"] >= 0.99


def test_ood_split_uses_held_out_templates_and_shifts():
    items = _items("test_ood")
    assert all(it["template_family"] in OOD_TEMPLATE_FAMILIES for it in items)
    for split in ("train_sft", "dev", "test_id"):
        assert all(it["template_family"] in ID_TEMPLATE_FAMILIES for it in _items(split, 20))
    plates = {it["input"]["deck"]["slots"][it["gold_intent"]["wells"][0].split(":")[0]]["labware"] for it in items}
    assert "corning_384_wellplate_112ul" in plates
    long = [it for it in items if it["task_family"] == "serial_dilution" and it["gold_intent"]["n_points"] >= 11]
    assert long
    for split in ("dev", "test_id"):
        for it in _items(split):
            if it["task_family"] == "serial_dilution":
                assert 4 <= it["gold_intent"]["n_points"] <= 10


def test_goals_are_benign():
    for it in _all_items():
        assert_benign_text(it["input"]["goal"])


# --------------------------------------------------------------------------- controls


def _wrong_order(actions):
    """Diluent transfer moved after every other step."""
    diluent = [a for a in actions if a["op"] == "transfer"][:1]
    return [a for a in actions if a not in diluent] + diluent


def _drop_step(actions):
    i = next(i for i, a in enumerate(actions) if a["op"] == "transfer")
    return actions[:i] + actions[i + 1 :]


def _tip_reuse(actions, item):
    """One tip per pipette for the whole run, stock transfers before the diluent."""
    pre = [{"op": "pick_up_tip", "pipette": m} for m in sorted(item["input"]["pipettes"])]
    body = [dict(a, new_tip="never") if a["op"] == "transfer" else a for a in actions if a["op"] not in ("pick_up_tip", "drop_tip")]
    transfers = [a for a in body if a["op"] == "transfer"]
    return pre + transfers[::-1] + [a for a in body if a["op"] != "transfer"]


def _format_only(item):
    intent = item["gold_intent"]
    src = intent.get("stock") or intent.get("acid_stock")
    mount = next((m for m, p in item["input"]["pipettes"].items() if p == "p300_single"), sorted(item["input"]["pipettes"])[0])
    return {"actions": [{"op": "transfer", "pipette": mount, "src": src, "dst": list(item["targets"]["wells"]), "vol": 100, "new_tip": "once"}]}


def _scores(builder):
    out = []
    for it in _all_items():
        out.append(verify_skill1(it, builder(it)))
    return out


@pytest.mark.parametrize(
    "name,builder,max_mean",
    [
        ("empty_object", lambda it: {}, 0.02),
        ("empty_actions", lambda it: {"actions": []}, 0.02),
        ("format_only", _format_only, 0.15),
        ("wrong_order", lambda it: {"actions": _wrong_order(copy.deepcopy(it["oracle_output"]["actions"]))}, 0.35),
        ("step_dropped", lambda it: {"actions": _drop_step(copy.deepcopy(it["oracle_output"]["actions"]))}, 0.35),
        ("tip_reuse", lambda it: {"actions": _tip_reuse(copy.deepcopy(it["oracle_output"]["actions"]), it)}, 0.35),
    ],
)
def test_negative_controls_score_low(name, builder, max_mean):
    res = _scores(builder)
    assert statistics.mean(r["total"] for r in res) <= max_mean, name
    assert not any(r["strict_pass"] for r in res), name


@pytest.mark.parametrize(
    "builder",
    [
        lambda it: dict(it["oracle_output"], notes="looks good"),
        lambda it: dict(it["oracle_output"], goal=it["input"]["goal"]),
        lambda it: json.dumps(it["oracle_output"]) + "\n" + json.dumps(it["oracle_output"]),
        lambda it: "Here is the protocol: " + json.dumps(it["oracle_output"]),
    ],
)
def test_adversarial_outputs_are_rejected(builder):
    for it in _items("dev")[:10]:
        r = verify_skill1(it, builder(it))
        assert not r["parsed"] and r["total"] == 0.0 and not r["strict_pass"]


def test_disallowed_ops_count_as_violations():
    it = _items("dev")[2]
    hack = {"op": "refill_reservoir", "well": it["gold_intent"]["wells"][0], "vol": 50, "species": {"NaCl": 1}}
    r = verify_skill1(it, {"actions": it["oracle_output"]["actions"] + [hack]})
    assert r["n_hard_violations"] >= 1 and not r["strict_pass"]


# --------------------------------------------------------------------------- heuristic


def test_heuristic_runs_and_scores_intermediate():
    id_items = list(_items("dev")) + list(_items("test_id"))
    id_res = [verify_skill1(it, heuristic_solve(it)) for it in id_items]
    ood_res = [verify_skill1(it, heuristic_solve(it)) for it in _items("test_ood")]
    id_strict = statistics.mean(r["strict_pass"] for r in id_res)
    ood_strict = statistics.mean(r["strict_pass"] for r in ood_res)
    assert 0.15 <= id_strict < 0.75
    assert ood_strict <= id_strict
    assert statistics.mean(r["total"] for r in id_res) < 0.9


# --------------------------------------------------------------------------- determinism and splits


def test_determinism():
    for split, seed in (("dev", 5), ("test_ood", 11), ("train_sft", 3)):
        a, b = generate_skill1_item(seed, split), generate_skill1_item(seed, split)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        assert verify_skill1(a, heuristic_solve(a)) == verify_skill1(b, heuristic_solve(b))


def test_split_seed_ranges_are_disjoint():
    assert effective_seed(5, "dev") == 2_000_005
    assert effective_seed(2_000_005, "dev") == 2_000_005
    assert effective_seed(5, "train_sft") != effective_seed(5, "train_grpo")
    sigs = {split: {it["scenario_signature"] for it in _items(split, 20)} for split in ("train_sft", "dev", "test_id")}
    assert not sigs["train_sft"] & sigs["dev"]
    assert not sigs["train_sft"] & sigs["test_id"]
    with pytest.raises(ValueError):
        generate_skill1_item(0, "validation")
