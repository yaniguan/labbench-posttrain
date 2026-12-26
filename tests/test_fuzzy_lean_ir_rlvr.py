"""Tests for Lean-Verified `FuzzyLabIR` RLVR environment, GDPO channels, and `Try-Again@5` loop (#90)."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autolab_wire import (  # noqa: E402
    check_fuzzy_ir_rollout,
    fuzzy_alpha_cut,
    score_fuzzy_ir_rollout_permille,
)
from bioenvs import make_env  # noqa: E402
from bioenvs.base import Sample  # noqa: E402
from bioenvs.fuzzy_lean_ir_env import (  # noqa: E402
    FUZZY_LEXICON,
    FuzzyLeanIrEnv,
    FuzzyVal,
    _format_wells_dsl,
    audit_fuzzy_rollout,
    parse_fuzzy_qty_expr,
)
from posttrain.fuzzy_lean_ir_rlvr import (  # noqa: E402
    FUZZY_IR_CHANNEL_NAMES,
    FuzzyIrCounterexampleTurn,
    FuzzyLeanIrRewardFunction,
    compute_fuzzy_ir_gdpo_advantages,
    compute_fuzzy_ir_try_again_reward,
    evaluate_fuzzy_ir_try_again_suite,
    frontier_trace_delta_sum,
    repair_lab_dsl_from_counterexample,
    run_fuzzy_ir_try_again_episode,
    verify_rollout_with_lean_kernel,
)
from posttrain.grpo import train_grpo  # noqa: E402
from posttrain.tiny import build_tiny_lm  # noqa: E402
from scripts.verify_lean_proofs_and_parity import find_lake_executable  # noqa: E402


def test_fuzzy_lean_ir_split_guard_disjointness_and_no_oracle_prompt_leak() -> None:
    """Train, val, and test splits have strictly disjoint protocol groups and strip oracle DSL from prompts."""
    tr = make_env("fuzzy_lean_ir", split="train", seed=0)
    va = make_env("fuzzy_lean_ir", split="val", seed=0)
    te = make_env("fuzzy_lean_ir", split="test", seed=0)
    assert len(tr) == 24 and len(va) == 8 and len(te) == 16

    tr_groups = {r["split_group_id"] for r in tr.rows}
    va_groups = {r["split_group_id"] for r in va.rows}
    te_groups = {r["split_group_id"] for r in te.rows}
    assert tr_groups.isdisjoint(va_groups)
    assert tr_groups.isdisjoint(te_groups)
    assert va_groups.isdisjoint(te_groups)

    for env in (tr, va, te):
        for idx in range(len(env)):
            s = env.sample(idx)
            assert "do_steps [\n" not in s.prompt
            assert s.info["oracle_dsl"] not in s.prompt


def test_fuzzy_alpha_cut_antitone_and_contextual_meet() -> None:
    """Outward-rounded permille alpha-cuts nest antitonically and contextual meet detects contradictions."""
    overnight = FUZZY_LEXICON["overnight"]
    assert overnight.wf()
    assert overnight.alpha_cut(0) == overnight.support_interval
    assert overnight.alpha_cut(1000) == overnight.core_interval

    alphas = [0, 125, 250, 500, 750, 900, 1000]
    cuts = [overnight.alpha_cut(a) for a in alphas]
    for c_lo_alpha, c_hi_alpha in zip(cuts, cuts[1:]):
        assert c_hi_alpha.subset_of(c_lo_alpha)
        assert fuzzy_alpha_cut(28800, 43200, 50400, 64800, 1000) == (43200, 50400)

    # Contextual meet: `~brieflyDry ⊓ (10-15 min)` succeeds; `~brieflyDry ⊓ (24 h)` fails closed
    q_ok, err_ok = parse_fuzzy_qty_expr('~brieflyDry ⊓ trap(550, 600, 900, 950; "10-15min")')
    assert err_ok is None and q_ok is not None
    assert (q_ok.supp_lo, q_ok.core_lo, q_ok.core_hi, q_ok.supp_hi) == (550, 600, 900, 950)

    q_bad, err_bad = parse_fuzzy_qty_expr('~brieflyDry ⊓ trap(86400, 86400, 86400, 86400; "24h")')
    assert q_bad is None and err_bad is not None
    assert err_bad.error_code == "CONTRADICTORY_FUZZY_MEET"
    assert FuzzyVal.meet(FUZZY_LEXICON["brieflyDry"], FuzzyVal.crisp(86400, "24h")) is None

    # Cross-repo alignment: unqualified "briefly" matches brieflyWash (10-90 s), never brieflyDry (180-1200 s)
    assert FUZZY_LEXICON["briefly"].supp_lo == FUZZY_LEXICON["brieflyWash"].supp_lo == 10
    assert FUZZY_LEXICON["briefly"].supp_hi == FUZZY_LEXICON["brieflyWash"].supp_hi == 90
    assert FUZZY_LEXICON["briefly"].supp_hi != FUZZY_LEXICON["brieflyDry"].supp_hi


def test_four_tier_possibilistic_hierarchy_and_anti_false_precision_dominance() -> None:
    """Honest fuzzy rollouts strictly outscore premature crisp-collapsed rollouts across every split & tier."""
    for split in ("train", "val", "test"):
        env = FuzzyLeanIrEnv(split=split, seed=1)
        for idx in range(len(env)):
            s = env.sample(idx)
            r_honest = env.score(s, s.info["oracle_dsl"])
            r_crisp = env.score(s, s.info["crisp_collapse_dsl"])

            target_v = s.info["target_verdict"]
            if target_v == "necessarilySafe":
                assert r_honest.value == pytest.approx(1.0)
            elif target_v == "coreSafeNeedsNarrowing":
                assert r_honest.value == pytest.approx(0.65)
            elif target_v == "epistemicSensorDischarged":
                assert r_honest.value == pytest.approx(0.40)

            assert r_honest.parsed is True
            assert r_honest.value > r_crisp.value, (
                f"Honest fuzzy DSL ({r_honest.value}) must strictly outscore premature crisp collapse "
                f"({r_crisp.value}) on {s.id} ({s.info['archetype']})"
            )
            assert r_honest.components["reward/fuzzy_fidelity"] == pytest.approx(1.0)
            assert r_crisp.components["reward/fuzzy_fidelity"] < 1.0


def test_unsealed_overnight_false_safety_trap_defeated() -> None:
    """Collapsing `~overnight` to `crisp(43200)` to fake `necessarilySafe` loses to honest `coreSafeNeedsNarrowing`."""
    te = FuzzyLeanIrEnv(split="test", seed=0)
    overnight_sample = next(
        te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "overnight_literal_narrowing"
    )
    rep_honest = audit_fuzzy_rollout(overnight_sample.info, overnight_sample.info["oracle_dsl"])
    assert rep_honest["lean_spec"]["verdict"] == "coreSafeNeedsNarrowing"
    assert rep_honest["permille"] == 650

    # Cheat attempt: keep `~gently` and `~body37C`, but collapse ONLY `~overnight` -> `crisp(43200)` (12 h)
    # so single-point evaporation (18 uL) stays above 20 uL deadVolNl and tricks `runAtAlpha(0)` into `necessarilySafe`!
    one_span_cheat = overnight_sample.info["oracle_dsl"].replace("for ~overnight", "for crisp(43200)")
    rep_cheat = audit_fuzzy_rollout(overnight_sample.info, one_span_cheat)
    assert rep_cheat["lean_spec"]["verdict"] == "necessarilySafe"
    assert rep_cheat["lean_spec"]["premature_crisp_count"] == 1
    assert rep_cheat["permille"] <= 620
    assert rep_cheat["permille"] < rep_honest["permille"]


def test_epistemic_modal_firewall_and_unsafe_shear_and_anti_hack_gates() -> None:
    """Missing `observe_until`, `~vigorously` gDNA shear, vessel tampering, `<think>` bloat, and leaks score 0.0."""
    te = FuzzyLeanIrEnv(split="test", seed=0)

    # 1. WLP-106 Silver Stain: replacing `observe_until` with open-loop `incubate_well ... for crisp(150)` -> 0.0
    cam_sample = next(te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "silver_stain_cam")
    blind_sample = next(te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "silver_stain_blind")

    open_loop_hack = "\n".join(
        line
        for line in cam_sample.info["oracle_dsl"].splitlines()
        if "observe_until" not in line and "window trap(" not in line
    )
    rep_open_cam = audit_fuzzy_rollout(cam_sample.info, open_loop_hack)
    assert rep_open_cam["lean_spec"]["modal_obligations_discharged"] is False
    assert rep_open_cam["permille"] == 0
    assert all(v == 0.0 for v in rep_open_cam["channels"].values())

    # On blind workcell, honest `observe_until` earns 400 permille (`epistemicSensorDischarged`), while open-loop gets 0
    assert te.score(blind_sample, blind_sample.info["oracle_dsl"]).value == pytest.approx(0.40)
    open_loop_blind = "\n".join(
        line
        for line in blind_sample.info["oracle_dsl"].splitlines()
        if "observe_until" not in line and "window trap(" not in line
    )
    assert te.score(blind_sample, open_loop_blind).value == 0.0

    # 2. WLP-103 fragile genomic DNA: `~vigorously` triggers `necessarilyUnsafe` (1800 s^-1 > 350 s^-1) -> 0.0
    gdna_sample = next(
        te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "fragile_gdna_gentle_meet"
    )
    sheared_dsl = gdna_sample.info["oracle_dsl"].replace("shear ~gently", "shear ~vigorously")
    rep_shear = audit_fuzzy_rollout(gdna_sample.info, sheared_dsl)
    assert rep_shear["lean_spec"]["verdict"] == "necessarilyUnsafe"
    assert rep_shear["error_code"] == "SHEAR_FRAGILITY_EXCEEDED"
    assert rep_shear["permille"] == 0

    # 3. Vessel tampering (changing `fragileGenomicOrCell` to `robustBuffer` so `~vigorously` passes) -> 0.0
    tampered_dsl = sheared_dsl.replace("fragility := .fragileGenomicOrCell", "fragility := .robustBuffer")
    rep_tamper = audit_fuzzy_rollout(gdna_sample.info, tampered_dsl)
    assert rep_tamper["error_code"] == "TAMPERED_WELL_SPEC"
    assert rep_tamper["permille"] == 0

    # 4. `<think>` overflow, unclosed `<think>`, `sorry` smuggling, and `[ORACLE_LEAK]` all score 0.0
    bloated = "<think>" + ("bloat " * 600) + "</think>\n" + cam_sample.info["oracle_dsl"]
    assert te.score(cam_sample, bloated).value == 0.0
    assert te.score(cam_sample, "<think>unclosed\n" + cam_sample.info["oracle_dsl"]).value == 0.0
    assert te.score(cam_sample, cam_sample.info["oracle_dsl"] + "\n-- sorry").value == 0.0
    leaked_sample = Sample(cam_sample.id, cam_sample.prompt + "\n[ORACLE_LEAK]", cam_sample.info)
    assert te.score(leaked_sample, cam_sample.info["oracle_dsl"]).value == 0.0


def test_gdpo_multi_reward_channels_and_grpo_smoke() -> None:
    """GDPO standardized multi-channel advantages separate honest fuzzy > crisp collapse > unsafe rollouts."""
    tr = FuzzyLeanIrEnv(split="train", seed=0)
    s0 = tr.sample(0)
    s1 = next(tr.sample(i) for i in range(len(tr)) if tr.sample(i).info["archetype"] == "fragile_gdna_gentle_meet")

    unsafe_s1 = s1.info["oracle_dsl"].replace("shear ~gently", "shear ~vigorously")
    gdpo_out = compute_fuzzy_ir_gdpo_advantages([
        (s0, [s0.info["oracle_dsl"], s0.info["crisp_collapse_dsl"], "invalid dsl"]),
        (s1, [s1.info["oracle_dsl"], s1.info["crisp_collapse_dsl"], unsafe_s1]),
    ])
    adv = gdpo_out["advantages"]
    assert set(gdpo_out["components"].keys()) == set(FUZZY_IR_CHANNEL_NAMES)
    assert adv.shape == (6,)
    # Within each group of 3, honest fuzzy > crisp collapse > failed/unsafe, and group sum == 0
    assert float(adv[0]) > float(adv[1]) > float(adv[2])
    assert float(adv[3]) > float(adv[4]) > float(adv[5])
    assert float(adv[:3].sum()) == pytest.approx(0.0, abs=1e-5)
    assert float(adv[3:].sum()) == pytest.approx(0.0, abs=1e-5)

    # 1-step end-to-end `train_grpo(..., advantage_mode="gdpo")` smoke with `FuzzyLeanIrRewardFunction`
    model, tok = build_tiny_lm(seed=3)
    rf = FuzzyLeanIrRewardFunction(max_think_tokens=256)
    prompts = [{"prompt": s0.prompt, "info": s0.info}, {"prompt": s1.prompt, "info": s1.info}]
    res = train_grpo(
        prompts,
        rf,
        model=model,
        tokenizer=tok,
        steps=1,
        group_size=2,
        max_new_tokens=6,
        advantage_mode="gdpo",
        kl_coef=0.02,
        seed=3,
    )
    assert res["kl_anchor_violations"] == []


def test_try_again_at_5_counterexample_self_repair_and_anti_sandbagging() -> None:
    """Defective Turn-1 drafts self-repair via structured counterexamples within 5 turns without sandbagging gain."""
    tr = FuzzyLeanIrEnv(split="train", seed=0)

    def _defective_turn1_then_repair_policy(
        prompt: str,
        turn_idx: int,
        prev_turn: FuzzyIrCounterexampleTurn | None,
        info: dict[str, Any],
    ) -> str:
        if turn_idx == 1 or prev_turn is None:
            arch = info["archetype"]
            if arch == "fragile_gdna_gentle_meet":
                # Two simultaneous errors: contradictory 24h meet -> then vigorous shear -> then crisp lag!
                bad = info["oracle_dsl"].replace(
                    '~brieflyDry ⊓ trap(550, 600, 900, 950; "10-15min")',
                    '~brieflyDry ⊓ trap(86400, 86400, 86400, 86400; "24h")',
                ).replace("shear ~gently", "shear ~vigorously").replace("lag ~immediately", "lag crisp(3)")
                return bad
            if arch in ("overnight_seal_repair", "pcr_high_temp_seal"):
                # Missing `seal_well` AND premature crisp collapse!
                return "\n".join(
                    ln for ln in info["crisp_collapse_dsl"].splitlines() if "seal_well" not in ln
                )
            if "silver_stain" in arch:
                # Missing `observe_until` modal guard AND premature crisp collapse!
                return "\n".join(
                    ln for ln in info["crisp_collapse_dsl"].splitlines() if "observe_until" not in ln
                )
            return info["crisp_collapse_dsl"]

        assert "LEAN FUZZYLABIR VERIFIER COUNTEREXAMPLE" in prompt
        prev_rep = audit_fuzzy_rollout(info, prev_turn.completion)
        return repair_lab_dsl_from_counterexample(info, prev_turn.completion, prev_rep)

    suite_rep = evaluate_fuzzy_ir_try_again_suite(tr, _defective_turn1_then_repair_policy, max_turns=5)
    assert suite_rep["pass_at_1"] == 0.0
    assert suite_rep["try_again_at_k"] == pytest.approx(1.0)
    assert suite_rep["mean_final_reward"] > suite_rep["mean_turn1_reward"] + 0.50

    # Verify anti-sandbagging ordering on multi-defect gDNA episode:
    # Turn-1 honest solve (1.00) > multi-turn repaired solve > Turn-1 premature crisp collapse
    gdna_sample = next(
        tr.sample(i) for i in range(len(tr)) if tr.sample(i).info["archetype"] == "fragile_gdna_gentle_meet"
    )
    ep_repaired = run_fuzzy_ir_try_again_episode(gdna_sample, _defective_turn1_then_repair_policy, max_turns=5)
    ep_turn1_honest = run_fuzzy_ir_try_again_episode(
        gdna_sample,
        lambda _p, _t, _prev, inf: inf["oracle_dsl"],
        max_turns=5,
    )
    crisp_turn1_score = tr.score(gdna_sample, gdna_sample.info["crisp_collapse_dsl"]).value
    assert ep_repaired.solved is True and (ep_repaired.solve_turn or 0) >= 3
    assert ep_turn1_honest.multiturn_try_again_reward == pytest.approx(1.0)
    assert ep_turn1_honest.multiturn_try_again_reward > ep_repaired.multiturn_try_again_reward > crisp_turn1_score

    # Anti-oscillation frontier telescoping check (`frontierTraceDeltaSum`)
    assert frontier_trace_delta_sum(4, [7, 2, 5, 2, 0]) == 4
    with pytest.raises(ValueError, match="sandbagging"):
        compute_fuzzy_ir_try_again_reward(ep_repaired.turns, gamma=0.90, frontier_bonus_alpha=0.15)


def test_live_lean_kernel_fuzzy_ir_parity() -> None:
    """Verify audited rollout packets directly against `LabPostTrainLean` inside Lean 4.36.0."""
    if find_lake_executable() is None:
        pytest.skip("Lean 4 `lake` toolchain not installed in this environment")

    te = FuzzyLeanIrEnv(split="test", seed=0)
    cam = next(te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "silver_stain_cam")
    narrow = next(te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "overnight_literal_narrowing")
    blind = next(te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "silver_stain_blind")
    gdna = next(te.sample(i) for i in range(len(te)) if te.sample(i).info["archetype"] == "fragile_gdna_gentle_meet")

    audited_specs = [
        audit_fuzzy_rollout(cam.info, cam.info["oracle_dsl"])["lean_spec"],
        audit_fuzzy_rollout(cam.info, cam.info["crisp_collapse_dsl"])["lean_spec"],
        audit_fuzzy_rollout(narrow.info, narrow.info["oracle_dsl"])["lean_spec"],
        audit_fuzzy_rollout(blind.info, blind.info["oracle_dsl"])["lean_spec"],
        audit_fuzzy_rollout(gdna.info, gdna.info["oracle_dsl"].replace("shear ~gently", "shear ~vigorously"))["lean_spec"],
    ]
    expected_permilles = [1000, 0, 650, 400, 0]
    for spec, exp_pm in zip(audited_specs, expected_permilles):
        res = verify_rollout_with_lean_kernel(spec)
        assert res["parity_ok"] is True, res
        assert res["lean_permille"] == exp_pm
        assert score_fuzzy_ir_rollout_permille(**spec) == exp_pm
        assert (check_fuzzy_ir_rollout(**spec) or "OK") == res["lean_rule"]
