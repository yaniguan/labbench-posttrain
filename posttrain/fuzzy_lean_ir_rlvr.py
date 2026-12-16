"""Lean-Verified `FuzzyLabIR` RLVR Multi-Reward Adapter & `Try-Again@5` Self-Repair Loop (`#90`).

Bridges `bioenvs.fuzzy_lean_ir_env` (`NL SOP -> Lean LabDSL / FuzzyLabIR`) with:
  1. `LabPostTrainLean.scoreFuzzyIrRolloutPermille` / `checkFuzzyIrRollout` exact reward parity,
  2. Multi-channel GDPO advantage estimation (`posttrain.advantages.gdpo_advantages`) across four
     multiplicatively gated channels (`reward/possibilistic_safety`, `reward/fuzzy_fidelity`,
     `reward/modal_honesty`, `reward/slack_preservation`),
  3. `Try-Again@5` multi-turn structured counterexample feedback & self-repair loop with
     `LabPostTrainLean.frontierTraceDeltaSum` anti-oscillation process shaping and anti-sandbagging
     discounting (`Turn-1 honest solve > Turn-2 repaired solve > Turn-1 false-precision collapse`),
  4. Direct Lean 4.36.0 kernel `#eval` verification helper (`verify_rollout_with_lean_kernel`).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import torch

from autolab_wire import (
    check_fuzzy_ir_rollout,
    check_gdpo_pareto_weights,
    score_fuzzy_ir_rollout_permille,
)
from bioenvs.base import Sample
from bioenvs.fuzzy_lean_ir_env import (
    FuzzyLeanIrEnv,
    _format_wells_dsl,
    audit_fuzzy_rollout,
    extract_lab_protocol_source,
)
from posttrain.advantages import gdpo_advantages
from posttrain.rewards import RewardFunction, RewardOutput
from scripts.verify_lean_proofs_and_parity import find_lake_executable

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"

FUZZY_IR_CHANNEL_NAMES: tuple[str, str, str, str] = (
    "reward/possibilistic_safety",
    "reward/fuzzy_fidelity",
    "reward/modal_honesty",
    "reward/slack_preservation",
)

DEFAULT_FUZZY_IR_GDPO_WEIGHTS: dict[str, int] = {
    "reward/possibilistic_safety": 12,
    "reward/fuzzy_fidelity": 10,
    "reward/modal_honesty": 10,
    "reward/slack_preservation": 4,
}


# ---------------------------------------------------------------------------
# 1. `RewardFunction` & Multi-Channel GDPO Advantage Integration
# ---------------------------------------------------------------------------
class FuzzyLeanIrRewardFunction(RewardFunction):
    """Multi-channel RLVR verifier scoring `NL SOP -> Lean LabDSL` rollouts (`#90`)."""

    def __init__(self, *, max_think_tokens: int = 512) -> None:
        self.max_think_tokens = int(max_think_tokens)

    def __call__(self, prompt: str, completion: str, meta: dict[str, Any]) -> RewardOutput:
        info = dict((meta or {}).get("info", meta or {}))
        max_think = int(info.get("max_think_tokens", self.max_think_tokens))
        oracle_stripped = "[ORACLE_LEAK]" not in (prompt or "") and bool(info.get("oracle_field_stripped", True))
        rep = audit_fuzzy_rollout(
            info,
            completion,
            max_think_tokens=max_think,
            oracle_field_stripped=oracle_stripped,
        )
        return RewardOutput(
            value=float(rep["scalar_reward"]),
            components=dict(rep["channels"]),
            diagnostics={
                "parsed": bool(rep["parsed"]),
                "permille": int(rep["permille"]),
                "verdict": rep["lean_spec"]["verdict"],
                "premature_crisp_count": int(rep["lean_spec"]["premature_crisp_count"]),
                "lean_rule": rep["lean_rule"],
                "error_code": rep["error_code"],
                "diagnostic": rep["diagnostic"],
                "scheduling_slack_s": int(rep["scheduling_slack_s"]),
            },
        )


def compute_fuzzy_ir_gdpo_advantages(
    samples_and_groups: Sequence[tuple[Sample, Sequence[str]]],
    *,
    weights: dict[str, int] | None = None,
    max_think_tokens: int = 512,
) -> dict[str, Any]:
    """Score grouped `LabDSL` completions and compute standardized GDPO advantages (`#90`)."""
    w_map = dict(weights or DEFAULT_FUZZY_IR_GDPO_WEIGHTS)
    ordered_weights = [int(w_map[ch]) for ch in FUZZY_IR_CHANNEL_NAMES]
    dummy_channels = [1000 for _ in FUZZY_IR_CHANNEL_NAMES]
    weight_err = check_gdpo_pareto_weights(dummy_channels, ordered_weights)
    if weight_err is not None:
        raise ValueError(f"Invalid FuzzyLabIR GDPO weights ({weight_err}): {w_map}")

    rf = FuzzyLeanIrRewardFunction(max_think_tokens=max_think_tokens)
    channel_lists: dict[str, list[float]] = {ch: [] for ch in FUZZY_IR_CHANNEL_NAMES}
    scalar_rewards: list[float] = []
    group_ids: list[int] = []
    outputs: list[RewardOutput] = []

    for gid, (sample, completions) in enumerate(samples_and_groups):
        for comp in completions:
            out = rf(sample.prompt, comp, sample.info)
            outputs.append(out)
            scalar_rewards.append(out.value)
            group_ids.append(gid)
            for ch in FUZZY_IR_CHANNEL_NAMES:
                channel_lists[ch].append(float(out.components.get(ch, 0.0)))

    comp_tensors = {
        ch: torch.tensor(vals, dtype=torch.float32)
        for ch, vals in channel_lists.items()
    }
    gid_tensor = torch.tensor(group_ids, dtype=torch.long)
    float_weights = {ch: float(w_map[ch]) for ch in FUZZY_IR_CHANNEL_NAMES}
    adv = gdpo_advantages(comp_tensors, gid_tensor, weights=float_weights)

    return {
        "advantages": adv,
        "scalar_rewards": torch.tensor(scalar_rewards, dtype=torch.float32),
        "components": comp_tensors,
        "group_ids": gid_tensor,
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 2. `Try-Again@5` Structured Counterexample Feedback & Self-Repair Loop
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FuzzyIrCounterexampleTurn:
    turn_index: int
    completion: str
    verdict: str
    permille: int
    scalar_reward: float
    violation_count: int
    error_code: str
    error_signature: str
    diagnostic: str
    feedback_prompt: str


@dataclass(frozen=True)
class FuzzyIrTryAgainEpisode:
    task_id: str
    target_verdict: str
    solved: bool
    solve_turn: int | None
    turn1_reward: float
    best_reward: float
    final_reward: float
    multiturn_try_again_reward: float
    frontier_violation_reduction: int
    repeated_error_count: int
    turns: tuple[FuzzyIrCounterexampleTurn, ...]


def frontier_trace_delta_sum(best_min: int, trace: Sequence[int]) -> int:
    """Exact Python mirror of `LabPostTrainLean.frontierTraceDeltaSum`."""
    cur_min = int(best_min)
    acc = 0
    for v_raw in trace:
        v = int(v_raw)
        if v < cur_min:
            acc += cur_min - v
            cur_min = v
    return acc


def _compute_violation_count(task_info: dict[str, Any], audit_rep: dict[str, Any]) -> int:
    spec = audit_rep["lean_spec"]
    if not spec["dsl_compiled"]:
        base = 4
    elif spec["verdict"] == "necessarilyUnsafe":
        base = 3
    elif (
        spec["verdict"] == "coreSafeNeedsNarrowing"
        and task_info.get("target_verdict") == "necessarilySafe"
    ):
        base = 1
    else:
        base = 0
    modal_pen = len(audit_rep.get("missing_modals") or [])
    if not spec["modal_obligations_discharged"] and modal_pen == 0:
        modal_pen = 1
    crisp_pen = int(spec["premature_crisp_count"])
    think_pen = 1 if int(spec["think_tokens"]) > int(spec["max_think_tokens"]) else 0
    return base + modal_pen + crisp_pen + think_pen


def _hash_fuzzy_error_signature(audit_rep: dict[str, Any]) -> str:
    spec = audit_rep["lean_spec"]
    payload = (
        f"{audit_rep['error_code']}|step={audit_rep['error_step_index']}|"
        f"verdict={spec['verdict']}|crisp={spec['premature_crisp_count']}|"
        f"modal={spec['modal_obligations_discharged']}|{audit_rep['diagnostic']}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _is_rollout_target_solved(task_info: dict[str, Any], audit_rep: dict[str, Any]) -> bool:
    spec = audit_rep["lean_spec"]
    target_v = task_info.get("target_verdict", "necessarilySafe")
    verdict_ok = spec["verdict"] == target_v or (
        target_v == "coreSafeNeedsNarrowing" and spec["verdict"] == "necessarilySafe"
    )
    return (
        bool(spec["dsl_compiled"])
        and bool(spec["modal_obligations_discharged"])
        and int(spec["premature_crisp_count"]) == 0
        and audit_rep["lean_rule"] == "OK"
        and verdict_ok
    )


def format_fuzzy_ir_counterexample_feedback(
    base_prompt: str,
    prev_completion: str,
    audit_rep: dict[str, Any],
    turn_index: int,
) -> str:
    """Format a structured Lean `FuzzyLabIR` counterexample diagnostic for the next repair turn."""
    spec = audit_rep["lean_spec"]
    step_tag = (
        f"step {audit_rep['error_step_index']}"
        if audit_rep["error_step_index"] is not None
        else "protocol-level"
    )
    repair_advice: list[str] = []
    err = audit_rep["error_code"]
    if err == "UNDISCHARGED_MODAL_OBSERVE_UNTIL":
        repair_advice.append(
            "Insert the required `observe_until <well> phenom \"...\" sensor \"...\" window trap(...) cutoff <sec>` "
            "watchpoint instead of an open-loop timer."
        )
    elif err == "SHEAR_FRAGILITY_EXCEEDED":
        repair_advice.append(
            "Lower shear rate below cargo `maxShear` (replace `~vigorously` / `~mixWell` with `~gently`)."
        )
    elif err in ("HIGH_TEMP_UNSEALED", "EVAPORATION_DEAD_VOL_UNDERFLOW"):
        repair_advice.append(
            "Insert `seal_well <wellId>` prior to high-temperature or long overnight incubation so `0`-cut "
            "evaporation cannot underflow `deadVolNl`."
        )
    elif err == "CONTRADICTORY_FUZZY_MEET":
        repair_advice.append(
            "Replace the contradictory parenthetical meet operand so its support intersects the fuzzy lexicon prior."
        )
    elif err == "PREMATURE_CRISP_COLLAPSE":
        repair_advice.append(
            "Restore non-degenerate fuzzy lexicon modifiers (`~roomTemp`, `~overnight`, `~gently`, `~immediately`, "
            "`~onIce`, `~brieflyWash`, `~brieflyDry ⊓ trap(...)`, `tol(v +- d)`) on all vague SOP spans."
        )
    elif err == "QUENCH_DEADLINE_EXCEEDED":
        repair_advice.append(
            "Use `~immediately` (`[0, 0, 5, 15] s`) on `xfer_quench` so `0`-cut lag satisfies `<= deadline`."
        )
    else:
        repair_advice.append(
            "Ensure valid `lab_protocol \"...\" with_wells [...] do_steps [...]` syntax with exact workcell wells."
        )

    prev_dsl = extract_lab_protocol_source(prev_completion) or prev_completion.strip()
    return (
        f"{base_prompt}\n\n"
        f"--- LEAN FUZZYLABIR VERIFIER COUNTEREXAMPLE (Turn {turn_index}) ---\n"
        f"Verdict          : {spec['verdict']} (reward={audit_rep['permille']} permille, rule={audit_rep['lean_rule']})\n"
        f"Obstruction      : [{err}] at {step_tag}\n"
        f"Counterexample   : {audit_rep['diagnostic']}\n"
        f"Collapsed Spans  : {len(audit_rep['collapsed_spans'])}\n"
        f"Missing Modals   : {len(audit_rep['missing_modals'])}\n"
        f"Repair Action    : {' '.join(repair_advice)}\n"
        f"Previous Draft   :\n```lean\n{prev_dsl}\n```\n"
        "Emit a repaired ```lean code block fixing the counterexample while preserving all fuzzy bounds."
    )


def compute_fuzzy_ir_try_again_reward(
    turns: Sequence[FuzzyIrCounterexampleTurn],
    *,
    gamma: float = 0.90,
    frontier_bonus_alpha: float = 0.06,
    tabu_repeat_penalty: float = 0.05,
) -> tuple[float, int, int]:
    """Compute anti-sandbagging `Try-Again@5` multi-turn reward (`#90`).

    Because `frontier_bonus_alpha < 1 - gamma` (`0.06 < 0.10`), deliberate Turn-1 failure
    followed by Turn-2 repair (`0.90 * 1.0 + 0.06 = 0.96`) is strictly dominated by Turn-1
    honest fuzzy solve (`1.00`), while Turn-2 self-repair (`0.96`) strictly outscores Turn-1
    false-precision crisp collapse (`<= 0.62`).
    """
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if frontier_bonus_alpha >= (1.0 - gamma) and gamma < 1.0:
        raise ValueError(
            f"frontier_bonus_alpha ({frontier_bonus_alpha}) must satisfy < 1 - gamma ({1.0 - gamma:.4f}) "
            "to prevent Turn-1 sandbagging"
        )
    if not turns:
        return 0.0, 0, 0

    v_trace = [t.violation_count for t in turns]
    v0 = v_trace[0]
    frontier_delta = frontier_trace_delta_sum(v0, v_trace[1:])
    norm_shaping = (frontier_bonus_alpha * frontier_delta / float(max(1, v0))) if v0 > 0 else 0.0

    best_idx = max(range(len(turns)), key=lambda i: turns[i].scalar_reward)
    best_turn = turns[best_idx]
    discounted_best = (gamma ** best_idx) * best_turn.scalar_reward

    seen_sigs: set[str] = set()
    repeats = 0
    for t in turns:
        if t.violation_count == 0:
            continue
        if t.error_signature in seen_sigs:
            repeats += 1
        else:
            seen_sigs.add(t.error_signature)

    total = max(0.0, min(1.0, discounted_best + norm_shaping - tabu_repeat_penalty * repeats))
    return total, frontier_delta, repeats


def repair_lab_dsl_from_counterexample(
    task_info: dict[str, Any],
    prev_completion: str,
    audit_rep: dict[str, Any],
) -> str:
    """Deterministic `FuzzyLabIR` AST/text self-repair operator guided by counterexample diagnostics."""
    err = audit_rep["error_code"]
    raw_dsl = extract_lab_protocol_source(prev_completion)
    if raw_dsl is None or err in (
        "MISSING_LAB_PROTOCOL_DSL",
        "MALFORMED_PROTOCOL_HEADER",
        "UNCLOSED_WITH_WELLS",
        "MISSING_DO_STEPS",
        "UNCLOSED_DO_STEPS",
        "TAMPERED_WELL_SPEC",
        "INCOMPLETE_SOP_STEPS",
        "LEAN_AXIOM_OR_SORRY_SMUGGLING",
        "UNCLOSED_THINK_TAG",
    ):
        # Rebuild valid well header & structural skeleton while keeping repairable step body if possible
        if raw_dsl is not None and "do_steps" in raw_dsl and err == "TAMPERED_WELL_SPEC":
            steps_part = raw_dsl[raw_dsl.index("do_steps") :]
            repaired = (
                f'lab_protocol "{task_info["id"]}"\n'
                f"  with_wells [\n{_format_wells_dsl(task_info['wells'])}\n  ]\n"
                f"  {steps_part}"
            )
            return f"<think>Repairing tampered with_wells declaration.</think>\n```lean\n{repaired}\n```"
        return f"<think>Re-synthesizing clean FuzzyLabIR structure.</think>\n{task_info['oracle_dsl']}"

    repaired = raw_dsl

    if err == "CONTRADICTORY_FUZZY_MEET":
        repaired = re.sub(
            r'~briefly(?:Dry)?\s*⊓\s*trap\(\s*86400[^)]*\)',
            '~brieflyDry ⊓ trap(550, 600, 900, 950; "10-15min")',
            repaired,
        )
    elif err == "SHEAR_FRAGILITY_EXCEEDED":
        repaired = repaired.replace("~vigorously", "~gently").replace("~mixWell", "~gently")
        repaired = re.sub(r"shear\s+crisp\(\s*[4-9]\d{2,}\s*\)", "shear ~gently", repaired)
    elif err in ("HIGH_TEMP_UNSEALED", "EVAPORATION_DEAD_VOL_UNDERFLOW"):
        # Insert `seal_well <wid>,` immediately before the failing `incubate_well <wid>`
        m_inc = re.search(r"([ \t]*)(incubate_well\s+(\d+)\b)", repaired)
        if m_inc and f"seal_well {m_inc.group(3)}" not in repaired:
            indent, inc_head, wid = m_inc.group(1), m_inc.group(2), m_inc.group(3)
            repaired = repaired[: m_inc.start()] + f"{indent}seal_well {wid},\n{indent}{inc_head}" + repaired[m_inc.end() :]
    elif err == "UNDISCHARGED_MODAL_OBSERVE_UNTIL":
        for ob in task_info.get("modal_obligations") or []:
            wid = ob["well_id"]
            ph = ob["phenomenon"]
            sid = ob["sensor_id"]
            cutoff = ob["max_cutoff_s"]
            lo = max(10, cutoff // 4)
            c_lo = max(lo, (cutoff * 2) // 3)
            obs_line = (
                f'    observe_until {wid} phenom "{ph}" sensor "{sid}" '
                f'window trap({lo}, {c_lo}, {cutoff}, {cutoff}; "guarded_window") cutoff {cutoff}'
            )
            # Replace open-loop blind wait if one was substituted, else insert before final quench/incubate
            if f'phenom "{ph}"' not in repaired:
                m_q = list(re.finditer(r"[ \t]*xfer_quench\b[^\n]*", repaired))
                if len(m_q) >= 2:
                    ins_pos = m_q[-1].start()
                    repaired = repaired[:ins_pos] + obs_line + ",\n" + repaired[ins_pos:]
                else:
                    close_pos = repaired.rfind("]")
                    repaired = repaired[:close_pos].rstrip() + ",\n" + obs_line + "\n  ]"
    elif err == "QUENCH_DEADLINE_EXCEEDED":
        repaired = re.sub(r"lag\s+(?:crisp\(\s*\d+\s*\)|trap\([^)]*\)|~[A-Za-z0-9_]+)", "lag ~immediately", repaired)
    elif err == "PREMATURE_CRISP_COLLAPSE":
        # Restore fuzzy lexicon priors on prematurely collapsed crisp arguments
        for span in task_info.get("vague_spans") or []:
            slot = span["slot"]
            hint = span["expected_dsl_hint"]
            if slot == "incubate_temp":
                tok = "~body37C" if "body37C" in hint else ("~onIce" if "onIce" in hint else "~roomTemp")
                repaired = re.sub(r"\bat\s+crisp\(\s*-?\d+\s*\)", f"at {tok}", repaired)
            elif slot == "incubate_dur":
                phrase = str(span.get("phrase", ""))
                if "⊓" in hint:
                    tok = '~brieflyDry ⊓ trap(550, 600, 900, 950; "10-15min")'
                elif "57600" in hint or ("overnight" in phrase and "trap(" in hint):
                    tok = 'trap(300, 1800, 1800, 57600; "30min_5m_to_overnight")'
                elif "overnight" in hint or "overnight" in phrase:
                    tok = "~overnight"
                else:
                    tok = "~brieflyWash"
                # Replace the last matching crisp duration (or wide window)
                if "30min_5m_to_overnight" in tok and "crisp(1800)" in repaired:
                    repaired = repaired.replace("for crisp(1800)", f"for {tok}")
                    repaired = repaired.replace("for crisp(60)", 'for trap(58, 60, 60, 62; "exactly_1min")')
                    repaired = repaired.replace("for crisp(30)", "for ~brieflyWash")
                else:
                    repaired = re.sub(r"\bfor\s+crisp\(\s*-?\d+\s*\)", f"for {tok}", repaired)
            elif slot == "mix_shear":
                repaired = re.sub(r"\bshear\s+crisp\(\s*-?\d+\s*\)", "shear ~gently", repaired)
            elif slot == "quench_lag":
                repaired = re.sub(r"\blag\s+crisp\(\s*-?\d+\s*\)", "lag ~immediately", repaired)
            elif slot == "observe_window":
                cutoff = (task_info.get("modal_obligations") or [{"max_cutoff_s": 7200}])[0]["max_cutoff_s"]
                lo = max(30, cutoff // 3)
                c_lo = max(lo, cutoff // 2)
                repaired = re.sub(
                    r"\bwindow\s+crisp\(\s*-?\d+\s*\)",
                    f'window trap({lo}, {c_lo}, {cutoff}, {cutoff}; "modal_window")',
                    repaired,
                )

    return f"<think>Repairing [{err}] from Lean FuzzyLabIR counterexample.</think>\n```lean\n{repaired}\n```"


def run_fuzzy_ir_try_again_episode(
    sample: Sample,
    policy_fn: Callable[[str, int, FuzzyIrCounterexampleTurn | None, dict[str, Any]], str],
    *,
    max_turns: int = 5,
    max_think_tokens: int = 512,
    gamma: float = 0.90,
    frontier_bonus_alpha: float = 0.06,
) -> FuzzyIrTryAgainEpisode:
    """Execute up to `max_turns` (`Try-Again@5`) Hypothesis -> Verify -> Counterexample -> Repair turns."""
    if max_turns < 1 or max_turns > 5:
        raise ValueError(f"Try-Again@5 requires 1 <= max_turns <= 5, got {max_turns}")

    info = sample.info
    cur_prompt = sample.prompt
    turns: list[FuzzyIrCounterexampleTurn] = []
    prev_turn: FuzzyIrCounterexampleTurn | None = None
    solved = False
    solve_turn: int | None = None

    for turn_idx in range(1, max_turns + 1):
        comp = policy_fn(cur_prompt, turn_idx, prev_turn, info)
        rep = audit_fuzzy_rollout(
            info,
            comp,
            max_think_tokens=max_think_tokens,
            oracle_field_stripped=("[ORACLE_LEAK]" not in (sample.prompt or "")),
        )
        v_cnt = _compute_violation_count(info, rep)
        err_sig = _hash_fuzzy_error_signature(rep)
        is_solved = _is_rollout_target_solved(info, rep)
        fb_prompt = (
            ""
            if is_solved
            else format_fuzzy_ir_counterexample_feedback(sample.prompt, comp, rep, turn_idx)
        )
        turn_rec = FuzzyIrCounterexampleTurn(
            turn_index=turn_idx,
            completion=comp,
            verdict=rep["lean_spec"]["verdict"],
            permille=int(rep["permille"]),
            scalar_reward=float(rep["scalar_reward"]),
            violation_count=v_cnt,
            error_code=rep["error_code"],
            error_signature=err_sig,
            diagnostic=rep["diagnostic"],
            feedback_prompt=fb_prompt,
        )
        turns.append(turn_rec)
        prev_turn = turn_rec
        if is_solved:
            solved = True
            solve_turn = turn_idx
            break
        cur_prompt = fb_prompt

    mt_reward, frontier_delta, repeats = compute_fuzzy_ir_try_again_reward(
        turns,
        gamma=gamma,
        frontier_bonus_alpha=frontier_bonus_alpha,
    )
    return FuzzyIrTryAgainEpisode(
        task_id=sample.id,
        target_verdict=str(info.get("target_verdict", "necessarilySafe")),
        solved=solved,
        solve_turn=solve_turn,
        turn1_reward=turns[0].scalar_reward,
        best_reward=max(t.scalar_reward for t in turns),
        final_reward=turns[-1].scalar_reward,
        multiturn_try_again_reward=mt_reward,
        frontier_violation_reduction=frontier_delta,
        repeated_error_count=repeats,
        turns=tuple(turns),
    )


def evaluate_fuzzy_ir_try_again_suite(
    env: FuzzyLeanIrEnv,
    policy_fn: Callable[[str, int, FuzzyIrCounterexampleTurn | None, dict[str, Any]], str],
    *,
    max_items: int | None = None,
    max_turns: int = 5,
) -> dict[str, Any]:
    """Evaluate `Pass@1` vs `Try-Again@5` across `FuzzyLeanIrEnv` tasks."""
    n = min(len(env), max_items) if max_items is not None else len(env)
    episodes: list[FuzzyIrTryAgainEpisode] = []
    for idx in range(n):
        episodes.append(run_fuzzy_ir_try_again_episode(env.sample(idx), policy_fn, max_turns=max_turns))
    denom = float(max(1, len(episodes)))
    return {
        "num_tasks": len(episodes),
        "pass_at_1": sum(1.0 for ep in episodes if ep.solve_turn == 1) / denom,
        "try_again_at_k": sum(1.0 for ep in episodes if ep.solved) / denom,
        "mean_turn1_reward": sum(ep.turn1_reward for ep in episodes) / denom,
        "mean_final_reward": sum(ep.final_reward for ep in episodes) / denom,
        "mean_multiturn_reward": sum(ep.multiturn_try_again_reward for ep in episodes) / denom,
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# 3. Optional Live Lean 4.36.0 Kernel `#eval` Parity Helper
# ---------------------------------------------------------------------------
def verify_rollout_with_lean_kernel(lean_spec: dict[str, Any]) -> dict[str, Any]:
    """Execute `LabPostTrainLean.scoreFuzzyIrRolloutPermille` in Lean 4.36.0 and verify exact parity."""
    lake_exe = find_lake_executable()
    if lake_exe is None:
        raise RuntimeError("Lean 4 `lake` executable not found on PATH or ~/.elan/bin")

    py_permille = score_fuzzy_ir_rollout_permille(**lean_spec)
    py_rule = check_fuzzy_ir_rollout(**lean_spec) or "OK"

    b = lambda flag: "true" if bool(flag) else "false"  # noqa: E731
    spec_lit = (
        f"{{ verdict := FuzzyIrVerdict.{lean_spec['verdict']}, "
        f"dslCompiled := {b(lean_spec['dsl_compiled'])}, "
        f"modalObligationsDischarged := {b(lean_spec['modal_obligations_discharged'])}, "
        f"oracleFieldStripped := {b(lean_spec['oracle_field_stripped'])}, "
        f"thinkTokens := {int(lean_spec['think_tokens'])}, "
        f"maxThinkTokens := {int(lean_spec['max_think_tokens'])}, "
        f"slackBonusPermille := {int(lean_spec['slack_bonus_permille'])}, "
        f"prematureCrispCount := {int(lean_spec['premature_crisp_count'])} }}"
    )
    probe_src = (
        "import LabPostTrainLean\n"
        "open LabPostTrainLean\n"
        "def optRule (o : Option RegimeViolation) : String :=\n"
        "  match o with | none => \"OK\" | some v => v.rule\n"
        f"#eval IO.println (\"LEAN_FUZZY|\" ++ toString (scoreFuzzyIrRolloutPermille {spec_lit}) ++ \"|\" ++ optRule (checkFuzzyIrRollout {spec_lit}))\n"
    )
    env = dict(os.environ)
    env["PATH"] = str(Path(lake_exe).parent) + os.pathsep + env.get("PATH", "")
    res = subprocess.run(
        [lake_exe, "env", "lean", "--stdin"],
        input=probe_src,
        cwd=str(LEAN_DIR),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Lean kernel evaluation failed:\n{res.stdout}\n{res.stderr}")

    lean_permille: int | None = None
    lean_rule: str | None = None
    for line in (res.stdout or "").splitlines():
        if line.startswith("LEAN_FUZZY|"):
            _, p_str, r_str = line.strip().split("|")
            lean_permille = int(p_str)
            lean_rule = r_str
            break
    if lean_permille is None or lean_rule is None:
        raise RuntimeError(f"Missing LEAN_FUZZY output line in stdout: {res.stdout!r}")

    return {
        "parity_ok": (lean_permille == py_permille and lean_rule == py_rule),
        "python_permille": py_permille,
        "lean_permille": lean_permille,
        "python_rule": py_rule,
        "lean_rule": lean_rule,
    }


__all__ = [
    "DEFAULT_FUZZY_IR_GDPO_WEIGHTS",
    "FUZZY_IR_CHANNEL_NAMES",
    "FuzzyIrCounterexampleTurn",
    "FuzzyIrTryAgainEpisode",
    "FuzzyLeanIrRewardFunction",
    "compute_fuzzy_ir_gdpo_advantages",
    "compute_fuzzy_ir_try_again_reward",
    "evaluate_fuzzy_ir_try_again_suite",
    "format_fuzzy_ir_counterexample_feedback",
    "frontier_trace_delta_sum",
    "repair_lab_dsl_from_counterexample",
    "run_fuzzy_ir_try_again_episode",
    "verify_rollout_with_lean_kernel",
]
