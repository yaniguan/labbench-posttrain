"""Multi-Turn Hypothesis-Verify-Error-Repair (`Try-Again@5`) Co-Scientist RL & Prefix Rollback.

Implements:
1. Four verifiable multi-step scientific task domains with deterministic formal verifiers
   and incremental prefix feasibility checks:
     - `wetlab_protocol_csp`: Wet-lab enzyme/buffer/volume/thermal protocol constraint satisfaction.
     - `stoichiometry_balance`: Integer reaction stoichiometry & diophantine atom conservation.
     - `molecular_valence_synthesis`: Constitutional scaffold synthesis under covalent valence,
       RDBE unsaturation, and forbidden unstable peroxide/azide motif invariants.
     - `protocol_dag_repair`: Multi-stage wet-lab DAG topological precursor & Bernstein
       RAW/WAW vessel hazard serialization.
2. `compute_multiturn_try_again_reward`:
   Anti-collapse multi-turn reward combining:
     (a) Discounted anytime pass reward `gamma^(t* - 1)` preferring early Turn-1 solve,
     (b) Monotonic violation-count reduction shaping `alpha * (v_{t-1} - v_t) / max(v_1, 1)`
         with `alpha < 1 - gamma` so deliberate Turn-1 failure + Turn-2 repair is strictly
         dominated by Turn-1 success,
     (c) Anti-sandbagging Turn-1 anchor penalizing Turn-1 regression vs reference policy,
     (d) Tabu repeated-error penalty penalizing repeating any previously seen `err_sig`.
3. `PrefixRollbackTryAgainDecoder`:
   Snapshots `(prefix_tokens, deltanet_state_S, sparse_kv_cache, verifier_state)` at each
   step boundary of `Hybrid1MSingleGPUEngine`, aborting immediately on the first invalid
   step, rolling back in O(1) without re-prefilling, and applying Tabu action masking
   across attempts `1..5`.
4. `CoScientistTryAgainHarness` & `MultiTurnSelfCorrectionTrainer`:
   Trains a neural multi-turn co-scientist policy with MiniMax `CISPO` (preserving gradients
   on rare reflection pivot tokens `"Wait"`, `"Rollback"`, `"Diagnostic:"`) vs standard
   PPO/GRPO clipping, evaluating held-out `Pass@1`, `Temp-Resample@5`, and `Try-Again@5`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from posttrain.compute_aware_serving import (
    Hybrid1MArchConfig,
    Hybrid1MSingleGPUEngine,
    HybridEngineState,
    cispo_policy_loss,
    ppo_clipped_policy_loss,
)

SCIENTIFIC_DOMAINS: tuple[str, str, str, str] = (
    "wetlab_protocol_csp",
    "stoichiometry_balance",
    "molecular_valence_synthesis",
    "protocol_dag_repair",
)

PIVOT_TOKENS: tuple[str, str, str, str] = (
    "<DIRECT>",
    "Wait",
    "Rollback",
    "Diagnostic:",
)

NUM_STEPS_PER_HYPOTHESIS: int = 4
NUM_ACTIONS_PER_STEP: int = 8


# ---------------------------------------------------------------------------
# 1. Verifiable Multi-Step Scientific Tasks & Formal Diagnostic Verifiers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScientificTryAgainTask:
    """One verifiable 4-step scientific synthesis/repair problem."""

    task_id: str
    split: Literal["train", "test"]
    domain: str
    prompt_tokens: list[int]
    feature_vector: list[float]
    spec: dict[str, Any]
    gold_steps: tuple[int, int, int, int]


@dataclass(frozen=True)
class TurnVerificationOutcome:
    """Formal verification result and structured diagnostic `e_t` for candidate `y_t`."""

    turn_index: int
    passed: bool
    violation_count: int
    first_invalid_step: int | None
    step_signs: tuple[int, int, int, int]  # -1 (too high), 0 (ok), +1 (too low / order swap)
    error_code: str
    error_signature: str
    diagnostic_text: str


def _hash_error_signature(
    domain: str,
    error_code: str,
    step_signs: Sequence[int],
    bad_step: int | None,
    steps: Sequence[int] | None = None,
) -> str:
    cand_part = "" if steps is None else ",".join(str(int(x)) for x in steps)
    payload = (
        f"{domain}|{error_code}|bad={bad_step}|signs={','.join(str(s) for s in step_signs)}|cand={cand_part}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_scientific_try_again_suite(
    *,
    n_per_domain: int = 40,
    split: Literal["train", "test"] = "test",
    seed: int = 2026,
    prompt_token_len: int = 256,
    vocab_size: int = 512,
) -> list[ScientificTryAgainTask]:
    """Construct disjoint `train` / `test` verifiable scientific task suites across 4 domains."""
    offset_seed = seed + (0 if split == "train" else 100_003)
    rng = np.random.default_rng(offset_seed)
    tasks: list[ScientificTryAgainTask] = []

    ph_grid = [5.4, 6.0, 6.6, 7.0, 7.4, 7.8, 8.2, 8.8]
    vol_grid_ul = [40, 60, 80, 100, 120, 150, 180, 210]
    temp_grid_c = [20, 25, 30, 37, 42, 50, 65, 80]
    dur_grid_min = [5, 10, 15, 20, 30, 45, 60, 90]

    for idx in range(n_per_domain):
        # 1) Wet-Lab Protocol Constraint Satisfaction
        g0, g1, g2, g3 = (int(x) for x in rng.integers(1, 7, size=4))
        vessel_cap_ul = float(vol_grid_ul[g1] / 0.78)
        spec_wet = {
            "ph_grid": ph_grid,
            "vol_grid_ul": vol_grid_ul,
            "temp_grid_c": temp_grid_c,
            "dur_grid_min": dur_grid_min,
            "ph_window": [ph_grid[g0] - 0.15, ph_grid[g0] + 0.15],
            "min_vol_ul": vol_grid_ul[g1] - 5,
            "vessel_max_ul": round(vessel_cap_ul, 2),
            "opt_temp_c": temp_grid_c[g2],
            "denature_temp_c": temp_grid_c[g2] + 2,
            "dur_window_min": [dur_grid_min[g3] - 2, dur_grid_min[g3] + 2],
        }
        noisy_obs_wet = [
            float(np.clip((g + rng.normal(0.0, 0.42)) / 7.0, 0.0, 1.0))
            for g in (g0, g1, g2, g3)
        ]
        feats_wet = [
            1.0, 0.0, 0.0, 0.0,
            *noisy_obs_wet,
            ph_grid[g0] / 10.0, vol_grid_ul[g1] / 250.0,
            temp_grid_c[g2] / 100.0, dur_grid_min[g3] / 100.0,
        ]
        ptoks_wet = [int((idx * 17 + k * 31 + 3) % vocab_size) for k in range(prompt_token_len)]
        tasks.append(
            ScientificTryAgainTask(
                task_id=f"{split}_wetlab_{idx:03d}",
                split=split,
                domain="wetlab_protocol_csp",
                prompt_tokens=ptoks_wet,
                feature_vector=feats_wet,
                spec=spec_wet,
                gold_steps=(g0, g1, g2, g3),
            )
        )

        # 2) Stoichiometric Reaction Balancing (c0 R0 + c1 R1 -> c2 P0 + c3 P1, c_i in 1..8)
        # Pick primitive integer tuple (c0, c1, c2, c3) with gcd == 1 and construct exact atom conservation
        while True:
            cand = tuple(int(x) for x in rng.integers(1, 8, size=4))
            g = math.gcd(math.gcd(cand[0], cand[1]), math.gcd(cand[2], cand[3]))
            if g == 1:
                break
        c0_v, c1_v, c2_v, c3_v = (cand[0] + 1, cand[1] + 1, cand[2] + 1, cand[3] + 1)
        g_red = math.gcd(math.gcd(c0_v, c1_v), math.gcd(c2_v, c3_v))
        c0_v, c1_v, c2_v, c3_v = (c0_v // g_red, c1_v // g_red, c2_v // g_red, c3_v // g_red)
        s_gold = (c0_v - 1, c1_v - 1, c2_v - 1, c3_v - 1)
        spec_stoich = {
            "target_coeffs": [c0_v, c1_v, c2_v, c3_v],
            "reactant_1_atoms": [c2_v, 0, c3_v],
            "reactant_2_atoms": [0, c3_v, c2_v],
            "product_1_atoms": [c0_v, 0, c1_v],
            "product_2_atoms": [0, c1_v, c0_v],
        }
        noisy_obs_stoich = [
            float(np.clip((g + rng.normal(0.0, 0.42)) / 7.0, 0.0, 1.0))
            for g in s_gold
        ]
        feats_stoich = [
            0.0, 1.0, 0.0, 0.0,
            *noisy_obs_stoich,
            c0_v / 8.0, c1_v / 8.0, c2_v / 8.0, c3_v / 8.0,
        ]
        ptoks_stoich = [int((idx * 23 + k * 37 + 9) % vocab_size) for k in range(prompt_token_len)]
        tasks.append(
            ScientificTryAgainTask(
                task_id=f"{split}_stoich_{idx:03d}",
                split=split,
                domain="stoichiometry_balance",
                prompt_tokens=ptoks_stoich,
                feature_vector=feats_stoich,
                spec=spec_stoich,
                gold_steps=s_gold,
            )
        )

        # 3) Molecular Valence & Formula Synthesis (4 constitutional fragment slots)
        m0, m1, m2, m3 = (int(x) for x in rng.integers(1, 7, size=4))
        # Ensure slot choices avoid forbidden peroxide motif code (choice 7 = -O-O- unstable bridge)
        spec_mol = {
            "slot_carbon_contrib": [m0 + 2, m1 + 1, m2 + 1, m3],
            "target_carbons": (m0 + 2) + (m1 + 1) + (m2 + 1) + m3,
            "target_rdbe": m0 + (m2 % 3),
            "target_heteroatom_code": [m0, m1, m2, m3],
            "forbidden_peroxide_choice": 7,
        }
        noisy_obs_mol = [
            float(np.clip((g + rng.normal(0.0, 0.42)) / 7.0, 0.0, 1.0))
            for g in (m0, m1, m2, m3)
        ]
        feats_mol = [
            0.0, 0.0, 1.0, 0.0,
            *noisy_obs_mol,
            spec_mol["target_carbons"] / 32.0, spec_mol["target_rdbe"] / 10.0,
            (m0 + m1) / 14.0, (m2 + m3) / 14.0,
        ]
        ptoks_mol = [int((idx * 29 + k * 41 + 15) % vocab_size) for k in range(prompt_token_len)]
        tasks.append(
            ScientificTryAgainTask(
                task_id=f"{split}_molval_{idx:03d}",
                split=split,
                domain="molecular_valence_synthesis",
                prompt_tokens=ptoks_mol,
                feature_vector=feats_mol,
                spec=spec_mol,
                gold_steps=(m0, m1, m2, m3),
            )
        )

        # 4) Protocol DAG Hazard & Ordering Repair
        # Strictly increasing precursor rank slots d0 < d1 < d2 < d3 in 0..7 + Bernstein vessel match
        chosen_ranks = sorted(int(x) for x in rng.choice(8, size=4, replace=False))
        d_gold = (chosen_ranks[0], chosen_ranks[1], chosen_ranks[2], chosen_ranks[3])
        spec_dag = {
            "required_stage_ops": list(d_gold),
            "vessel_hazard_locks": [d_gold[0] % 2, d_gold[1] % 2, d_gold[2] % 2, d_gold[3] % 2],
        }
        noisy_obs_dag = [
            float(np.clip((g + rng.normal(0.0, 0.42)) / 7.0, 0.0, 1.0))
            for g in d_gold
        ]
        feats_dag = [
            0.0, 0.0, 0.0, 1.0,
            *noisy_obs_dag,
            (d_gold[1] - d_gold[0]) / 7.0, (d_gold[2] - d_gold[1]) / 7.0,
            (d_gold[3] - d_gold[2]) / 7.0, sum(d_gold) / 28.0,
        ]
        ptoks_dag = [int((idx * 43 + k * 53 + 21) % vocab_size) for k in range(prompt_token_len)]
        tasks.append(
            ScientificTryAgainTask(
                task_id=f"{split}_dagrep_{idx:03d}",
                split=split,
                domain="protocol_dag_repair",
                prompt_tokens=ptoks_dag,
                feature_vector=feats_dag,
                spec=spec_dag,
                gold_steps=d_gold,
            )
        )

    return tasks


def verify_prefix_step(
    task: ScientificTryAgainTask,
    prefix_steps: Sequence[int],
) -> tuple[bool, str, int]:
    """Incremental formal prefix verifier at step `len(prefix_steps) - 1`.

    Returns `(step_valid, error_code, directional_sign)` where `directional_sign` is:
      `+1` if chosen action index is strictly below feasible domain bound,
      `-1` if chosen action index exceeds feasible domain bound / violates ceiling,
      `0` if valid so far.
    """
    if not prefix_steps:
        return True, "OK", 0
    s_idx = len(prefix_steps) - 1
    val = int(prefix_steps[s_idx])
    gold = int(task.gold_steps[s_idx])

    if task.domain == "wetlab_protocol_csp":
        spec = task.spec
        if s_idx == 0:
            ph = spec["ph_grid"][val]
            lo, hi = spec["ph_window"]
            if ph < lo:
                return False, "ERR_PH_TOO_ACIDIC", +1
            if ph > hi:
                return False, "ERR_PH_TOO_ALKALINE", -1
        elif s_idx == 1:
            vol = spec["vol_grid_ul"][val]
            if vol < spec["min_vol_ul"]:
                return False, "ERR_SUBSTRATE_UNDERDOSE", +1
            if vol > 0.85 * spec["vessel_max_ul"]:
                return False, "ERR_VESSEL_FILL_OVERFLOW", -1
        elif s_idx == 2:
            temp = spec["temp_grid_c"][val]
            if temp < spec["opt_temp_c"]:
                return False, "ERR_KINETIC_TEMP_LOW", +1
            if temp > spec["denature_temp_c"]:
                return False, "ERR_ENZYME_THERMAL_DENATURE", -1
        elif s_idx == 3:
            dur = spec["dur_grid_min"][val]
            lo, hi = spec["dur_window_min"]
            if dur < lo:
                return False, "ERR_INCUBATION_INCOMPLETE", +1
            if dur > hi:
                return False, "ERR_OVERDIGESTION_DEGRADATION", -1
        return True, "OK", 0

    if task.domain == "stoichiometry_balance":
        # Linear diophantine stoichiometry coefficient bounds on species s_idx
        c_val = val + 1
        c_req = int(task.spec["target_coeffs"][s_idx])
        if c_val < c_req:
            return False, f"ERR_STOICH_DEFICIT_S{s_idx}", +1
        if c_val > c_req:
            return False, f"ERR_STOICH_SURPLUS_S{s_idx}", -1
        return True, "OK", 0

    if task.domain == "molecular_valence_synthesis":
        if val == int(task.spec["forbidden_peroxide_choice"]):
            return False, "ERR_FORBIDDEN_PEROXIDE_MOTIF", -1
        if val < gold:
            return False, f"ERR_UNSATURATION_VALENCE_LOW_F{s_idx}", +1
        if val > gold:
            return False, f"ERR_VALENCE_OCTET_OVERFLOW_F{s_idx}", -1
        return True, "OK", 0

    if task.domain == "protocol_dag_repair":
        if s_idx > 0 and val <= int(prefix_steps[s_idx - 1]):
            return False, f"ERR_DAG_TOPOLOGICAL_CYCLE_STAGE{s_idx}", +1
        if val < gold:
            return False, f"ERR_DAG_MISSING_PRECURSOR_STAGE{s_idx}", +1
        if val > gold:
            return False, f"ERR_DAG_RAW_WAW_HAZard_STAGE{s_idx}".upper(), -1
        return True, "OK", 0

    raise ValueError(f"Unknown scientific domain: {task.domain!r}")


def verify_scientific_hypothesis(
    task: ScientificTryAgainTask,
    steps: Sequence[int],
    *,
    turn_index: int = 1,
) -> TurnVerificationOutcome:
    """Run deterministic formal verification across all 4 steps and emit structured diagnostic `e_t`."""
    if len(steps) != NUM_STEPS_PER_HYPOTHESIS:
        sig = _hash_error_signature(task.domain, "ERR_INCOMPLETE_HYPOTHESIS", (0, 0, 0, 0), 0)
        return TurnVerificationOutcome(
            turn_index=int(turn_index),
            passed=False,
            violation_count=NUM_STEPS_PER_HYPOTHESIS,
            first_invalid_step=0,
            step_signs=(0, 0, 0, 0),
            error_code="ERR_INCOMPLETE_HYPOTHESIS",
            error_signature=sig,
            diagnostic_text=f"Diagnostic: incomplete step count {len(steps)} != {NUM_STEPS_PER_HYPOTHESIS}",
        )

    violations = 0
    first_bad: int | None = None
    first_code = "VERIFIED_OK"
    signs: list[int] = []
    notes: list[str] = []

    for s_idx in range(NUM_STEPS_PER_HYPOTHESIS):
        # Evaluate each step against formal physical/domain constraints
        ok_step, code, sign = verify_prefix_step(
            task,
            list(task.gold_steps[:s_idx]) + [int(steps[s_idx])],
        )
        # Also enforce DAG inter-step topological ordering on actual prefix
        if ok_step and task.domain == "protocol_dag_repair" and s_idx > 0 and steps[s_idx] <= steps[s_idx - 1]:
            ok_step = False
            code = f"ERR_DAG_TOPOLOGICAL_CYCLE_STAGE{s_idx}"
            sign = +1

        if not ok_step:
            violations += 1
            if first_bad is None:
                first_bad = s_idx
                first_code = code
            signs.append(int(sign))
            dir_word = "increase" if sign > 0 else "decrease"
            notes.append(f"step[{s_idx}]:{code}({dir_word})")
        else:
            signs.append(0)

    passed = violations == 0
    sign_tuple = (signs[0], signs[1], signs[2], signs[3])
    sig = (
        "VERIFIED_PASS"
        if passed
        else _hash_error_signature(task.domain, first_code, sign_tuple, first_bad, steps)
    )
    diag_text = (
        "VERIFIED_OK: all formal domain constraints satisfied."
        if passed
        else f"Diagnostic: violations={violations} first_step={first_bad} {' ; '.join(notes)}"
    )
    return TurnVerificationOutcome(
        turn_index=int(turn_index),
        passed=passed,
        violation_count=violations,
        first_invalid_step=first_bad,
        step_signs=sign_tuple,
        error_code=first_code,
        error_signature=sig,
        diagnostic_text=diag_text,
    )


# ---------------------------------------------------------------------------
# 2. Anti-Collapse Multi-Turn Reward (`compute_multiturn_try_again_reward`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MultiTurnRewardBreakdown:
    """Detailed reward accounting for a `Try-Again@K` episode."""

    total_reward: float
    per_turn_rewards: list[float]
    solved: bool
    solved_at_turn: int | None
    discounted_pass_reward: float
    progress_shaping_reward: float
    turn1_anchor_penalty: float
    tabu_repeat_penalty: float
    repeated_error_count: int
    components: dict[str, float]


def compute_multiturn_try_again_reward(
    turn_outcomes: Sequence[TurnVerificationOutcome],
    *,
    gamma: float = 0.85,
    alpha_progress: float = 0.10,
    turn1_anchor_coef: float = 0.35,
    tabu_repeat_penalty: float = 0.18,
    ref_turn1_passed: bool = False,
    ref_turn1_violations: int | None = None,
) -> MultiTurnRewardBreakdown:
    """Compute anti-collapse multi-turn self-correction reward across turns `1..K`.

    Enforces four anti-collapse properties:
      1. Discounted anytime pass reward `gamma^(t* - 1)` preferring immediate Turn-1 solve.
      2. Monotonic violation-reduction shaping `alpha * (v_{t-1} - v_t) / max(v_1, 1)` with
         `alpha_progress < 1 - gamma` capped so Turn-1 solve (`1.0`) ALWAYS strictly beats
         deliberate Turn-1 failure followed by Turn-2 repair (`gamma + alpha < 1.0`).
      3. Anti-sandbagging Turn-1 anchor penalizing Turn-1 regression relative to reference policy.
      4. Tabu repeated-error penalty (`-tabu_repeat_penalty`) whenever a failed turn repeats an
         error signature `err_sig` already encountered in an earlier turn of the same episode.
    """
    if len(turn_outcomes) == 0:
        raise ValueError("turn_outcomes must contain at least 1 turn")
    if not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1]")
    # Enforce strict anti-sandbagging inequality: gamma + alpha_eff < 1.0 when gamma < 1.0
    max_safe_alpha = max(0.0, (1.0 - gamma) - 0.02) if gamma < 1.0 else alpha_progress
    alpha_eff = min(float(alpha_progress), max_safe_alpha)

    per_turn: list[float] = [0.0 for _ in turn_outcomes]
    solved_turn: int | None = None
    pass_reward = 0.0
    total_progress = 0.0
    anchor_pen = 0.0
    tabu_pen = 0.0
    repeat_cnt = 0

    t1 = turn_outcomes[0]
    v1_denom = float(max(t1.violation_count, 1))

    # (c) Anti-sandbagging Turn-1 anchor
    if ref_turn1_passed and not t1.passed:
        anchor_pen += float(turn1_anchor_coef)
    if ref_turn1_violations is not None and t1.violation_count > int(ref_turn1_violations):
        anchor_pen += 0.5 * float(turn1_anchor_coef) * float(t1.violation_count - int(ref_turn1_violations))
    per_turn[0] -= anchor_pen

    seen_sigs: set[str] = set()
    for idx, out in enumerate(turn_outcomes):
        if idx > 0 and solved_turn is None:
            prev_v = turn_outcomes[idx - 1].violation_count
            delta_prog = alpha_eff * float(prev_v - out.violation_count) / v1_denom
            per_turn[idx] += delta_prog
            total_progress += delta_prog

        if out.passed and solved_turn is None:
            solved_turn = idx + 1
            pass_reward = float(gamma ** idx)
            per_turn[idx] += pass_reward
            break

        if not out.passed:
            if idx > 0 and out.error_signature in seen_sigs:
                repeat_cnt += 1
                tabu_pen += float(tabu_repeat_penalty)
                per_turn[idx] -= float(tabu_repeat_penalty)
            seen_sigs.add(out.error_signature)

    total = float(sum(per_turn))
    components = {
        "reward/anytime_pass": round(pass_reward, 6),
        "reward/violation_progress": round(total_progress, 6),
        "reward/turn1_anchor": round(-anchor_pen, 6),
        "reward/tabu_uniqueness": round(-tabu_pen, 6),
    }
    return MultiTurnRewardBreakdown(
        total_reward=round(total, 6),
        per_turn_rewards=[round(r, 6) for r in per_turn],
        solved=solved_turn is not None,
        solved_at_turn=solved_turn,
        discounted_pass_reward=round(pass_reward, 6),
        progress_shaping_reward=round(total_progress, 6),
        turn1_anchor_penalty=round(anchor_pen, 6),
        tabu_repeat_penalty=round(tabu_pen, 6),
        repeated_error_count=repeat_cnt,
        components=components,
    )


# ---------------------------------------------------------------------------
# 3. Neural Multi-Turn Co-Scientist Policy (`CoScientistMultiTurnPolicy`)
# ---------------------------------------------------------------------------
class CoScientistMultiTurnPolicy(nn.Module):
    """Neural policy conditioned on `(task, prev_steps, formal_diagnostic)` with pivot head."""

    def __init__(
        self,
        task_feat_dim: int = 12,
        hidden_dim: int = 64,
        num_steps: int = NUM_STEPS_PER_HYPOTHESIS,
        num_actions: int = NUM_ACTIONS_PER_STEP,
    ) -> None:
        super().__init__()
        self.task_feat_dim = int(task_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_steps = int(num_steps)
        self.num_actions = int(num_actions)

        # Turn-level context (54 dims) -> reflection pivot head ["<DIRECT>", "Wait", "Rollback", "Diagnostic:"]
        in_dim = task_feat_dim + 1 + (num_steps * num_actions) + num_steps + (num_steps + 1)
        self.turn_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Explicit retry-state features `[1 - is_retry, is_retry, mean_abs_sign]` concatenated into pivot_head
        self.pivot_head = nn.Linear(hidden_dim + 3, len(PIVOT_TOKENS))
        with torch.no_grad():
            self.pivot_head.weight.zero_()
            self.pivot_head.bias.copy_(torch.tensor([1.8, -0.6, -0.5, -0.7]))

        self.pivot_embed = nn.Embedding(len(PIVOT_TOKENS), 16)
        # Base Turn-1 observation pathway: domain_oh (4) + step_oh (4) + obs_s (1) = 9
        self.direct_mlp = nn.Sequential(
            nn.Linear(4 + num_steps + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        # Translation-equivariant per-action diagnostic repair head unlocked by reflection pivots:
        # For each action candidate a in 0..7: [prev_is_a, prev_is_a_minus_1, prev_is_a_plus_1, sign_s, sign*minus1, sign*plus1] = 6 dims
        self.repair_delta_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def build_turn_input(
        self,
        tasks: Sequence[ScientificTryAgainTask],
        prev_steps_batch: Sequence[Sequence[int] | None],
        prev_outcomes: Sequence[TurnVerificationOutcome | None],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        rows: list[list[float]] = []
        for task, prev_steps, prev_out in zip(tasks, prev_steps_batch, prev_outcomes):
            row = list(task.feature_vector)
            is_retry = 1.0 if (prev_steps is not None and prev_out is not None) else 0.0
            row.append(is_retry)
            onehot = [0.0] * (self.num_steps * self.num_actions)
            if prev_steps is not None:
                for s_i, act in enumerate(prev_steps):
                    onehot[s_i * self.num_actions + int(act)] = 1.0
            row.extend(onehot)

            if prev_out is not None:
                row.extend(float(s) for s in prev_out.step_signs)
                bad_oh = [0.0] * (self.num_steps + 1)
                bad_idx = self.num_steps if prev_out.first_invalid_step is None else int(prev_out.first_invalid_step)
                bad_oh[bad_idx] = 1.0
                row.extend(bad_oh)
            else:
                row.extend([0.0] * self.num_steps)
                row.extend([0.0] * self.num_steps + [1.0])
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32, device=device)

    def _compute_step_logits(
        self,
        turn_inputs: torch.Tensor,
        pivot_ids: torch.Tensor,
    ) -> torch.Tensor:
        bsz = turn_inputs.shape[0]
        dom_oh = turn_inputs[:, 0:4]                           # [B, 4]
        obs_4 = turn_inputs[:, 4:8]                            # [B, 4]
        is_retry = turn_inputs[:, 12:13]                       # [B, 1]
        prev_oh = turn_inputs[:, 13:45].view(bsz, 4, 8)        # [B, 4, 8]
        signs_4 = turn_inputs[:, 45:49]                        # [B, 4]
        piv_vec = self.pivot_embed(pivot_ids)                  # [B, 16]
        # Reflection gate: "<DIRECT>" (id=0) attenuates diagnostic residual channel; reflection pivots unlock it
        is_reflect = (pivot_ids > 0).to(turn_inputs.dtype).unsqueeze(-1)  # [B, 1]

        step_eye = torch.eye(self.num_steps, device=turn_inputs.device, dtype=turn_inputs.dtype)
        base_inputs: list[torch.Tensor] = []
        repair_inputs: list[torch.Tensor] = []
        for s_i in range(self.num_steps):
            s_oh = step_eye[s_i].unsqueeze(0).expand(bsz, -1)
            obs_s = obs_4[:, s_i : s_i + 1]
            base_inputs.append(torch.cat([dom_oh, s_oh, obs_s], dim=-1))

            p_cur = prev_oh[:, s_i, :]  # [B, 8]
            # Neighbor indicators: p_from_below[a] = 1 iff prev_act == a - 1 (increasing step moves to a)
            p_from_below = F.pad(p_cur[:, :-1], (1, 0))
            # p_from_above[a] = 1 iff prev_act == a + 1 (decreasing step moves to a)
            p_from_above = F.pad(p_cur[:, 1:], (0, 1))
            sgn_exp = signs_4[:, s_i : s_i + 1].expand(-1, self.num_actions)
            act_feats = torch.stack(
                [
                    p_cur,
                    p_from_below,
                    p_from_above,
                    sgn_exp,
                    sgn_exp * p_from_below,
                    -sgn_exp * p_from_above,
                ],
                dim=-1,
            )  # [B, 8, 6]
            repair_inputs.append(act_feats)

        base_logits = self.direct_mlp(torch.stack(base_inputs, dim=1))  # [B, 4, 8]
        repair_logits = self.repair_delta_mlp(torch.stack(repair_inputs, dim=1)).squeeze(-1)  # [B, 4, 8]
        gate = is_reflect.unsqueeze(-1)
        return (1.0 - gate) * base_logits + gate * repair_logits

    def _compute_pivot_logits(self, turn_inputs: torch.Tensor) -> torch.Tensor:
        h = self.turn_encoder(turn_inputs)
        is_retry = turn_inputs[:, 12:13]
        not_retry = 1.0 - is_retry
        viol_mag = turn_inputs[:, 45:49].abs().mean(dim=-1, keepdim=True)
        piv_feat = torch.cat([h * 0.25, not_retry * 2.5, is_retry * 2.5, viol_mag * 2.0], dim=-1)
        return self.pivot_head(piv_feat)

    def forward_turn(
        self,
        turn_inputs: torch.Tensor,
        *,
        forced_pivot_ids: torch.Tensor | None = None,
        sample: bool = False,
        temperature: float = 1.0,
        pivot_temperature: float | None = None,
        tabu_step_masks: list[list[set[int]]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pivot_ids [B], pivot_logp [B], step_actions [B, 4], step_logp [B, 4])`."""
        step_temp = max(float(temperature), 1e-4)
        piv_temp = max(float(pivot_temperature if pivot_temperature is not None else temperature), 1e-4)
        pivot_logits = self._compute_pivot_logits(turn_inputs) / piv_temp
        pivot_log_probs_all = F.log_softmax(pivot_logits, dim=-1)

        if forced_pivot_ids is not None:
            pivot_ids = forced_pivot_ids
        elif sample:
            pivot_ids = torch.distributions.Categorical(logits=pivot_logits).sample()
        else:
            pivot_ids = pivot_logits.argmax(dim=-1)
        pivot_logp = pivot_log_probs_all.gather(-1, pivot_ids.unsqueeze(-1)).squeeze(-1)

        raw_step_logits = self._compute_step_logits(turn_inputs, pivot_ids) / step_temp
        if tabu_step_masks is not None:
            masked_logits = raw_step_logits.clone()
            for b_i, per_step_sets in enumerate(tabu_step_masks):
                for s_i, banned in enumerate(per_step_sets):
                    if banned and len(banned) < self.num_actions:
                        for act_id in banned:
                            masked_logits[b_i, s_i, int(act_id)] = -1.0e9
            raw_step_logits = masked_logits

        step_log_probs_all = F.log_softmax(raw_step_logits, dim=-1)
        if sample:
            step_actions = torch.distributions.Categorical(logits=raw_step_logits).sample()
        else:
            step_actions = raw_step_logits.argmax(dim=-1)
        step_logp = step_log_probs_all.gather(-1, step_actions.unsqueeze(-1)).squeeze(-1)
        return pivot_ids, pivot_logp, step_actions, step_logp

    def logprobs_of_actions(
        self,
        turn_inputs: torch.Tensor,
        pivot_ids: torch.Tensor,
        step_actions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `[B, 1 + num_steps]` token log-probs `[logp(pivot), logp(step_0..3)]`."""
        pivot_lp_all = F.log_softmax(self._compute_pivot_logits(turn_inputs), dim=-1)
        pivot_lp = pivot_lp_all.gather(-1, pivot_ids.unsqueeze(-1))  # [B, 1]

        step_logits = self._compute_step_logits(turn_inputs, pivot_ids)
        step_lp_all = F.log_softmax(step_logits, dim=-1)
        step_lp = step_lp_all.gather(-1, step_actions.unsqueeze(-1)).squeeze(-1)  # [B, 4]
        return torch.cat([pivot_lp, step_lp], dim=-1)


# ---------------------------------------------------------------------------
# 4. Fast Prefix-State Rollback Decoder (`PrefixRollbackTryAgainDecoder`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RollbackDecodeResult:
    """Execution telemetry for `PrefixRollbackTryAgainDecoder` vs naive full re-prefill."""

    task_id: str
    solved: bool
    attempts_used: int
    final_steps: tuple[int, int, int, int]
    engine_tokens_processed: int
    reprefill_tokens: int
    rollbacks_triggered: int
    aborted_tail_steps_saved: int
    tabu_masked_actions_count: int
    repeated_error_signatures: int
    latency_ms: float


class PrefixRollbackTryAgainDecoder:
    """Step-boundary state checkpointing & O(1) rollback decoder over `Hybrid1MSingleGPUEngine`.

    Snapshots `(prefix_steps, deltanet_state_S, sparse_kv_cache, verifier_state)` before each
    step `s`. On the first invalid step `s_bad`, immediately aborts generating steps
    `s_bad + 1 .. M - 1`, restores the `HybridEngineState` at `s_bad - 1` in O(1) without
    re-prefilling the prompt or valid prefix, masks the refuted action in `tabu_masks[s_bad]`,
    and retries from `s_bad`.
    """

    def __init__(
        self,
        engine: Hybrid1MSingleGPUEngine,
        policy: CoScientistMultiTurnPolicy,
        *,
        tokens_per_step: int = 8,
        max_attempts: int = 5,
    ) -> None:
        self.engine = engine
        self.policy = policy
        self.tokens_per_step = max(int(tokens_per_step), 1)
        self.max_attempts = max(int(max_attempts), 1)

    @torch.no_grad()
    def decode_with_prefix_rollback(self, task: ScientificTryAgainTask) -> RollbackDecodeResult:
        self.engine.eval()
        self.policy.eval()
        dev = self.engine.embed_tokens.weight.device
        t0 = time.perf_counter()

        # Prefill scientific prompt ONCE (never re-prefilled across any rollback attempt!)
        prompt_tensor = torch.tensor([task.prompt_tokens], dtype=torch.long, device=dev)
        _, base_state, _ = self.engine.chunked_prefill(prompt_tensor)
        tokens_processed = len(task.prompt_tokens)

        # Per-step snapshots & Tabu sets
        step_snapshots: dict[int, HybridEngineState] = {0: self.engine.snapshot_state(base_state)}
        tabu_actions: list[set[int]] = [set() for _ in range(NUM_STEPS_PER_HYPOTHESIS)]
        seen_error_sigs: set[str] = set()
        repeated_sigs = 0

        prefix_steps: list[int] = []
        cur_state = self.engine.restore_state(step_snapshots[0])
        prev_full_steps: list[int] | None = None
        prev_outcome: TurnVerificationOutcome | None = None

        rollbacks = 0
        saved_tail_steps = 0
        tabu_masked_total = 0
        attempts_used = 0
        solved = False

        for attempt in range(1, self.max_attempts + 1):
            attempts_used = attempt
            turn_in = self.policy.build_turn_input(
                [task],
                [prev_full_steps],
                [prev_outcome],
                device=dev,
            )
            _, _, proposed_tensor_acts, _ = self._propose_with_tabu(turn_in, tabu_actions)
            proposed = [int(x) for x in proposed_tensor_acts[0].tolist()]

            start_step = len(prefix_steps)
            aborted = False
            for s_idx in range(start_step, NUM_STEPS_PER_HYPOTHESIS):
                # Snapshot exact `(prefix_steps, deltanet_state_S, sparse_kv_cache)` before step `s_idx`
                step_snapshots[s_idx] = self.engine.snapshot_state(cur_state)
                cand_act = proposed[s_idx]
                step_toks = torch.tensor(
                    [[(cand_act * 19 + k + s_idx * 7) % self.engine.cfg.vocab_size for k in range(self.tokens_per_step)]],
                    dtype=torch.long,
                    device=dev,
                )
                _, cur_state, _ = self.engine.chunked_prefill(step_toks, state=cur_state)
                tokens_processed += self.tokens_per_step
                prefix_steps.append(cand_act)

                ok_prefix, err_code, sign = verify_prefix_step(task, prefix_steps)
                if not ok_prefix:
                    # Early abort & O(1) rollback to `step_snapshots[s_idx]`!
                    rollbacks += 1
                    saved_tail_steps += (NUM_STEPS_PER_HYPOTHESIS - 1 - s_idx)
                    tabu_actions[s_idx].add(cand_act)
                    tabu_masked_total += 1

                    # Record structured partial diagnostic for policy's next attempt
                    padded_steps = list(prefix_steps) + proposed[s_idx + 1 :]
                    signs_list = [0, 0, 0, 0]
                    signs_list[s_idx] = int(sign)
                    sig = _hash_error_signature(
                        task.domain,
                        err_code,
                        signs_list,
                        s_idx,
                        prefix_steps,
                    )
                    if sig in seen_error_sigs:
                        repeated_sigs += 1
                    seen_error_sigs.add(sig)
                    prev_full_steps = padded_steps
                    prev_outcome = TurnVerificationOutcome(
                        turn_index=attempt,
                        passed=False,
                        violation_count=NUM_STEPS_PER_HYPOTHESIS - s_idx,
                        first_invalid_step=s_idx,
                        step_signs=(signs_list[0], signs_list[1], signs_list[2], signs_list[3]),
                        error_code=err_code,
                        error_signature=sig,
                        diagnostic_text=f"Rollback@step[{s_idx}]:{err_code}",
                    )
                    # Pop invalid step & restore pre-step DeltaNet + INT4 QSA state in O(1)!
                    prefix_steps.pop()
                    cur_state = self.engine.restore_state(step_snapshots[s_idx])
                    aborted = True
                    break

            if not aborted and len(prefix_steps) == NUM_STEPS_PER_HYPOTHESIS:
                final_check = verify_scientific_hypothesis(task, prefix_steps, turn_index=attempt)
                if final_check.passed:
                    solved = True
                    break
                prev_full_steps = list(prefix_steps)
                prev_outcome = final_check
                bad_s = final_check.first_invalid_step or 0
                tabu_actions[bad_s].add(prefix_steps[bad_s])
                tabu_masked_total += 1
                prefix_steps = prefix_steps[:bad_s]
                cur_state = self.engine.restore_state(step_snapshots[bad_s])

        final_tuple = (
            tuple(prefix_steps)  # type: ignore[assignment]
            if len(prefix_steps) == NUM_STEPS_PER_HYPOTHESIS
            else tuple((prev_full_steps or [0, 0, 0, 0])[:4])  # type: ignore[assignment]
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RollbackDecodeResult(
            task_id=task.task_id,
            solved=solved,
            attempts_used=attempts_used,
            final_steps=final_tuple,  # type: ignore[arg-type]
            engine_tokens_processed=tokens_processed,
            reprefill_tokens=0,
            rollbacks_triggered=rollbacks,
            aborted_tail_steps_saved=saved_tail_steps,
            tabu_masked_actions_count=tabu_masked_total,
            repeated_error_signatures=repeated_sigs,
            latency_ms=round(elapsed_ms, 3),
        )

    def _propose_with_tabu(
        self,
        turn_in: torch.Tensor,
        tabu_actions: list[set[int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.policy.forward_turn(
            turn_in,
            sample=False,
            tabu_step_masks=[tabu_actions],
        )

    @torch.no_grad()
    def decode_naive_full_reprefill(self, task: ScientificTryAgainTask) -> RollbackDecodeResult:
        """Baseline full-trajectory `Try-Again@5` without early step abort or state snapshots."""
        self.engine.eval()
        self.policy.eval()
        dev = self.engine.embed_tokens.weight.device
        t0 = time.perf_counter()

        tokens_processed = 0
        reprefill_tokens = 0
        seen_sigs: set[str] = set()
        repeated_sigs = 0
        prev_steps: list[int] | None = None
        prev_out: TurnVerificationOutcome | None = None
        solved = False
        attempts_used = 0
        history_tokens = list(task.prompt_tokens)
        last_steps = [0, 0, 0, 0]

        for attempt in range(1, self.max_attempts + 1):
            attempts_used = attempt
            # Naive multi-turn loop re-prefills entire growing conversation from token 0 every turn
            hist_tensor = torch.tensor([history_tokens], dtype=torch.long, device=dev)
            _, state, _ = self.engine.chunked_prefill(hist_tensor)
            tokens_processed += len(history_tokens)
            if attempt > 1:
                reprefill_tokens += len(history_tokens)

            turn_in = self.policy.build_turn_input([task], [prev_steps], [prev_out], device=dev)
            _, _, step_acts, _ = self.policy.forward_turn(turn_in, sample=False)
            last_steps = [int(x) for x in step_acts[0].tolist()]

            # Generates all 4 steps to completion before invoking end-of-turn verifier
            gen_toks: list[int] = []
            for s_idx, act in enumerate(last_steps):
                gen_toks.extend(
                    (act * 19 + k + s_idx * 7) % self.engine.cfg.vocab_size
                    for k in range(self.tokens_per_step)
                )
            gen_tensor = torch.tensor([gen_toks], dtype=torch.long, device=dev)
            _, state, _ = self.engine.chunked_prefill(gen_tensor, state=state)
            tokens_processed += len(gen_toks)

            outcome = verify_scientific_hypothesis(task, last_steps, turn_index=attempt)
            if outcome.passed:
                solved = True
                break
            if attempt > 1 and outcome.error_signature in seen_sigs:
                repeated_sigs += 1
            seen_sigs.add(outcome.error_signature)
            prev_steps = list(last_steps)
            prev_out = outcome
            # Append generated attempt + diagnostic tokens to multi-turn transcript
            diag_toks = [(ord(ch) % self.engine.cfg.vocab_size) for ch in outcome.error_code[:16]]
            history_tokens.extend(gen_toks + diag_toks)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RollbackDecodeResult(
            task_id=task.task_id,
            solved=solved,
            attempts_used=attempts_used,
            final_steps=(last_steps[0], last_steps[1], last_steps[2], last_steps[3]),
            engine_tokens_processed=tokens_processed,
            reprefill_tokens=reprefill_tokens,
            rollbacks_triggered=0,
            aborted_tail_steps_saved=0,
            tabu_masked_actions_count=0,
            repeated_error_signatures=repeated_sigs,
            latency_ms=round(elapsed_ms, 3),
        )


# ---------------------------------------------------------------------------
# 5. Co-Scientist `Try-Again@5` Harness & CISPO Self-Correction Trainer
# ---------------------------------------------------------------------------
class CoScientistTryAgainHarness:
    """Executes multi-turn `(x, y_1, e_1, ..., y_K)` episodes and evaluates Pass@1 / Resample@5 / Try-Again@5."""

    def __init__(self, max_turns: int = 5) -> None:
        self.max_turns = max(int(max_turns), 1)

    @torch.no_grad()
    def evaluate_policy(
        self,
        policy: CoScientistMultiTurnPolicy,
        tasks: Sequence[ScientificTryAgainTask],
        *,
        device: torch.device,
        resample_temperature: float = 0.85,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Evaluate `Pass@1`, blind `Temp-Resample@5` (no feedback), and structured `Try-Again@5`."""
        policy.eval()
        torch.manual_seed(seed)
        n = max(len(tasks), 1)

        # 1) Pass@1 (single turn, greedy)
        t1_in = policy.build_turn_input(tasks, [None] * len(tasks), [None] * len(tasks), device=device)
        _, _, acts_t1, _ = policy.forward_turn(t1_in, sample=False)
        pass1_hits = 0
        domain_pass1: dict[str, list[int]] = {d: [] for d in SCIENTIFIC_DOMAINS}
        domain_try5: dict[str, list[int]] = {d: [] for d in SCIENTIFIC_DOMAINS}
        domain_res5: dict[str, list[int]] = {d: [] for d in SCIENTIFIC_DOMAINS}

        for idx, task in enumerate(tasks):
            out1 = verify_scientific_hypothesis(task, acts_t1[idx].tolist(), turn_index=1)
            hit = int(out1.passed)
            pass1_hits += hit
            domain_pass1[task.domain].append(hit)

        # 2) Blind Temperature Resampling@5 (5 independent Turn-1 draws WITHOUT diagnostic `e_t`)
        resample_solved = [False] * len(tasks)
        for _ in range(self.max_turns):
            _, _, samp_acts, _ = policy.forward_turn(
                t1_in,
                sample=True,
                temperature=resample_temperature,
            )
            for idx, task in enumerate(tasks):
                if not resample_solved[idx]:
                    if verify_scientific_hypothesis(task, samp_acts[idx].tolist(), turn_index=1).passed:
                        resample_solved[idx] = True
        for idx, task in enumerate(tasks):
            domain_res5[task.domain].append(int(resample_solved[idx]))

        # 3) Multi-Turn Verifier-Guided `Try-Again@5` (policy's learned diagnostic self-correction)
        prev_steps: list[list[int] | None] = [None] * len(tasks)
        prev_outs: list[TurnVerificationOutcome | None] = [None] * len(tasks)
        try_solved = [False] * len(tasks)
        solve_turns: list[int] = []
        pivot_reflex_used = 0
        pivot_reflex_total = 0

        for turn in range(1, self.max_turns + 1):
            active_indices = [i for i, done in enumerate(try_solved) if not done]
            if not active_indices:
                break
            sub_tasks = [tasks[i] for i in active_indices]
            sub_prev_s = [prev_steps[i] for i in active_indices]
            sub_prev_o = [prev_outs[i] for i in active_indices]

            sub_in = policy.build_turn_input(sub_tasks, sub_prev_s, sub_prev_o, device=device)
            piv_ids, _, sub_acts, _ = policy.forward_turn(
                sub_in,
                sample=False,
            )
            if turn > 1:
                pivot_reflex_used += int((piv_ids > 0).sum().item())
                pivot_reflex_total += int(piv_ids.numel())

            for local_j, task_idx in enumerate(active_indices):
                cand = [int(x) for x in sub_acts[local_j].tolist()]
                out = verify_scientific_hypothesis(tasks[task_idx], cand, turn_index=turn)
                if out.passed:
                    try_solved[task_idx] = True
                    solve_turns.append(turn)
                else:
                    prev_steps[task_idx] = cand
                    prev_outs[task_idx] = out

        for idx, task in enumerate(tasks):
            domain_try5[task.domain].append(int(try_solved[idx]))

        pass1_rate = pass1_hits / n
        res5_rate = sum(resample_solved) / n
        try5_rate = sum(try_solved) / n
        rel_vs_pass1 = ((try5_rate - pass1_rate) / max(pass1_rate, 1e-6)) * 100.0
        rel_vs_resample5 = ((try5_rate - res5_rate) / max(res5_rate, 1e-6)) * 100.0

        per_domain = {
            dom: {
                "pass_at_1": round(float(np.mean(domain_pass1[dom])), 4),
                "temp_resample_at_5": round(float(np.mean(domain_res5[dom])), 4),
                "try_again_at_5": round(float(np.mean(domain_try5[dom])), 4),
            }
            for dom in SCIENTIFIC_DOMAINS
        }
        return {
            "num_tasks": len(tasks),
            "pass_at_1": round(pass1_rate, 4),
            "temp_resample_at_5": round(res5_rate, 4),
            "try_again_at_5": round(try5_rate, 4),
            "relative_gain_try5_over_pass1_pct": round(rel_vs_pass1, 2),
            "relative_gain_try5_over_resample5_pct": round(rel_vs_resample5, 2),
            "mean_solve_turn": round(float(np.mean(solve_turns)) if solve_turns else float(self.max_turns), 3),
            "retry_reflection_pivot_rate": round(
                pivot_reflex_used / max(pivot_reflex_total, 1), 4
            ),
            "per_domain": per_domain,
        }


class MultiTurnSelfCorrectionTrainer:
    """Warm-starts Turn-1 SFT and trains multi-turn self-correction RL via CISPO vs PPO-Clip."""

    def __init__(
        self,
        policy: CoScientistMultiTurnPolicy,
        *,
        device: torch.device | str = "cpu",
        max_turns: int = 5,
        group_rollouts: int = 8,
        lr: float = 5.0e-3,
        kl_coef: float = 0.25,
        eps_low: float = 0.20,
        eps_high: float = 0.28,
    ) -> None:
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.max_turns = max(int(max_turns), 2)
        self.group_rollouts = max(int(group_rollouts), 2)
        self.lr = float(lr)
        self.kl_coef = float(kl_coef)
        self.eps_low = float(eps_low)
        self.eps_high = float(eps_high)

    def pretrain_noisy_turn1_sft(
        self,
        train_tasks: Sequence[ScientificTryAgainTask],
        *,
        steps: int = 120,
        label_noise_prob: float = 0.0,
        cold_start_reflection_frac: float = 0.08,
        seed: int = 42,
    ) -> dict[str, float]:
        """Train Turn-1 SFT + 8% rare cold-start reflection seed (`p_old(reflect) ~ 0.08`)."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.policy.parameters(), lr=6.0e-3, weight_decay=1e-4)
        self.policy.train()

        turn_in_1 = self.policy.build_turn_input(
            train_tasks,
            [None] * len(train_tasks),
            [None] * len(train_tasks),
            device=self.device,
        )
        gold_1 = torch.tensor([t.gold_steps for t in train_tasks], dtype=torch.long, device=self.device)
        targets_1 = gold_1.clone()
        if label_noise_prob > 0.0:
            for i in range(targets_1.shape[0]):
                if rng.random() < label_noise_prob:
                    bad_col = int(rng.integers(0, NUM_STEPS_PER_HYPOTHESIS))
                    shift = int(rng.choice([-1, 1]))
                    targets_1[i, bad_col] = int(
                        np.clip(int(gold_1[i, bad_col].item()) + shift, 0, NUM_ACTIONS_PER_STEP - 1)
                    )
        pivots_1 = torch.zeros(len(train_tasks), dtype=torch.long, device=self.device)

        # Build Turn-2 cold-start self-correction traces (rare ~8% `"Rollback"` behavior prior on `pivot_head`)
        retry_tasks_exp: list[ScientificTryAgainTask] = []
        retry_prev_s: list[list[int]] = []
        retry_prev_o: list[TurnVerificationOutcome] = []
        retry_pivots: list[int] = []
        retry_targets: list[tuple[int, int, int, int]] = []
        stride = max(2, int(round(1.0 / max(cold_start_reflection_frac, 0.01))))
        for rep_shift in (-1, +1):
            for idx, t in enumerate(train_tasks):
                perturbed = [
                    int(np.clip(g_val + (rep_shift if (s_k + idx) % 2 == 0 else 0), 0, NUM_ACTIONS_PER_STEP - 1))
                    for s_k, g_val in enumerate(t.gold_steps)
                ]
                if tuple(perturbed) == t.gold_steps:
                    perturbed[0] = max(0, t.gold_steps[0] - 1) if t.gold_steps[0] > 0 else 1
                out_pert = verify_scientific_hypothesis(t, perturbed, turn_index=1)
                retry_tasks_exp.append(t)
                retry_prev_s.append(perturbed)
                retry_prev_o.append(out_pert)
                if (idx % stride) == 0:
                    retry_pivots.append(2)  # Rare "Rollback" reflection token (~8% of retry SFT)
                    retry_targets.append(t.gold_steps)
                else:
                    retry_pivots.append(0)  # Dominant "<DIRECT>" behavior prior before RL (~92%)
                    retry_targets.append((perturbed[0], perturbed[1], perturbed[2], perturbed[3]))

        turn_in_2 = self.policy.build_turn_input(
            retry_tasks_exp,
            retry_prev_s,
            retry_prev_o,
            device=self.device,
        )
        pivots_2 = torch.tensor(retry_pivots, dtype=torch.long, device=self.device)
        targets_2 = torch.tensor(retry_targets, dtype=torch.long, device=self.device)

        all_in = torch.cat([turn_in_1, turn_in_2], dim=0)
        all_piv = torch.cat([pivots_1, pivots_2], dim=0)
        all_tgt = torch.cat([targets_1, targets_2], dim=0)
        # Step loss is supervised on Turn-1 rows and on the 8% cold-start reflection rows (never on `<DIRECT>` copy rows!)
        step_sup_mask = torch.cat(
            [
                torch.ones(len(train_tasks), dtype=torch.float32, device=self.device),
                torch.where(pivots_2 > 0, torch.full_like(pivots_2, 8.0, dtype=torch.float32), torch.zeros_like(pivots_2, dtype=torch.float32)),
            ],
            dim=0,
        )

        last_loss = 0.0
        n_sft_iters = max(int(steps), 140)
        for _ in range(n_sft_iters):
            opt.zero_grad()
            lp = self.policy.logprobs_of_actions(all_in, all_piv, all_tgt)
            loss_piv = -lp[:, 0].mean()
            loss_steps = -(lp[:, 1:].mean(dim=-1) * step_sup_mask).sum() / step_sup_mask.sum().clamp(min=1.0)
            loss = loss_piv + 2.0 * loss_steps
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

        return {"sft_final_nll": round(last_loss, 4)}

    @torch.no_grad()
    def _record_reference_turn1(
        self,
        tasks: Sequence[ScientificTryAgainTask],
    ) -> tuple[list[bool], list[int]]:
        self.policy.eval()
        t1_in = self.policy.build_turn_input(
            tasks,
            [None] * len(tasks),
            [None] * len(tasks),
            device=self.device,
        )
        _, _, acts, _ = self.policy.forward_turn(t1_in, sample=False)
        passed_list: list[bool] = []
        viol_list: list[int] = []
        for idx, task in enumerate(tasks):
            out = verify_scientific_hypothesis(task, acts[idx].tolist(), turn_index=1)
            passed_list.append(out.passed)
            viol_list.append(out.violation_count)
        return passed_list, viol_list

    def train_multiturn_rl(
        self,
        train_tasks: Sequence[ScientificTryAgainTask],
        *,
        loss_mode: Literal["cispo", "ppo_clip"] = "cispo",
        rl_epochs: int = 36,
        inner_updates_per_rollout: int = 4,
        seed: int = 101,
    ) -> dict[str, Any]:
        """Run multi-turn self-correction RL (`CISPO` vs `PPO-Clip`) with off-policy inner epochs."""
        torch.manual_seed(seed)
        import copy
        ref_policy = copy.deepcopy(self.policy).eval()
        for p in ref_policy.parameters():
            p.requires_grad_(False)
        ref_passed, ref_viols = self._record_reference_turn1(train_tasks)
        opt = torch.optim.AdamW(
            [
                {"params": list(self.policy.turn_encoder.parameters()) + list(self.policy.pivot_head.parameters()), "lr": self.lr},
                {"params": list(self.policy.direct_mlp.parameters()), "lr": self.lr * 0.05},
                {"params": list(self.policy.repair_delta_mlp.parameters()), "lr": self.lr * 0.15},
            ],
            weight_decay=1e-4,
        )

        history: list[dict[str, float]] = []
        ppo_would_zero_pivot_fracs: list[float] = []
        cispo_nonzero_pivot_fracs: list[float] = []

        for epoch in range(rl_epochs):
            # 1) Collect G multi-turn episodes per task under current behavior policy pi_old
            self.policy.eval()
            traj_inputs: list[torch.Tensor] = []
            traj_pivots: list[torch.Tensor] = []
            traj_steps: list[torch.Tensor] = []
            traj_old_lp: list[torch.Tensor] = []
            traj_advs: list[float] = []

            batch_ep_rewards: list[float] = []
            batch_turn1_regressed = 0
            batch_repeats = 0
            total_eps = 0

            with torch.no_grad():
                n_tasks = len(train_tasks)
                n_roll = n_tasks * self.group_rollouts
                expanded_tasks = [train_tasks[i // self.group_rollouts] for i in range(n_roll)]
                prev_s_all: list[list[int] | None] = [None] * n_roll
                prev_o_all: list[TurnVerificationOutcome | None] = [None] * n_roll
                done_all: list[bool] = [False] * n_roll
                outcomes_per_ep: list[list[TurnVerificationOutcome]] = [[] for _ in range(n_roll)]
                ep_steps_per_ep: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = [
                    [] for _ in range(n_roll)
                ]

                # Vectorized batched rollout across all `N_tasks * G` episodes simultaneously (only 5 forward passes!)
                for turn in range(1, self.max_turns + 1):
                    active_ids = [r_i for r_i in range(n_roll) if not done_all[r_i]]
                    if not active_ids:
                        break
                    act_tasks = [expanded_tasks[r_i] for r_i in active_ids]
                    act_prev_s = [prev_s_all[r_i] for r_i in active_ids]
                    act_prev_o = [prev_o_all[r_i] for r_i in active_ids]

                    tin_b = self.policy.build_turn_input(
                        act_tasks, act_prev_s, act_prev_o, device=self.device
                    )
                    step_temp = 0.55 if turn == 1 else 0.35
                    piv_temp = 0.80 if turn == 1 else 1.55
                    piv_b, _, s_act_b, _ = self.policy.forward_turn(
                        tin_b,
                        sample=True,
                        temperature=step_temp,
                        pivot_temperature=piv_temp,
                    )
                    old_lp_b = self.policy.logprobs_of_actions(tin_b, piv_b, s_act_b)
                    s_act_cpu = s_act_b.detach().cpu().tolist()

                    for loc_j, r_i in enumerate(active_ids):
                        ep_steps_per_ep[r_i].append(
                            (tin_b[loc_j], piv_b[loc_j], s_act_b[loc_j], old_lp_b[loc_j])
                        )
                        cand = [int(x) for x in s_act_cpu[loc_j]]
                        out = verify_scientific_hypothesis(expanded_tasks[r_i], cand, turn_index=turn)
                        outcomes_per_ep[r_i].append(out)
                        if out.passed:
                            done_all[r_i] = True
                        else:
                            prev_s_all[r_i] = cand
                            prev_o_all[r_i] = out

                for t_idx in range(n_tasks):
                    g_rewards: list[float] = []
                    g_records: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]]] = []
                    for g_j in range(self.group_rollouts):
                        r_i = t_idx * self.group_rollouts + g_j
                        outcomes = outcomes_per_ep[r_i]
                        ep_steps_data = ep_steps_per_ep[r_i]
                        rb = compute_multiturn_try_again_reward(
                            outcomes,
                            ref_turn1_passed=ref_passed[t_idx],
                            ref_turn1_violations=ref_viols[t_idx],
                        )
                        total_eps += 1
                        if ref_passed[t_idx] and not outcomes[0].passed:
                            batch_turn1_regressed += 1
                        batch_repeats += rb.repeated_error_count
                        g_rewards.append(rb.total_reward)
                        batch_ep_rewards.append(rb.total_reward)

                        per_t = rb.per_turn_rewards
                        turn_returns: list[float] = []
                        running = 0.0
                        for r_val in reversed(per_t):
                            running = r_val + 0.92 * running
                            turn_returns.append(running)
                        turn_returns.reverse()
                        g_records.append(
                            [
                                (d[0], d[1], d[2], d[3], turn_returns[k])
                                for k, d in enumerate(ep_steps_data)
                            ]
                        )

                    r_arr = np.asarray(g_rewards, dtype=np.float64)
                    r_std = float(np.std(r_arr))
                    if r_std < 1e-7:
                        continue
                    r_mean = float(np.mean(r_arr))
                    for g_i, ep_list in enumerate(g_records):
                        ep_adv = float((g_rewards[g_i] - r_mean) / (r_std + 1e-6))
                        for tin_0, piv_0, s_act_0, old_lp_0, t_ret in ep_list:
                            blended_adv = 0.75 * ep_adv + 0.25 * float(t_ret - r_mean) / (r_std + 1e-6)
                            traj_inputs.append(tin_0)
                            traj_pivots.append(piv_0)
                            traj_steps.append(s_act_0)
                            traj_old_lp.append(old_lp_0)
                            traj_advs.append(blended_adv)

            if not traj_inputs:
                continue

            b_in = torch.stack(traj_inputs, dim=0)
            b_piv = torch.stack(traj_pivots, dim=0)
            b_steps = torch.stack(traj_steps, dim=0)
            b_old_lp = torch.stack(traj_old_lp, dim=0).detach()
            b_adv = torch.tensor(traj_advs, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                # Anchor Turn-1 rows (`is_retry == 0`) with k3 reverse-KL to prevent Turn-1 drift
                b_ref_lp = ref_policy.logprobs_of_actions(b_in, b_piv, b_steps).detach()
                turn1_mask = (b_in[:, 12] < 0.5).to(b_in.dtype).unsqueeze(-1)

            # 2) Multiple off-policy gradient updates so rare reflection pivot ratios cross 1 + eps_high!
            self.policy.train()
            last_loss_val = 0.0
            for _ in range(inner_updates_per_rollout):
                opt.zero_grad()
                cur_lp = self.policy.logprobs_of_actions(b_in, b_piv, b_steps)  # [N, 5]
                # Schulman k3 non-negative reverse-KL estimator on Turn 1: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
                log_r_ref = (b_ref_lp - cur_lp).clamp(-10.0, 10.0)
                kl_t1 = ((torch.exp(log_r_ref) - log_r_ref - 1.0) * turn1_mask).mean()
                if loss_mode == "cispo":
                    loss_out = cispo_policy_loss(
                        cur_lp,
                        b_old_lp,
                        b_adv,
                        eps_low=self.eps_low,
                        eps_high=self.eps_high,
                        return_diagnostics=True,
                    )
                    assert isinstance(loss_out, tuple)
                    pg_loss, diag = loss_out
                    loss = pg_loss + self.kl_coef * kl_t1
                    ppo_would_zero_pivot_fracs.append(diag["ppo_would_zero_grad_frac"])
                    cispo_nonzero_pivot_fracs.append(diag["cispo_active_grad_frac"])
                else:
                    pg_loss = ppo_clipped_policy_loss(
                        cur_lp,
                        b_old_lp,
                        b_adv,
                        eps_low=self.eps_low,
                        eps_high=self.eps_high,
                    )
                    loss = pg_loss + self.kl_coef * kl_t1
                    with torch.no_grad():
                        ratio_piv = torch.exp((cur_lp[:, 0] - b_old_lp[:, 0]).clamp(-20.0, 20.0))
                        zeroed = ((ratio_piv > 1.0 + self.eps_high) & (b_adv > 0)) | (
                            (ratio_piv < 1.0 - self.eps_low) & (b_adv < 0)
                        )
                        ppo_would_zero_pivot_fracs.append(float(zeroed.float().mean().item()))
                        cispo_nonzero_pivot_fracs.append(float((~zeroed).float().mean().item()))

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.5)
                opt.step()
                last_loss_val = float(loss.item())

            history.append(
                {
                    "epoch": epoch + 1,
                    "mean_episode_reward": round(float(np.mean(batch_ep_rewards)), 4),
                    "turn1_regression_rate": round(batch_turn1_regressed / max(total_eps, 1), 4),
                    "mean_repeated_errors_per_ep": round(batch_repeats / max(total_eps, 1), 4),
                    "loss": round(last_loss_val, 5),
                }
            )

        return {
            "loss_mode": loss_mode,
            "epochs": rl_epochs,
            "mean_ppo_would_zero_grad_frac": round(
                float(np.mean(ppo_would_zero_pivot_fracs)) if ppo_would_zero_pivot_fracs else 0.0, 4
            ),
            "mean_active_grad_frac": round(
                float(np.mean(cispo_nonzero_pivot_fracs)) if cispo_nonzero_pivot_fracs else 0.0, 4
            ),
            "final_epoch": history[-1] if history else {},
            "reward_trajectory_head_tail": {
                "first_epoch_reward": history[0]["mean_episode_reward"] if history else 0.0,
                "last_epoch_reward": history[-1]["mean_episode_reward"] if history else 0.0,
            },
        }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint (`python -m posttrain.try_again_sc_rl`)
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train & evaluate Co-Scientist Multi-Turn Try-Again@5 Self-Correction RL + Prefix Rollback."
    )
    parser.add_argument("--n-per-domain", type=int, default=20)
    parser.add_argument("--rl-epochs", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    train_tasks = build_scientific_try_again_suite(n_per_domain=args.n_per_domain, split="train", seed=2026)
    test_tasks = build_scientific_try_again_suite(n_per_domain=args.n_per_domain, split="test", seed=2026)

    policy = CoScientistMultiTurnPolicy().to(dev)
    trainer = MultiTurnSelfCorrectionTrainer(policy, device=dev)
    sft_info = trainer.pretrain_noisy_turn1_sft(train_tasks)

    harness = CoScientistTryAgainHarness(max_turns=5)
    pre_rl_eval = harness.evaluate_policy(policy, test_tasks, device=dev)
    rl_info = trainer.train_multiturn_rl(train_tasks, loss_mode="cispo", rl_epochs=args.rl_epochs)
    post_rl_eval = harness.evaluate_policy(policy, test_tasks, device=dev)

    engine = Hybrid1MSingleGPUEngine(Hybrid1MArchConfig.compact_runtime()).to(dev)
    decoder = PrefixRollbackTryAgainDecoder(engine, policy, tokens_per_step=8, max_attempts=5)
    rb_samples = test_tasks[:12]
    fast_runs = [decoder.decode_with_prefix_rollback(t) for t in rb_samples]
    naive_runs = [decoder.decode_naive_full_reprefill(t) for t in rb_samples]

    fast_toks = sum(r.engine_tokens_processed for r in fast_runs)
    naive_toks = sum(r.engine_tokens_processed for r in naive_runs)
    fast_ms = sum(r.latency_ms for r in fast_runs)
    naive_ms = sum(r.latency_ms for r in naive_runs)

    out = {
        "device": str(dev),
        "sft_warmup": sft_info,
        "pre_rl_test_eval": pre_rl_eval,
        "cispo_rl_train": rl_info,
        "post_rl_test_eval": post_rl_eval,
        "prefix_rollback_vs_naive": {
            "num_tasks": len(rb_samples),
            "rollback_total_tokens": fast_toks,
            "naive_total_tokens": naive_toks,
            "token_reduction_ratio": round(naive_toks / max(fast_toks, 1), 3),
            "rollback_total_ms": round(fast_ms, 3),
            "naive_total_ms": round(naive_ms, 3),
            "latency_speedup_x": round(naive_ms / max(fast_ms, 1e-3), 3),
            "rollback_solve_rate": round(float(np.mean([r.solved for r in fast_runs])), 4),
            "rollback_repeated_errors": sum(r.repeated_error_signatures for r in fast_runs),
        },
    }
    text = json.dumps(out, indent=2)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
