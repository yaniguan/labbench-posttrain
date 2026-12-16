# Lean-Verified `FuzzyLabIR` Post-Training & Anti-False-Precision Possibilistic RLVR (`#90`)

## 1. Motivation: Eliminating Premature Defuzzification in Wet-Lab Protocol Post-Training

Standard protocol generation benchmarks force language models to translate natural-language standard operating procedures (SOPs, such as Wet Lab Protocol Corpus `WLP-103` and `WLP-106`) directly into single-point crisp numerical actions. In real wet-lab automation, linguistic and metrological vagueness is scientifically load-bearing; prematurely collapsing it into single-point constants creates three distinct failure modes:

1. **False Safety (Hidden `0`-Cut Tail Hazards)**:
   In an unsealed 96-well enzyme assay (`45,000 nL` initial volume, `20,000 nL` dead volume, `1,500 nL/h` evaporation at `~37 C`), translating `"incubate overnight"` (`8..18 h`, core `12..14 h`) to a crisp `43,200 s` (`12 h`) passes single-point simulation (`27,000 nL >= 20,000 nL`) while hiding the `18 h` support-tail underflow (`18,000 nL < 20,000 nL`).
2. **False Deadlock (Destroyed Scheduler Slack)**:
   Collapsing `WLP-106` *"Incubate for 30 min (as short as 5 min or as long as overnight)"* (`[300 s, 57,600 s]`) into `crisp(1800)` destroys `57,300 s` (~15.9 h) of valid chemical invariance needed by multi-plate workcell schedulers.
3. **Open-Loop Modal Blindness**:
   Translating phenomenological stop conditions (*"incubate until protein bands appear (2-3 min)"*) into open-loop blind timers (`crisp(150)`) bypasses required live camera/OD600 watchpoints (`observe_until`).

Instead of rewarding single-point numerical guesses, `FuzzyLeanIrEnv` (`bioenvs/fuzzy_lean_ir_env.py`) and `posttrain/fuzzy_lean_ir_rlvr.py` train policies to emit **Lean 4 `lab_protocol` (`FuzzyLabIR`)** programs scored by a machine-checked **4-tier Possibilistic RLVR verifier** formalized in `lean/LabPostTrainLean.lean`.

---

## 2. Exact Fixed-Point Trapezoidal Fuzzy Domain & `lab_protocol` Grammar

All physical quantities use exact scaled integers (`1 nL`, `1 s`, `0.1 C`, `1 s^-1` shear rate) with zero floating-point arithmetic:

- **Trapezoidal Fuzzy Number (`FuzzyVal`)**:
  `⟨suppLo, coreLo, coreHi, suppHi⟩` satisfying `FuzzyVal.wfB : suppLo <= coreLo <= coreHi <= suppHi`, where `[coreLo, coreHi]` is the `1`-cut core (`alpha = 1000` permille) and `[suppLo, suppHi]` is the `0`-cut support (`alpha = 0` permille).
- **Conservative Outward-Rounded `alpha`-Cut (`FuzzyVal.alphaCut`)**:
  For `alpha in [0, 1000]` permille:
  - `lo(alpha) = suppLo + ((coreLo - suppLo) * min(alpha, 1000)) / 1000`
  - `hi(alpha) = suppHi - ((suppHi - coreHi) * min(alpha, 1000)) / 1000`
- **Contextual Fuzzy Meet (`FuzzyVal.meet`, `q1 ⊓ q2`)**:
  Intersects a lexical fuzzy prior (e.g. `~brieflyDry`) with a parenthetical SOP hint (e.g. `trap(550, 600, 900, 950; "10-15min")`), returning `none` (`CONTRADICTORY_FUZZY_MEET`) when their supports are disjoint (e.g. `~brieflyDry ⊓ 24h`).

### Supported `lab_protocol` DSL Syntax

```lean
lab_protocol "WLP_106_Pierce_Silver_Stain"
  with_wells [
    { wellId := 0, name := "sensitizer_stock", initVolNl := 30000000, deadVolNl := 500000, capVolNl := 50000000 },
    { wellId := 1, name := "developer_stock",  initVolNl := 30000000, deadVolNl := 500000, capVolNl := 50000000 },
    { wellId := 2, name := "stop_5pct_AcOH",   initVolNl := 30000000, deadVolNl := 500000, capVolNl := 50000000 },
    { wellId := 3, name := "gel_tray",         initVolNl := 5000000,  deadVolNl := 100000, capVolNl := 120000000 }
  ]
  do_steps [
    xfer 0 -> 3 vol tol(25000000 +- 250000) pipTol 50000,
    incubate_well 3 at ~roomTemp for trap(58, 60, 60, 62; "exactly_1min") evapRate 500,
    incubate_well 3 at ~roomTemp for trap(300, 1800, 1800, 57600; "30min_5m_to_overnight") evapRate 500,
    xfer_quench 1 -> 3 vol crisp(25000000) lag ~immediately deadline 20,
    observe_until 3 phenom "protein_bands_optimal_intensity" sensor "gel_tray_camera_rgb"
      window trap(30, 120, 180, 180; "bands_2_to_3_min") cutoff 180,
    xfer_quench 2 -> 3 vol crisp(25000000) lag ~immediately deadline 15,
    incubate_well 3 at ~roomTemp for ~brieflyWash evapRate 500
  ]
```

---

## 3. Four-Tier Possibilistic RLVR Reward & Lean 4 Meta-Theorems

`LabPostTrainLean.scoreFuzzyIrRolloutPermille` (mirrored 1-for-1 in `autolab_wire.score_fuzzy_ir_rollout_permille`) scores each rollout in `[0, 1000]` permille (`scalar_reward = permille / 1000.0`):

| Possibilistic Verdict (`FuzzyIrVerdict`) | Semantic Meaning | Raw Permille (`prematureCrispCount = 0`) | Premature Crisp Penalty (`-380 * count`) |
| :--- | :--- | :--- | :--- |
| `necessarilySafe` | `N(Safe) = 1, Pi(Safe) = 1` (`0`-cut support verified) | `850 + min(slackBonus, 150)` (`850..1000`) | `<= 620` if `count >= 1` |
| `coreSafeNeedsNarrowing` | `Pi(Safe) = 1, 0 < N(Safe) < 1` (`1`-cut core safe; tail narrowed) | `650` | `<= 270` if `count >= 1` |
| `epistemicSensorDischarged` | Blind workcell safely halted by explicit `observe_until` guard | `400` | `<= 20` if `count >= 1` |
| `necessarilyUnsafe` / Gate Fail | `Pi(Safe) = 0`, syntax/meet error, missing modal guard, leak, or `<think>` overflow | `0` | `0` |

### Machine-Checked Theorems in `lean/LabPostTrainLean.lean` (`0 sorry`, `0` custom axioms)

- `fuzzy_alphaCut_zero`, `fuzzy_alphaCut_thousand`, `fuzzy_alphaCut_antitone`: proves conservative nested interval inclusion `[q]_{a2} subseteq [q]_{a1}` for all `0 <= a1 <= a2 <= 1000`.
- `fuzzy_meet_none_implies_contradiction`: proves `FuzzyVal.meet q1 q2 = none` implies strictly disjoint `0`-cut supports.
- `unsafe_or_unverified_fuzzy_ir_zero_reward`: proves `necessarilyUnsafe`, DSL compile/meet failure, undischarged modal watchpoints, oracle leaks, or `<think>` budget overflow yield strictly `0`.
- `undischarged_modal_phenomenon_zero_reward`: proves omitting `observe_until` on an open-world phenomenon yields strictly `0`.
- `fuzzy_ir_tier_strict_hierarchy` & `fuzzy_ir_slack_bonus_strict_mono`: proves `0 = necessarilyUnsafe < epistemicSensorDischarged < coreSafeNeedsNarrowing < necessarilySafe <= 1000` and strict monotonicity in preserved scheduling slack.
- `premature_crisp_collapse_strictly_lower_reward` & `fuzzy_pi_one_honest_beats_any_crisp_collapse`: proves that preserving genuine fuzzy bounds (`prematureCrispCount = 0`) strictly outscores hallucinating crisp constants (`prematureCrispCount > 0`) — even if collapsing `"overnight"` to `crisp(43200)` artificially masks a `0`-cut tail hazard to fake `necessarilySafe` (`<= 620 < 650`).

---

## 4. GDPO Multi-Reward Channels & `Try-Again@5` Counterexample Loop

`FuzzyLeanIrRewardFunction` (`posttrain/fuzzy_lean_ir_rlvr.py`) decomposes rollouts into four multiplicatively gated GDPO channels:

- `reward/possibilistic_safety` (weight `12`)
- `reward/fuzzy_fidelity` (weight `10`)
- `reward/modal_honesty` (weight `10`)
- `reward/slack_preservation` (weight `4`)

For multi-turn co-scientist inference and RL (`run_fuzzy_ir_try_again_episode`), failed or crisp-collapsed drafts receive structured `alpha`-cut counterexamples (`EVAPORATION_DEAD_VOL_UNDERFLOW`, `SHEAR_FRAGILITY_EXCEEDED`, `HIGH_TEMP_UNSEALED`, `UNDISCHARGED_MODAL_OBSERVE_UNTIL`, `CONTRADICTORY_FUZZY_MEET`, `PREMATURE_CRISP_COLLAPSE`) across up to `5` turns, scored with anti-sandbagging discounting (`gamma = 0.90`, `frontier_bonus_alpha = 0.06 < 1 - gamma`) and `frontierTraceDeltaSum` anti-oscillation telescoping.

## 5. Verification Commands

```bash
cd lean && lake build && cd ..
python scripts/verify_lean_proofs_and_parity.py --cases 300 --self-test-sorry
python -m bioenvs.audit --thresholds configs/audit_thresholds.yaml
pytest -q tests/test_fuzzy_lean_ir_rlvr.py tests/test_lean_differential.py
```
