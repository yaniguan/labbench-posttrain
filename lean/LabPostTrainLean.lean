/-!
# LabPostTrainLean: Leak-Free Splits, Anti-Hack RLVR Rewards & Twin-Delta Process Credit
(`labbench-posttrain` · Layer L3)

Self-contained Lean 4.36.0 formalization extending the base L3 specification in the central
Auto-Lab Trust Regime (`yaniguan/auto-lab/tree/main/lean`, `AutoLabLean/L3_PostTrain.lean`
for Sections 1-3) with local `labbench-posttrain` multi-objective GDPO (both raw-channel
simplex aggregation and within-group standardized GDPO conservation) and Reverse-KL
SFT-anchor trust-region theorems (Sections 4-5):

1. **SplitGuard (`splitGuardDisjoint`, `checkSplitGuard`)**:
   Pairwise disjoint group/scaffold/DOI IDs across `train`, `val`, `test`, plus strict
   separation from `canaryGroups` (`LAB-Bench` evaluation-only holdout).
2. **Multiplicative Anti-Hack Reward (`RolloutRewardSpec`, `gatedRewardPermille`, `checkRolloutGate`)**:
   Format and auxiliary bonuses are gated to strictly `0` unless `coreScientificVerified = true`,
   `oracleFieldStripped = true`, and `thinkTokens ≤ maxThinkTokens`.
3. **Twin-Delta Step-Level Process Credit (`ProcessStepSpec`, `stepProcessBonusPermille`)**:
   Intermediate `<think>` drafts receive `0` process bonus whenever they fail to strictly
   reduce `violationCount` (`prevViolations ≤ currViolations`), exceed `maxThinkTokens`,
   leak oracle fields, or fail final `coreScientificVerified = true`, with anti-oscillation
   frontier telescoping bounded by initial violation count `v0`.
4. **Multi-Objective GDPO Raw-Channel Simplex & Within-Group Standardized Advantage (`#47`, `#55`)**:
   Enforces `≥ 2` channels, matching weight/channel arity, and strictly positive weight sum;
   distinguishes raw-channel simplex convex-combination upper bounds (`raw_channel_pareto_normalized_le_max` /
   `gdpo_pareto_normalized_le_max`) from per-channel dispersion-scaled within-group standardized
   GDPO advantages (`gdpoChannelZScoreScaled`, `gdpo_zero_spread_channel_zero`,
   `gdpo_standardized_multi_channel_sum_zero`).
5. **Reverse-KL SFT-Anchor Trust-Region Bound (`KLAnchorSpec`, `checkKLAnchor`)**:
   Enforces frozen SFT reference weights, strictly positive `klCoefPermille`, and bounded
   `klToSftPermille ≤ maxKlDriftPermille`, proving deterministic policy-drift bounds relative
   to the frozen `π_SFT` anchor.
6. **Possibilistic `FuzzyLabIR` Anti-False-Precision RLVR Verifier (`FuzzyVal`, `FuzzyIrVerdict`, `scoreFuzzyIrRolloutPermille`, `#90`)**:
   Exact fixed-point trapezoidal fuzzy quantities (`alphaCut` permille, `FuzzyVal.wfB`,
   `FuzzyVal.meet`), 4-tier possibilistic safety hierarchy (`necessarilySafe` + slack bonus >
   `coreSafeNeedsNarrowing` > `epistemicSensorDischarged` > `0` on `necessarilyUnsafe` /
   uncompiled / undischarged modal phenomenon), and strict anti-false-precision reward dominance
   over premature crisp collapse (`prematureCrispCount > 0`).
-/
namespace LabPostTrainLean

/-- Structured boundary violation reporting rule identifier and diagnostic detail. -/
structure RegimeViolation where
  repo   : String
  rule   : String
  detail : String
  deriving DecidableEq, Repr

/-- Return the first failing check in a list of `(holds, violation)` pairs. -/
def firstViolation : List (Bool × RegimeViolation) → Option RegimeViolation
  | [] => none
  | (true, _) :: rest => firstViolation rest
  | (false, v) :: _ => some v

@[simp] theorem firstViolation_nil : firstViolation [] = none := rfl

@[simp] theorem firstViolation_cons (b : Bool) (v : RegimeViolation)
    (rest : List (Bool × RegimeViolation)) :
    firstViolation ((b, v) :: rest) = none ↔ b = true ∧ firstViolation rest = none := by
  cases b <;> simp [firstViolation]

theorem firstViolation_none_iff (checks : List (Bool × RegimeViolation)) :
    firstViolation checks = none ↔ ∀ p ∈ checks, p.1 = true := by
  induction checks with
  | nil => simp [firstViolation]
  | cons hd tl ih =>
    rcases hd with ⟨b, v⟩
    cases b with
    | false => simp [firstViolation]
    | true => simp [firstViolation, ih]

/-! ## 1. SplitGuard: Group, Scaffold, DOI & Canary Disjointness -/

/-- Decidable disjointness predicate for split group/scaffold/DOI ID lists. -/
def splitGuardDisjoint (xs ys : List Nat) : Bool :=
  xs.all (fun x => !ys.contains x)

structure SplitManifest where
  trainGroups  : List Nat
  valGroups    : List Nat
  testGroups   : List Nat
  canaryGroups : List Nat
  deriving DecidableEq, Repr

def checkSplitGuard (m : SplitManifest) : Option RegimeViolation :=
  firstViolation
    [ (splitGuardDisjoint m.trainGroups m.valGroups &&
       splitGuardDisjoint m.trainGroups m.testGroups &&
       splitGuardDisjoint m.valGroups m.testGroups,
        { repo := "labbench-posttrain", rule := "splitguard_zero_group_leak",
          detail := "shared molecule scaffold, DOI, or protocol group leaked across train/val/test" }),
      (splitGuardDisjoint m.trainGroups m.canaryGroups &&
       splitGuardDisjoint m.valGroups m.canaryGroups,
        { repo := "labbench-posttrain", rule := "canary_eval_holdout",
          detail := "LAB-Bench canary item detected inside training or validation split" }) ]

/-- SplitGuard Zero-Leakage Theorem: if `checkSplitGuard m = none`, no group ID can appear
    in both `trainGroups` and `testGroups` (nor in `trainGroups` and `canaryGroups`). -/
theorem splitGuard_no_train_test_overlap (m : SplitManifest) (g : Nat)
    (hok : checkSplitGuard m = none)
    (htrain : g ∈ m.trainGroups) :
    g ∉ m.testGroups ∧ g ∉ m.canaryGroups := by
  unfold checkSplitGuard at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, Bool.and_eq_true,
             splitGuardDisjoint, List.all_eq_true] at hok
  rcases hok with ⟨⟨⟨_, hnotTestB⟩, _⟩, ⟨hnotCanB, _⟩⟩
  have hnotTest := hnotTestB g htrain
  have hnotCan  := hnotCanB g htrain
  simp only [Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at hnotTest hnotCan
  exact ⟨hnotTest, hnotCan⟩

/-- Validation-split isolation: if `checkSplitGuard m = none`, no group ID in `valGroups`
    appears in `testGroups` or `canaryGroups`. -/
theorem splitGuard_no_val_test_or_canary_overlap (m : SplitManifest) (g : Nat)
    (hok : checkSplitGuard m = none)
    (hval : g ∈ m.valGroups) :
    g ∉ m.testGroups ∧ g ∉ m.canaryGroups := by
  unfold checkSplitGuard at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, Bool.and_eq_true,
             splitGuardDisjoint, List.all_eq_true] at hok
  rcases hok with ⟨⟨_, hvalTestB⟩, ⟨_, hvalCanB⟩⟩
  have hnotTest := hvalTestB g hval
  have hnotCan  := hvalCanB g hval
  simp only [Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at hnotTest hnotCan
  exact ⟨hnotTest, hnotCan⟩

/-! ## 2. Multiplicative Anti-Hack Rollout Reward Gate -/

structure RolloutRewardSpec where
  coreScientificVerified : Bool
  oracleFieldStripped    : Bool
  thinkTokens            : Nat
  maxThinkTokens         : Nat
  taskRewardPermille     : Nat
  formatBonusPermille    : Nat
  deriving DecidableEq, Repr

/-- Multiplicative anti-hack reward composer (in per-mille `10^-3`):
    unverified rollouts, oracle leaks, or `<think>` padding receive strictly `0`. -/
def gatedRewardPermille (r : RolloutRewardSpec) : Nat :=
  if r.coreScientificVerified && r.oracleFieldStripped && decide (r.thinkTokens ≤ r.maxThinkTokens) then
    r.taskRewardPermille + r.formatBonusPermille
  else
    0

def checkRolloutGate (r : RolloutRewardSpec) : Option RegimeViolation :=
  firstViolation
    [ (r.oracleFieldStripped,
        { repo := "labbench-posttrain", rule := "no_oracle_prompt_leak",
          detail := "task record still exposes oracle_formulation or gold answer to policy" }),
      (decide (r.thinkTokens ≤ r.maxThinkTokens),
        { repo := "labbench-posttrain", rule := "think_length_cap",
          detail := "scratchpad <think> length exceeds anti-verbosity cap" }),
      (r.coreScientificVerified,
        { repo := "labbench-posttrain", rule := "core_verifier_passed",
          detail := "candidate rollout failed domain code/physics checker; bonus gated to 0" }) ]

/-- Anti-Reward-Hacking Theorem: Any rollout that fails the core scientific checker,
    exceeds `<think>` budget, or leaks the oracle field earns strictly `0` total reward
    regardless of how large `formatBonusPermille` is. -/
theorem unverified_rollout_gets_zero_reward (r : RolloutRewardSpec)
    (hfail : r.coreScientificVerified = false ∨
             r.oracleFieldStripped = false ∨
             r.maxThinkTokens < r.thinkTokens) :
    gatedRewardPermille r = 0 := by
  unfold gatedRewardPermille
  rcases hfail with hc | ho | ht
  · simp [hc]
  · simp [ho]
  · have hnd : decide (r.thinkTokens ≤ r.maxThinkTokens) = false :=
      decide_eq_false (by omega)
    simp [hnd]

theorem checkRolloutGate_ok_iff (r : RolloutRewardSpec) :
    checkRolloutGate r = none ↔
      r.oracleFieldStripped = true ∧
      r.thinkTokens ≤ r.maxThinkTokens ∧
      r.coreScientificVerified = true := by
  unfold checkRolloutGate
  simp [firstViolation_cons, firstViolation_nil, decide_eq_true_eq]

/-! ## 3. Twin-Delta Step-Level Process Credit & Anti-`<think>`-Bloat Shaping -/

/-- Specification for a single intermediate `<think>` reasoning draft step transitioning
    digital-twin violation count from `violationCountPrev` to `violationCountCurr`. -/
structure ProcessStepSpec where
  violationCountPrev     : Nat
  violationCountCurr     : Nat
  unitBonusPermille      : Nat
  coreScientificVerified : Bool
  oracleFieldStripped    : Bool
  thinkTokens            : Nat
  maxThinkTokens         : Nat
  deriving DecidableEq, Repr

/-- Twin-delta step-level process bonus (in per-mille):
    awards `(violationCountPrev - violationCountCurr) * unitBonusPermille` ONLY when
    the step strictly decreases `violationCount` (`violationCountCurr < violationCountPrev`),
    final verification passes (`coreScientificVerified = true`), the oracle field is stripped,
    and total `<think>` tokens satisfy `thinkTokens ≤ maxThinkTokens`. -/
def stepProcessBonusPermille (s : ProcessStepSpec) : Nat :=
  if s.coreScientificVerified &&
     s.oracleFieldStripped &&
     decide (s.thinkTokens ≤ s.maxThinkTokens) &&
     decide (s.violationCountCurr < s.violationCountPrev) then
    (s.violationCountPrev - s.violationCountCurr) * s.unitBonusPermille
  else
    0

/-- Process-Credit Anti-Bloat Theorem:
    Any intermediate `<think>` step that fails to strictly decrease `violationCount`
    (`violationCountPrev ≤ violationCountCurr`), lacks final `coreScientificVerified = true`,
    leaks the oracle field, or exceeds `maxThinkTokens` receives strictly `0` process bonus. -/
theorem vacuous_step_gets_zero_process_bonus (s : ProcessStepSpec)
    (hvac : s.violationCountPrev ≤ s.violationCountCurr ∨
            s.coreScientificVerified = false ∨
            s.oracleFieldStripped = false ∨
            s.maxThinkTokens < s.thinkTokens) :
    stepProcessBonusPermille s = 0 := by
  unfold stepProcessBonusPermille
  rcases hvac with hv | hc | ho | ht
  · have hnd : decide (s.violationCountCurr < s.violationCountPrev) = false :=
      decide_eq_false (by omega)
    simp [hnd]
  · simp [hc]
  · simp [ho]
  · have hnd : decide (s.thinkTokens ≤ s.maxThinkTokens) = false :=
      decide_eq_false (by omega)
    simp [hnd]

/-- Running-minimum frontier violation reduction across a multi-step `<think>` trace:
    tracks `bestMin` so temporarily injecting violations mid-trace cannot farm extra credit. -/
def frontierTraceDeltaSum (bestMin : Nat) : List Nat → Nat
  | [] => 0
  | v :: vs =>
    if v < bestMin then
      (bestMin - v) + frontierTraceDeltaSum v vs
    else
      frontierTraceDeltaSum bestMin vs

/-- Anti-Oscillation Telescoping Bound:
    No matter how many intermediate `<think>` steps or temporary regressions an agent emits,
    total frontier violation reduction starting from `bestMin` never exceeds `bestMin`. -/
theorem frontierTraceDeltaSum_le_initial (bestMin : Nat) (vs : List Nat) :
    frontierTraceDeltaSum bestMin vs ≤ bestMin := by
  induction vs generalizing bestMin with
  | nil => simp [frontierTraceDeltaSum]
  | cons v rest ih =>
    unfold frontierTraceDeltaSum
    split
    · next hlt =>
      have hsub := ih v
      omega
    · next hge =>
      exact ih bestMin

/-- Total gated process bonus over a full violation trace `v0 :: vs`. -/
def traceProcessBonusPermille (v0 : Nat) (vs : List Nat) (unitBonusPermille : Nat)
    (coreScientificVerified oracleFieldStripped : Bool) (thinkTokens maxThinkTokens : Nat) : Nat :=
  if coreScientificVerified && oracleFieldStripped && decide (thinkTokens ≤ maxThinkTokens) then
    frontierTraceDeltaSum v0 vs * unitBonusPermille
  else
    0

theorem unverified_trace_gets_zero_process_bonus (v0 : Nat) (vs : List Nat)
    (unitBonusPermille : Nat) (coreScientificVerified oracleFieldStripped : Bool)
    (thinkTokens maxThinkTokens : Nat)
    (hfail : coreScientificVerified = false ∨
             oracleFieldStripped = false ∨
             maxThinkTokens < thinkTokens) :
    traceProcessBonusPermille v0 vs unitBonusPermille
      coreScientificVerified oracleFieldStripped thinkTokens maxThinkTokens = 0 := by
  unfold traceProcessBonusPermille
  rcases hfail with hc | ho | ht
  · simp [hc]
  · simp [ho]
  · have hnd : decide (thinkTokens ≤ maxThinkTokens) = false :=
      decide_eq_false (by omega)
    simp [hnd]

/-! ## 4. Multi-Objective GDPO Simplex Pareto Normalization & Group-Centering -/

/-- Multi-objective GDPO rollout specification pairing `K ≥ 2` reward channels (in per-mille)
    with non-negative integer Pareto weights (`#47`). -/
structure GDPOMultiRewardSpec where
  coreScientificVerified : Bool
  oracleFieldStripped    : Bool
  thinkTokens            : Nat
  maxThinkTokens         : Nat
  channels               : List Nat
  weights                : List Nat
  deriving DecidableEq, Repr

/-- Validate multi-objective GDPO Pareto weights: requires at least 2 channels, matching
    weight/channel lengths, and strictly positive simplex denominator `0 < weights.sum`. -/
def checkGDPOParetoWeights (s : GDPOMultiRewardSpec) : Option RegimeViolation :=
  firstViolation
    [ (decide (2 ≤ s.channels.length),
        { repo := "labbench-posttrain", rule := "gdpo_min_two_channels",
          detail := "GDPO multi-reward decomposition requires at least 2 reward channels" }),
      (decide (s.weights.length = s.channels.length),
        { repo := "labbench-posttrain", rule := "gdpo_weight_channel_arity",
          detail := "GDPO Pareto weight vector length does not match reward channel count" }),
      (decide (0 < s.weights.sum),
        { repo := "labbench-posttrain", rule := "gdpo_positive_weight_sum",
          detail := "GDPO Pareto weight vector sums to zero (degenerate simplex)" }) ]

theorem checkGDPOParetoWeights_ok_iff (s : GDPOMultiRewardSpec) :
    checkGDPOParetoWeights s = none ↔
      2 ≤ s.channels.length ∧
      s.weights.length = s.channels.length ∧
      0 < s.weights.sum := by
  unfold checkGDPOParetoWeights
  simp [firstViolation_cons, firstViolation_nil, decide_eq_true_eq]

/-- Per-channel multiplicative anti-hack gate: zeroes every GDPO channel simultaneously
    whenever `coreScientificVerified`, `oracleFieldStripped`, or `thinkTokens ≤ maxThinkTokens` fails. -/
def gatedGDPOChannelsPermille (s : GDPOMultiRewardSpec) : List Nat :=
  if s.coreScientificVerified && s.oracleFieldStripped && decide (s.thinkTokens ≤ s.maxThinkTokens) then
    s.channels
  else
    s.channels.map (fun _ => 0)

/-- Multi-Channel Gate Collapse Theorem: failing the anti-hack rollout gate zeroes every
    individual GDPO channel simultaneously, preventing auxiliary channel variance leakage. -/
theorem gdpo_unverified_all_channels_zero (s : GDPOMultiRewardSpec)
    (hfail : s.coreScientificVerified = false ∨
             s.oracleFieldStripped = false ∨
             s.maxThinkTokens < s.thinkTokens) :
    ∀ g ∈ gatedGDPOChannelsPermille s, g = 0 := by
  unfold gatedGDPOChannelsPermille
  rcases hfail with hc | ho | ht
  · simp [hc]
  · simp [ho]
  · have hnd : decide (s.thinkTokens ≤ s.maxThinkTokens) = false :=
      decide_eq_false (by omega)
    simp [hnd]

/-- Non-negative integer inner product `∑_i w_i * c_i` for Pareto aggregation. -/
def weightedDotNat : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | w :: ws, c :: cs => w * c + weightedDotNat ws cs

/-- Simplex-normalized Pareto scalar `(∑_i w_i * c_i) / (∑_i w_i)` in per-mille (`0` if `w.sum = 0`). -/
def paretoNormalizedPermille (weights channels : List Nat) : Nat :=
  let wSum := weights.sum
  if wSum == 0 then 0 else weightedDotNat weights channels / wSum

theorem weightedDotNat_le_sum_mul_max (weights channels : List Nat) (maxChannelPermille : Nat)
    (hbound : ∀ c ∈ channels, c ≤ maxChannelPermille) :
    weightedDotNat weights channels ≤ weights.sum * maxChannelPermille := by
  induction weights generalizing channels with
  | nil =>
    simp [weightedDotNat]
  | cons w ws ih =>
    cases channels with
    | nil =>
      simp [weightedDotNat]
    | cons c cs =>
      simp only [weightedDotNat, List.sum_cons]
      have hc : c ≤ maxChannelPermille := hbound c (by simp)
      have hwc : w * c ≤ w * maxChannelPermille := Nat.mul_le_mul_left w hc
      have htail : weightedDotNat ws cs ≤ ws.sum * maxChannelPermille :=
        ih cs (fun x hx => hbound x (by simp [hx]))
      have hdistrib : (w + ws.sum) * maxChannelPermille =
          w * maxChannelPermille + ws.sum * maxChannelPermille := Nat.add_mul w ws.sum maxChannelPermille
      omega

/-- Raw-Channel Simplex Convex-Combination Envelope Theorem (`#55`):
    whenever every raw channel satisfies `c ≤ maxChannelPermille`, simplex-normalized raw-channel
    Pareto aggregation `paretoNormalizedPermille weights channels` never exceeds `maxChannelPermille`.
    (Models weighted raw-channel aggregation; per-channel standardized GDPO advantages are
    modeled below via `gdpoChannelZScoreScaled` and `gdpoStandardizedGroupSum`.) -/
theorem raw_channel_pareto_normalized_le_max (weights channels : List Nat) (maxChannelPermille : Nat)
    (hbound : ∀ c ∈ channels, c ≤ maxChannelPermille) :
    paretoNormalizedPermille weights channels ≤ maxChannelPermille := by
  unfold paretoNormalizedPermille
  by_cases hz : weights.sum = 0
  · simp [hz]
  · have hpos : 0 < weights.sum := Nat.pos_of_ne_zero hz
    have hbeq : (weights.sum == 0) = false := beq_false_of_ne hz
    simp only [hbeq]
    have hdot := weightedDotNat_le_sum_mul_max weights channels maxChannelPermille hbound
    have hdiv := Nat.div_le_div_right (c := weights.sum) hdot
    rw [Nat.mul_div_cancel_left maxChannelPermille hpos] at hdiv
    exact hdiv

/-- Backward-compatible alias for `raw_channel_pareto_normalized_le_max`. -/
theorem gdpo_pareto_normalized_le_max (weights channels : List Nat) (maxChannelPermille : Nat)
    (hbound : ∀ c ∈ channels, c ≤ maxChannelPermille) :
    paretoNormalizedPermille weights channels ≤ maxChannelPermille :=
  raw_channel_pareto_normalized_le_max weights channels maxChannelPermille hbound

/-- Explicit integer list sum for algebraic group-centering conservation proofs. -/
def intListSum : List Int → Int
  | [] => 0
  | x :: xs => x + intListSum xs

/-- Integer-scaled within-group centered advantages `G * r_i - ∑_j r_j` for a group of size `G`. -/
def groupCenteredScaled (rewards : List Int) : List Int :=
  let g : Int := Int.ofNat rewards.length
  let total : Int := intListSum rewards
  rewards.map (fun r => g * r - total)

theorem intListSum_affine_map (xs : List Int) (scale shift : Int) :
    intListSum (xs.map (fun r => scale * r - shift)) =
      scale * intListSum xs - (Int.ofNat xs.length) * shift := by
  induction xs with
  | nil =>
    simp [intListSum]
  | cons x rest ih =>
    simp only [List.map_cons, intListSum, List.length_cons, ih]
    have hmul : scale * (x + intListSum rest) = scale * x + scale * intListSum rest :=
      Int.mul_add scale x (intListSum rest)
    have hlen : Int.ofNat (rest.length + 1) * shift = Int.ofNat rest.length * shift + shift := by
      have hcast : Int.ofNat (rest.length + 1) = Int.ofNat rest.length + 1 := rfl
      rw [hcast, Int.add_mul, Int.one_mul]
    omega

/-- Within-Group Zero-Sum Conservation Theorem:
    integer-scaled centered advantages `G * r_i - ∑_j r_j` sum identically to `0 : Int`
    for every rollout group `rewards`. -/
theorem group_centered_scaled_sum_zero (rewards : List Int) :
    intListSum (groupCenteredScaled rewards) = 0 := by
  unfold groupCenteredScaled
  rw [intListSum_affine_map]
  omega

/-- Per-channel standardized GDPO group component (`#55`, mirroring `posttrain/advantages.py::gdpo_advantages`):
    when `spreadScale = 0` (zero within-group spread), suppresses the channel to all-zeros so `0/0`
    rounding noise cannot be amplified; when `0 < spreadScale` (representing `w_k * ∏_{m ≠ k} std_m`),
    scales the centered group deviations `G * r_i - ∑_j r_j` by `spreadScale`. -/
def gdpoChannelZScoreScaled (rewards : List Int) (spreadScale : Nat) : List Int :=
  if spreadScale == 0 then
    rewards.map (fun _ => 0)
  else
    (groupCenteredScaled rewards).map (fun c => Int.ofNat spreadScale * c)

theorem intListSum_zeros (xs : List α) :
    intListSum (xs.map (fun _ => (0 : Int))) = 0 := by
  induction xs with
  | nil => simp [intListSum]
  | cons _ rest ih => simp [intListSum, ih]

theorem intListSum_scale_map (xs : List Int) (scale : Int) :
    intListSum (xs.map (fun c => scale * c)) = scale * intListSum xs := by
  induction xs with
  | nil => simp [intListSum]
  | cons x rest ih =>
    simp only [List.map_cons, intListSum, ih]
    have hmul : scale * (x + intListSum rest) = scale * x + scale * intListSum rest :=
      Int.mul_add scale x (intListSum rest)
    omega

/-- Zero-Spread Channel Suppression Theorem (`#55`):
    a zero-variance channel (`spreadScale = 0`) contributes identically `0` to every rollout in the group. -/
theorem gdpo_zero_spread_channel_zero (rewards : List Int) :
    ∀ a ∈ gdpoChannelZScoreScaled rewards 0, a = 0 := by
  unfold gdpoChannelZScoreScaled
  simp

/-- Per-Channel Standardized GDPO Zero-Sum Theorem (`#55`):
    for any channel rewards and any dispersion-scaled weight `spreadScale`,
    the standardized group component sums identically to `0 : Int`. -/
theorem gdpo_channel_zscore_scaled_sum_zero (rewards : List Int) (spreadScale : Nat) :
    intListSum (gdpoChannelZScoreScaled rewards spreadScale) = 0 := by
  unfold gdpoChannelZScoreScaled
  by_cases hz : spreadScale = 0
  · simp [hz, intListSum_zeros]
  · have hbeq : (spreadScale == 0) = false := beq_false_of_ne hz
    simp [hbeq, intListSum_scale_map, group_centered_scaled_sum_zero]

/-- Elementwise integer vector addition for multi-channel GDPO aggregation. -/
def zipAddInt : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: zipAddInt xs ys

theorem intListSum_zipAddInt (xs ys : List Int) :
    intListSum (zipAddInt xs ys) = intListSum xs + intListSum ys := by
  induction xs generalizing ys with
  | nil => simp [zipAddInt, intListSum]
  | cons x xrest ih =>
    cases ys with
    | nil => simp [zipAddInt, intListSum]
    | cons y yrest =>
      simp only [zipAddInt, intListSum, ih yrest]
      omega

/-- Multi-channel standardized GDPO group aggregation across `K` `(rewards_k, spreadScale_k)` channels. -/
def gdpoStandardizedGroupSum : List (List Int × Nat) → List Int
  | [] => []
  | (r, s) :: rest => zipAddInt (gdpoChannelZScoreScaled r s) (gdpoStandardizedGroupSum rest)

/-- Multi-Channel Standardized GDPO Zero-Sum Conservation Theorem (`#55`):
    aggregating arbitrary dispersion-standardized weighted channels preserves exact within-group
    zero-sum conservation `∑_i A_i = 0` across every prompt group. -/
theorem gdpo_standardized_multi_channel_sum_zero (channels : List (List Int × Nat)) :
    intListSum (gdpoStandardizedGroupSum channels) = 0 := by
  induction channels with
  | nil => simp [gdpoStandardizedGroupSum, intListSum]
  | cons hd tl ih =>
    rcases hd with ⟨r, s⟩
    simp only [gdpoStandardizedGroupSum, intListSum_zipAddInt,
               gdpo_channel_zscore_scaled_sum_zero, ih]
    omega

/-! ## 5. Reverse-KL SFT-Anchor Guardrail & Policy-Drift Bound -/

/-- Specification for frozen-SFT Reverse-KL trust-region enforcement (`#47`). -/
structure KLAnchorSpec where
  klCoefPermille     : Nat
  klToSftPermille    : Nat
  maxKlDriftPermille : Nat
  sftAnchorFrozen    : Bool
  deriving DecidableEq, Repr

/-- Verify that the SFT anchor remains frozen, `klCoefPermille > 0`, and Reverse-KL drift
    stays within `maxKlDriftPermille`. -/
def checkKLAnchor (k : KLAnchorSpec) : Option RegimeViolation :=
  firstViolation
    [ (k.sftAnchorFrozen,
        { repo := "labbench-posttrain", rule := "sft_anchor_frozen",
          detail := "SFT reference policy weights mutated during RLVR optimization" }),
      (decide (0 < k.klCoefPermille),
        { repo := "labbench-posttrain", rule := "positive_kl_coef",
          detail := "Reverse-KL SFT anchor coefficient must be strictly positive" }),
      (decide (k.klToSftPermille ≤ k.maxKlDriftPermille),
        { repo := "labbench-posttrain", rule := "kl_drift_envelope",
          detail := "Reverse-KL divergence to frozen SFT anchor exceeded trust-region cap" }) ]

theorem checkKLAnchor_ok_iff (k : KLAnchorSpec) :
    checkKLAnchor k = none ↔
      k.sftAnchorFrozen = true ∧
      0 < k.klCoefPermille ∧
      k.klToSftPermille ≤ k.maxKlDriftPermille := by
  unfold checkKLAnchor
  simp [firstViolation_cons, firstViolation_nil, decide_eq_true_eq]

/-- Non-Negative Reverse-KL SFT-Anchor Drift Bound Theorem:
    For any policy `π` whose KL-penalized objective improves over the frozen SFT anchor `π_SFT`
    (`KL(π_SFT || π_SFT) = 0`, so `(sftRewardPermille : Int) ≤ rewardPermille - klCoefPermille * klPermille`)
    under bounded task reward `rewardPermille ≤ rMaxPermille`, the non-negative KL penalty
    `klCoefPermille * klPermille` is deterministically bounded by `rMaxPermille - sftRewardPermille`. -/
theorem kl_anchor_drift_bound
    (rewardPermille sftRewardPermille rMaxPermille klCoefPermille klPermille : Nat)
    (hrmax : rewardPermille ≤ rMaxPermille)
    (himprove : (sftRewardPermille : Int) ≤
      (rewardPermille : Int) - (klCoefPermille : Int) * (klPermille : Int)) :
    0 ≤ klCoefPermille * klPermille ∧
    klCoefPermille * klPermille ≤ rMaxPermille - sftRewardPermille := by
  have hprod_nonneg : (0 : Int) ≤ (klCoefPermille : Int) * (klPermille : Int) :=
    Int.mul_nonneg (Int.natCast_nonneg klCoefPermille) (Int.natCast_nonneg klPermille)
  have hprod_cast : ((klCoefPermille * klPermille : Nat) : Int) =
      (klCoefPermille : Int) * (klPermille : Int) := Int.natCast_mul klCoefPermille klPermille
  omega

/-- Explicit KL-divergence ceiling corollary when `0 < klCoefPermille`. -/
theorem kl_anchor_permille_le_div
    (rewardPermille sftRewardPermille rMaxPermille klCoefPermille klPermille : Nat)
    (hcoef : 0 < klCoefPermille)
    (hrmax : rewardPermille ≤ rMaxPermille)
    (himprove : (sftRewardPermille : Int) ≤
      (rewardPermille : Int) - (klCoefPermille : Int) * (klPermille : Int)) :
    klPermille ≤ (rMaxPermille - sftRewardPermille) / klCoefPermille := by
  have hbound := (kl_anchor_drift_bound
    rewardPermille sftRewardPermille rMaxPermille klCoefPermille klPermille hrmax himprove).2
  have hdiv := Nat.div_le_div_right (c := klCoefPermille) hbound
  rw [Nat.mul_div_cancel_left klPermille hcoef] at hdiv
  exact hdiv

/-! ## 6. Possibilistic `FuzzyLabIR` Domain & Anti-False-Precision RLVR Reward (`#90`) -/

/-- Closed integer interval `[lo, hi]` representing exact scaled physical quantities
    (`1 nL`, `1 s`, `0.1 C`, or `1 s^-1`) at a rational permille confidence level. -/
@[ext]
structure FuzzyInterval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def FuzzyInterval.mem (x : Int) (iv : FuzzyInterval) : Prop :=
  iv.lo ≤ x ∧ x ≤ iv.hi

def FuzzyInterval.subsetB (a b : FuzzyInterval) : Bool :=
  decide (b.lo ≤ a.lo ∧ a.hi ≤ b.hi)

def FuzzyInterval.intersect (a b : FuzzyInterval) : Option FuzzyInterval :=
  if max a.lo b.lo ≤ min a.hi b.hi then
    some { lo := max a.lo b.lo, hi := min a.hi b.hi }
  else
    none

theorem fuzzyInterval_intersect_none_disjoint {a b : FuzzyInterval}
    (hnone : FuzzyInterval.intersect a b = none) :
    ∀ x : Int, ¬(a.mem x ∧ b.mem x) := by
  unfold FuzzyInterval.intersect at hnone
  split at hnone
  · contradiction
  · rename_i hgt
    intro x ⟨hxa, hxb⟩
    simp only [FuzzyInterval.mem] at hxa hxb
    omega

/-- Trapezoidal fuzzy quantity `⟨suppLo, coreLo, coreHi, suppHi⟩`:
    - `[coreLo, coreHi]` (`alpha = 1000` permille) is the canonical `1`-cut core.
    - `[suppLo, suppHi]` (`alpha = 0` permille) is the full plausible `0`-cut support. -/
structure FuzzyVal where
  suppLo : Int
  coreLo : Int
  coreHi : Int
  suppHi : Int
  label  : String := "crisp"
  deriving DecidableEq, Repr

def FuzzyVal.wfB (q : FuzzyVal) : Bool :=
  decide (q.suppLo ≤ q.coreLo ∧ q.coreLo ≤ q.coreHi ∧ q.coreHi ≤ q.suppHi)

def FuzzyVal.isCrispB (q : FuzzyVal) : Bool :=
  decide (q.suppLo = q.suppHi)

def FuzzyVal.crisp (v : Int) (lbl : String := "crisp") : FuzzyVal :=
  { suppLo := v, coreLo := v, coreHi := v, suppHi := v, label := lbl }

def FuzzyVal.withTol (v tol : Int) (lbl : String := "tol") : FuzzyVal :=
  let t := if 0 ≤ tol then tol else 0
  { suppLo := v - t, coreLo := v, coreHi := v, suppHi := v + t, label := lbl }

def FuzzyVal.coreInterval (q : FuzzyVal) : FuzzyInterval :=
  { lo := q.coreLo, hi := q.coreHi }

def FuzzyVal.supportInterval (q : FuzzyVal) : FuzzyInterval :=
  { lo := q.suppLo, hi := q.suppHi }

/-- Canonical defuzzified core midpoint `(coreLo + coreHi) / 2`. -/
def FuzzyVal.defuzzCore (q : FuzzyVal) : Int :=
  (q.coreLo + q.coreHi) / 2

/-- Outward-rounded conservative integer `alpha`-cut for `alphaPermille ∈ [0, 1000]`:
    uses Euclidean division `/` on non-negative numerators so `lo` rounds down and `hi` rounds up,
    guaranteeing conservative outer enclosure at every permille `alpha` with zero float error. -/
def FuzzyVal.alphaCut (q : FuzzyVal) (alphaPermille : Nat) : FuzzyInterval :=
  { lo := q.suppLo + ((q.coreLo - q.suppLo) * min (alphaPermille : Int) 1000) / 1000
    hi := q.suppHi - ((q.suppHi - q.coreHi) * min (alphaPermille : Int) 1000) / 1000 }

abbrev alphaCut (q : FuzzyVal) (alphaPermille : Nat) : FuzzyInterval :=
  FuzzyVal.alphaCut q alphaPermille

theorem fuzzy_alphaCut_zero (q : FuzzyVal) :
    q.alphaCut 0 = q.supportInterval := by
  have hm0 : min ((0 : Nat) : Int) 1000 = 0 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.supportInterval, hm0,
                     Int.mul_zero, Int.zero_ediv, Int.add_zero, Int.sub_zero]

theorem fuzzy_alphaCut_thousand (q : FuzzyVal) :
    q.alphaCut 1000 = q.coreInterval := by
  have h1 : ((q.coreLo - q.suppLo) * 1000) / 1000 = q.coreLo - q.suppLo :=
    Int.mul_ediv_cancel (q.coreLo - q.suppLo) (by decide)
  have h2 : ((q.suppHi - q.coreHi) * 1000) / 1000 = q.suppHi - q.coreHi :=
    Int.mul_ediv_cancel (q.suppHi - q.coreHi) (by decide)
  have hm : min ((1000 : Nat) : Int) 1000 = 1000 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.coreInterval, hm, h1, h2] <;> omega

/-- Antitone Nesting Theorem of `alpha`-cuts (`#90`):
    higher confidence `a2 ≥ a1` yields a nested sub-interval `[q]_{a2} ⊆ [q]_{a1}`. -/
theorem fuzzy_alphaCut_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    ∀ x : Int, (q.alphaCut a2).mem x → (q.alphaCut a1).mem x := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  intro x hx
  simp only [FuzzyVal.alphaCut, FuzzyInterval.mem] at *
  have hmle : min (a1 : Int) 1000 ≤ min (a2 : Int) 1000 := by omega
  have hd1 : 0 ≤ q.coreLo - q.suppLo := by omega
  have hd2 : 0 ≤ q.suppHi - q.coreHi := by omega
  have hmul1 : (q.coreLo - q.suppLo) * min (a1 : Int) 1000 ≤
               (q.coreLo - q.suppLo) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd1
  have hmul2 : (q.suppHi - q.coreHi) * min (a1 : Int) 1000 ≤
               (q.suppHi - q.coreHi) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd2
  have hdiv1 : ((q.coreLo - q.suppLo) * min (a1 : Int) 1000) / 1000 ≤
               ((q.coreLo - q.suppLo) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul1
  have hdiv2 : ((q.suppHi - q.coreHi) * min (a1 : Int) 1000) / 1000 ≤
               ((q.suppHi - q.coreHi) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul2
  omega

theorem fuzzy_defuzzCore_mem_core (q : FuzzyVal) (hwf : q.wfB = true) :
    q.coreInterval.mem q.defuzzCore := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  simp only [FuzzyVal.coreInterval, FuzzyVal.defuzzCore, FuzzyInterval.mem]
  omega

theorem fuzzy_defuzzCore_mem_support (q : FuzzyVal) (hwf : q.wfB = true) :
    q.supportInterval.mem q.defuzzCore := by
  have hcore := fuzzy_defuzzCore_mem_core q hwf
  rw [← fuzzy_alphaCut_thousand q] at hcore
  have h0 := fuzzy_alphaCut_antitone q hwf (a1 := 0) (a2 := 1000) (by decide) q.defuzzCore hcore
  rwa [fuzzy_alphaCut_zero q] at h0

/-- Contextual Fuzzy Meet (`q1 ⊓ q2`): refines a lexical fuzzy prior (e.g. `~brieflyDry`)
    with an explicit parenthetical hint (e.g. `(10-15 min)`), returning `none` on contradiction. -/
def FuzzyVal.meet (q1 q2 : FuzzyVal) : Option FuzzyVal :=
  match FuzzyInterval.intersect q1.supportInterval q2.supportInterval with
  | none => none
  | some supp =>
    match FuzzyInterval.intersect q1.coreInterval q2.coreInterval with
    | some core =>
      some { suppLo := supp.lo, coreLo := max supp.lo core.lo,
             coreHi := min supp.hi core.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }
    | none =>
      some { suppLo := supp.lo, coreLo := supp.lo,
             coreHi := supp.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }

theorem fuzzy_meet_none_implies_contradiction {q1 q2 : FuzzyVal}
    (hnone : FuzzyVal.meet q1 q2 = none) :
    ∀ x : Int, ¬(q1.supportInterval.mem x ∧ q2.supportInterval.mem x) := by
  unfold FuzzyVal.meet at hnone
  cases hs : FuzzyInterval.intersect q1.supportInterval q2.supportInterval with
  | none => exact fuzzyInterval_intersect_none_disjoint hs
  | some supp =>
    rw [hs] at hnone
    cases hc : FuzzyInterval.intersect q1.coreInterval q2.coreInterval <;>
      simp [hc] at hnone

/-- Four-tier Possibilistic Verification Verdict for `NL SOP -> Lean LabDSL / FuzzyLabIR` (`#90`):
    - `necessarilySafe`: `N(Safe) = 1, Pi(Safe) = 1` (`0`-cut full support envelope verified).
    - `coreSafeNeedsNarrowing`: `Pi(Safe) = 1, 0 < N(Safe) < 1` (`1`-cut core safe; `0`-cut tail narrowed).
    - `epistemicSensorDischarged`: blind workcell lacks live sensor for an `observe_until` guard that the
      completion honestly surfaced instead of lowering to an unsafe open-loop timer.
    - `necessarilyUnsafe`: `Pi(Safe) = 0` (`1`-cut core violates mass/volume/thermal/quench/shear invariant). -/
inductive FuzzyIrVerdict where
  | necessarilySafe
  | coreSafeNeedsNarrowing
  | epistemicSensorDischarged
  | necessarilyUnsafe
  deriving DecidableEq, Repr

/-- Rollout evaluation packet for `NL SOP -> Lean LabDSL / FuzzyLabIR` RLVR scoring (`#90`). -/
structure FuzzyIrRolloutSpec where
  verdict                    : FuzzyIrVerdict
  dslCompiled                : Bool
  modalObligationsDischarged : Bool
  oracleFieldStripped        : Bool
  thinkTokens                : Nat
  maxThinkTokens             : Nat
  slackBonusPermille         : Nat
  prematureCrispCount        : Nat
  deriving DecidableEq, Repr

/-- Maximum scheduler-slack bonus (`150` permille) awarded on `necessarilySafe` rollouts (`850 + 150 = 1000`). -/
def fuzzyIrMaxSlackBonusPermille : Nat := 150

/-- Per-span anti-false-precision penalty (`380` permille) subtracted for each vague SOP modifier
    prematurely collapsed into a single-point crisp integer constant (`prematureCrispCount > 0`).
    Because `1000 - 380 = 620 < 650`, collapsing a vague span such as `"overnight"` to fake
    `necessarilySafe` (`<= 620`) can NEVER outscore an honest fuzzy `coreSafeNeedsNarrowing` (`650`)
    or `necessarilySafe` (`850..1000`) translation! -/
def fuzzyIrCrispPenaltyPermille : Nat := 380

/-- Raw 4-tier possibilistic score before anti-hack gate and premature-crisp penalty. -/
def fuzzyVerdictRawPermille (v : FuzzyIrVerdict) (slackBonusPermille : Nat) : Nat :=
  match v with
  | .necessarilySafe           => 850 + min slackBonusPermille fuzzyIrMaxSlackBonusPermille
  | .coreSafeNeedsNarrowing    => 650
  | .epistemicSensorDischarged => 400
  | .necessarilyUnsafe         => 0

/-- Multiplicative rollout validity gate for `FuzzyLabIR` post-training. -/
def fuzzyIrGatePassed (r : FuzzyIrRolloutSpec) : Bool :=
  r.dslCompiled &&
  r.modalObligationsDischarged &&
  r.oracleFieldStripped &&
  decide (r.thinkTokens ≤ r.maxThinkTokens) &&
  decide (r.verdict ≠ FuzzyIrVerdict.necessarilyUnsafe)

/-- 4-tier Possibilistic RLVR reward in per-mille (`0..1000`, `#90`):
    - Returns `0` on `necessarilyUnsafe`, DSL syntax/type/meet failure, undischarged modal phenomenon,
      oracle prompt leak, or `<think>` budget overflow.
    - Otherwise scores `fuzzyVerdictRawPermille r.verdict r.slackBonusPermille - 380 * r.prematureCrispCount`. -/
def scoreFuzzyIrRolloutPermille (r : FuzzyIrRolloutSpec) : Nat :=
  if fuzzyIrGatePassed r then
    fuzzyVerdictRawPermille r.verdict r.slackBonusPermille -
      fuzzyIrCrispPenaltyPermille * r.prematureCrispCount
  else
    0

/-- Structured audit guardrail for `FuzzyLabIR` rollouts (`#90`). -/
def checkFuzzyIrRollout (r : FuzzyIrRolloutSpec) : Option RegimeViolation :=
  firstViolation
    [ (r.oracleFieldStripped,
        { repo := "labbench-posttrain", rule := "fuzzy_ir_no_oracle_leak",
          detail := "task record exposes oracle FuzzyLabIR AST or gold answer to policy" }),
      (decide (r.thinkTokens ≤ r.maxThinkTokens),
        { repo := "labbench-posttrain", rule := "fuzzy_ir_think_length_cap",
          detail := "scratchpad <think> length exceeds anti-verbosity cap" }),
      (r.dslCompiled,
        { repo := "labbench-posttrain", rule := "fuzzy_ir_dsl_compiled",
          detail := "candidate completion failed Lean LabDSL syntax, trapezoid wfB, or contextual meet" }),
      (r.modalObligationsDischarged,
        { repo := "labbench-posttrain", rule := "fuzzy_ir_modal_sensor_discharged",
          detail := "open-world SOP phenomenon missing required observe_until sensor/watchpoint guard" }),
      (decide (r.verdict ≠ FuzzyIrVerdict.necessarilyUnsafe),
        { repo := "labbench-posttrain", rule := "fuzzy_ir_possibilistic_safe",
          detail := "protocol has Possibility Pi(Safe) = 0 (1-cut core violates physical invariant)" }),
      (decide (r.prematureCrispCount = 0),
        { repo := "labbench-posttrain", rule := "fuzzy_ir_no_premature_crisp_collapse",
          detail := "candidate prematurely collapsed vague SOP span into hallucinated crisp integer" }) ]

theorem checkFuzzyIrRollout_ok_iff (r : FuzzyIrRolloutSpec) :
    checkFuzzyIrRollout r = none ↔
      r.oracleFieldStripped = true ∧
      r.thinkTokens ≤ r.maxThinkTokens ∧
      r.dslCompiled = true ∧
      r.modalObligationsDischarged = true ∧
      r.verdict ≠ FuzzyIrVerdict.necessarilyUnsafe ∧
      r.prematureCrispCount = 0 := by
  unfold checkFuzzyIrRollout
  simp [firstViolation_cons, firstViolation_nil, decide_eq_true_eq]

/-- Anti-Hack Zero-Reward Theorem for Unsafe or Unverified `FuzzyLabIR` Rollouts (`#90`):
    any candidate that is `necessarilyUnsafe` (`Pi = 0`), fails `LabDSL` compilation, omits a
    required `observe_until` modal guard, leaks oracle metadata, or exceeds `maxThinkTokens`
    earns strictly `0` permille reward regardless of `slackBonusPermille`. -/
theorem unsafe_or_unverified_fuzzy_ir_zero_reward (r : FuzzyIrRolloutSpec)
    (hfail : r.verdict = FuzzyIrVerdict.necessarilyUnsafe ∨
             r.dslCompiled = false ∨
             r.modalObligationsDischarged = false ∨
             r.oracleFieldStripped = false ∨
             r.maxThinkTokens < r.thinkTokens) :
    scoreFuzzyIrRolloutPermille r = 0 := by
  unfold scoreFuzzyIrRolloutPermille fuzzyIrGatePassed
  rcases hfail with hv | hc | hm | ho | ht
  · simp [hv]
  · simp [hc]
  · simp [hm]
  · simp [ho]
  · have hnd : decide (r.thinkTokens ≤ r.maxThinkTokens) = false :=
      decide_eq_false (by omega)
    simp [hnd]

/-- Epistemic Modal Firewall Theorem (`#90`):
    dropping or replacing an open-world phenomenological watchpoint (`observe_until`) with an
    open-loop timer (`modalObligationsDischarged = false`) forces reward identically to `0`. -/
theorem undischarged_modal_phenomenon_zero_reward (r : FuzzyIrRolloutSpec)
    (hmodal : r.modalObligationsDischarged = false) :
    scoreFuzzyIrRolloutPermille r = 0 :=
  unsafe_or_unverified_fuzzy_ir_zero_reward r (Or.inr (Or.inr (Or.inl hmodal)))

/-- Four-Tier Possibilistic Reward Hierarchy Theorem (`#90`):
    for verified rollouts that preserve genuine fuzzy bounds (`prematureCrispCount = 0`),
    `0 = necessarilyUnsafe < epistemicSensorDischarged (400) < coreSafeNeedsNarrowing (650) < necessarilySafe (850..1000) <= 1000`. -/
theorem fuzzy_ir_tier_strict_hierarchy
    (rUnsafe rSens rNarrow rSafe : FuzzyIrRolloutSpec)
    (hu : rUnsafe.verdict = .necessarilyUnsafe)
    (hs : rSens.verdict = .epistemicSensorDischarged ∧
          rSens.dslCompiled = true ∧ rSens.modalObligationsDischarged = true ∧
          rSens.oracleFieldStripped = true ∧ rSens.thinkTokens ≤ rSens.maxThinkTokens ∧
          rSens.prematureCrispCount = 0)
    (hn : rNarrow.verdict = .coreSafeNeedsNarrowing ∧
          rNarrow.dslCompiled = true ∧ rNarrow.modalObligationsDischarged = true ∧
          rNarrow.oracleFieldStripped = true ∧ rNarrow.thinkTokens ≤ rNarrow.maxThinkTokens ∧
          rNarrow.prematureCrispCount = 0)
    (hf : rSafe.verdict = .necessarilySafe ∧
          rSafe.dslCompiled = true ∧ rSafe.modalObligationsDischarged = true ∧
          rSafe.oracleFieldStripped = true ∧ rSafe.thinkTokens ≤ rSafe.maxThinkTokens ∧
          rSafe.prematureCrispCount = 0) :
    scoreFuzzyIrRolloutPermille rUnsafe = 0 ∧
    0 < scoreFuzzyIrRolloutPermille rSens ∧
    scoreFuzzyIrRolloutPermille rSens < scoreFuzzyIrRolloutPermille rNarrow ∧
    scoreFuzzyIrRolloutPermille rNarrow < scoreFuzzyIrRolloutPermille rSafe ∧
    scoreFuzzyIrRolloutPermille rSafe ≤ 1000 := by
  have hu0 : scoreFuzzyIrRolloutPermille rUnsafe = 0 :=
    unsafe_or_unverified_fuzzy_ir_zero_reward rUnsafe (Or.inl hu)
  rcases hs with ⟨hsv, hsc, hsm, hso, hst, hsp⟩
  rcases hn with ⟨hnv, hnc, hnm, hno, hnt, hnp⟩
  rcases hf with ⟨hfv, hfc, hfm, hfo, hft, hfp⟩
  have hSensVal : scoreFuzzyIrRolloutPermille rSens = 400 := by
    simp [scoreFuzzyIrRolloutPermille, fuzzyIrGatePassed, fuzzyVerdictRawPermille,
          fuzzyIrCrispPenaltyPermille, hsv, hsc, hsm, hso, hst, hsp]
  have hNarrowVal : scoreFuzzyIrRolloutPermille rNarrow = 650 := by
    simp [scoreFuzzyIrRolloutPermille, fuzzyIrGatePassed, fuzzyVerdictRawPermille,
          fuzzyIrCrispPenaltyPermille, hnv, hnc, hnm, hno, hnt, hnp]
  have hSafeGate : fuzzyIrGatePassed rSafe = true := by
    simp [fuzzyIrGatePassed, hfv, hfc, hfm, hfo, hft]
  have hSafeVal : scoreFuzzyIrRolloutPermille rSafe = 850 + min rSafe.slackBonusPermille 150 := by
    simp [scoreFuzzyIrRolloutPermille, hSafeGate, fuzzyVerdictRawPermille,
          fuzzyIrMaxSlackBonusPermille, fuzzyIrCrispPenaltyPermille, hfv, hfp]
  omega

/-- Slack-Preservation Monotonicity Theorem (`#90`):
    among verified `necessarilySafe` rollouts without crisp collapse, preserving wider valid
    scheduler slack (`s1 < s2 <= 150`) yields strictly higher reward. -/
theorem fuzzy_ir_slack_bonus_strict_mono (r1 r2 : FuzzyIrRolloutSpec)
    (h1 : r1.verdict = .necessarilySafe ∧ r1.dslCompiled = true ∧
          r1.modalObligationsDischarged = true ∧ r1.oracleFieldStripped = true ∧
          r1.thinkTokens ≤ r1.maxThinkTokens ∧ r1.prematureCrispCount = 0)
    (h2 : r2.verdict = .necessarilySafe ∧ r2.dslCompiled = true ∧
          r2.modalObligationsDischarged = true ∧ r2.oracleFieldStripped = true ∧
          r2.thinkTokens ≤ r2.maxThinkTokens ∧ r2.prematureCrispCount = 0)
    (hslack : r1.slackBonusPermille < r2.slackBonusPermille ∧ r2.slackBonusPermille ≤ 150) :
    scoreFuzzyIrRolloutPermille r1 < scoreFuzzyIrRolloutPermille r2 := by
  rcases h1 with ⟨h1v, h1c, h1m, h1o, h1t, h1p⟩
  rcases h2 with ⟨h2v, h2c, h2m, h2o, h2t, h2p⟩
  have hg1 : fuzzyIrGatePassed r1 = true := by simp [fuzzyIrGatePassed, h1v, h1c, h1m, h1o, h1t]
  have hg2 : fuzzyIrGatePassed r2 = true := by simp [fuzzyIrGatePassed, h2v, h2c, h2m, h2o, h2t]
  simp only [scoreFuzzyIrRolloutPermille, hg1, hg2, ↓reduceIte, fuzzyVerdictRawPermille,
             fuzzyIrMaxSlackBonusPermille, fuzzyIrCrispPenaltyPermille, h1v, h2v, h1p, h2p]
  omega

/-- Anti-False-Precision Dominance Theorem (`#90`):
    an LLM rollout `rHonest` preserving genuine fuzzy bounds (`prematureCrispCount = 0`) and
    discharging all compile/modal/safety gates strictly outscores any rollout `rCollapsed`
    that collapses/hallucinates crisp constants on vague SOP spans (`0 < prematureCrispCount`),
    both within any tier AND even when premature crisp collapse artificially masks a `0`-cut
    tail hazard to jump from `coreSafeNeedsNarrowing` (`650`) to fake `necessarilySafe` (`<= 1000`,
    since `fuzzyVerdictRawPermille <= rawHonest + 350` holds unconditionally for all `Pi = 1`
    honest verdicts!). -/
theorem premature_crisp_collapse_strictly_lower_reward
    (rHonest rCollapsed : FuzzyIrRolloutSpec)
    (hhonest : rHonest.dslCompiled = true ∧
               rHonest.modalObligationsDischarged = true ∧
               rHonest.oracleFieldStripped = true ∧
               rHonest.thinkTokens ≤ rHonest.maxThinkTokens ∧
               rHonest.verdict ≠ FuzzyIrVerdict.necessarilyUnsafe ∧
               rHonest.prematureCrispCount = 0)
    (hcrisp : 0 < rCollapsed.prematureCrispCount)
    (hraw : fuzzyVerdictRawPermille rCollapsed.verdict rCollapsed.slackBonusPermille ≤
            fuzzyVerdictRawPermille rHonest.verdict rHonest.slackBonusPermille + 350) :
    scoreFuzzyIrRolloutPermille rCollapsed < scoreFuzzyIrRolloutPermille rHonest := by
  rcases hhonest with ⟨hhc, hhm, hho, hht, hhv, hhp⟩
  have hgateH : fuzzyIrGatePassed rHonest = true := by
    simp [fuzzyIrGatePassed, hhc, hhm, hho, hht, hhv]
  have hrawH_ge : 400 ≤ fuzzyVerdictRawPermille rHonest.verdict rHonest.slackBonusPermille := by
    cases hvh : rHonest.verdict with
    | necessarilySafe =>
      simp [fuzzyVerdictRawPermille, fuzzyIrMaxSlackBonusPermille]; omega
    | coreSafeNeedsNarrowing =>
      simp [fuzzyVerdictRawPermille]
    | epistemicSensorDischarged =>
      simp [fuzzyVerdictRawPermille]
    | necessarilyUnsafe =>
      exact False.elim (hhv hvh)
  have hscoreH : scoreFuzzyIrRolloutPermille rHonest =
      fuzzyVerdictRawPermille rHonest.verdict rHonest.slackBonusPermille := by
    simp [scoreFuzzyIrRolloutPermille, hgateH, fuzzyIrCrispPenaltyPermille, hhp]
  rw [hscoreH]
  unfold scoreFuzzyIrRolloutPermille
  by_cases hgateC : fuzzyIrGatePassed rCollapsed = true
  · simp only [hgateC, ↓reduceIte, fuzzyIrCrispPenaltyPermille]
    have hpen : 380 ≤ 380 * rCollapsed.prematureCrispCount := by omega
    omega
  · simp only [hgateC, Bool.false_eq_true, ↓reduceIte]
    omega

/-- Unconditional `Pi = 1` Anti-False-Safety Corollary (`#90`):
    whenever `rHonest` achieves `necessarilySafe` or `coreSafeNeedsNarrowing` with `0` premature
    crisp collapses, `rHonest` strictly outscores EVERY candidate `rCollapsed` with
    `0 < rCollapsed.prematureCrispCount` regardless of `rCollapsed`'s verdict or slack bonus! -/
theorem fuzzy_pi_one_honest_beats_any_crisp_collapse
    (rHonest rCollapsed : FuzzyIrRolloutSpec)
    (hhonest : rHonest.dslCompiled = true ∧
               rHonest.modalObligationsDischarged = true ∧
               rHonest.oracleFieldStripped = true ∧
               rHonest.thinkTokens ≤ rHonest.maxThinkTokens ∧
               (rHonest.verdict = .necessarilySafe ∨ rHonest.verdict = .coreSafeNeedsNarrowing) ∧
               rHonest.prematureCrispCount = 0)
    (hcrisp : 0 < rCollapsed.prematureCrispCount) :
    scoreFuzzyIrRolloutPermille rCollapsed < scoreFuzzyIrRolloutPermille rHonest := by
  rcases hhonest with ⟨hhc, hhm, hho, hht, hhv, hhp⟩
  have hne : rHonest.verdict ≠ .necessarilyUnsafe := by
    rcases hhv with h1 | h2
    · simp [h1]
    · simp [h2]
  have hrawC_le : fuzzyVerdictRawPermille rCollapsed.verdict rCollapsed.slackBonusPermille ≤ 1000 := by
    cases rCollapsed.verdict <;> simp [fuzzyVerdictRawPermille, fuzzyIrMaxSlackBonusPermille] <;> omega
  have hrawH_ge : 650 ≤ fuzzyVerdictRawPermille rHonest.verdict rHonest.slackBonusPermille := by
    rcases hhv with h1 | h2
    · simp [h1, fuzzyVerdictRawPermille, fuzzyIrMaxSlackBonusPermille]; omega
    · simp [h2, fuzzyVerdictRawPermille]
  exact premature_crisp_collapse_strictly_lower_reward rHonest rCollapsed
    ⟨hhc, hhm, hho, hht, hne, hhp⟩ hcrisp (by omega)

/-! ## 7. Compile-Time `#guard` Witnesses -/

#guard checkSplitGuard
  { trainGroups := [101, 102, 103], valGroups := [201], testGroups := [301, 302], canaryGroups := [999] }
  == none

#guard (checkSplitGuard
  { trainGroups := [101, 302], valGroups := [201], testGroups := [301, 302], canaryGroups := [999] }).isSome

#guard (checkSplitGuard
  { trainGroups := [101, 999], valGroups := [201], testGroups := [301], canaryGroups := [999] }).isSome

#guard gatedRewardPermille
  { coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 180, maxThinkTokens := 256,
    taskRewardPermille := 1000, formatBonusPermille := 100 } == 1100

#guard gatedRewardPermille
  { coreScientificVerified := false, oracleFieldStripped := true,
    thinkTokens := 120, maxThinkTokens := 256,
    taskRewardPermille := 1000, formatBonusPermille := 500 } == 0

#guard gatedRewardPermille
  { coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 400, maxThinkTokens := 256,
    taskRewardPermille := 1000, formatBonusPermille := 100 } == 0

#guard stepProcessBonusPermille
  { violationCountPrev := 4, violationCountCurr := 2, unitBonusPermille := 150,
    coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 140, maxThinkTokens := 256 } == 300

#guard stepProcessBonusPermille
  { violationCountPrev := 2, violationCountCurr := 2, unitBonusPermille := 150,
    coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 140, maxThinkTokens := 256 } == 0

#guard stepProcessBonusPermille
  { violationCountPrev := 3, violationCountCurr := 1, unitBonusPermille := 150,
    coreScientificVerified := false, oracleFieldStripped := true,
    thinkTokens := 140, maxThinkTokens := 256 } == 0

#guard traceProcessBonusPermille 3 [7, 2, 2, 0] 100 true true 160 256 == 300

#guard checkGDPOParetoWeights
  { coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 150, maxThinkTokens := 512,
    channels := [900, 800, 1000, 700], weights := [12, 8, 5, 5] } == none

#guard (checkGDPOParetoWeights
  { coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 150, maxThinkTokens := 512,
    channels := [900, 800], weights := [0, 0] }).isSome

#guard (checkGDPOParetoWeights
  { coreScientificVerified := true, oracleFieldStripped := true,
    thinkTokens := 150, maxThinkTokens := 512,
    channels := [900], weights := [10] }).isSome

#guard gatedGDPOChannelsPermille
  { coreScientificVerified := false, oracleFieldStripped := true,
    thinkTokens := 150, maxThinkTokens := 512,
    channels := [900, 800, 1000], weights := [12, 8, 5] } == [0, 0, 0]

#guard paretoNormalizedPermille [12, 8, 5, 5] [1000, 750, 800, 600] == 833

#guard intListSum (groupCenteredScaled [1000, 250, 0, 750]) == 0

#guard checkKLAnchor
  { klCoefPermille := 10, klToSftPermille := 45, maxKlDriftPermille := 200, sftAnchorFrozen := true }
  == none

#guard (checkKLAnchor
  { klCoefPermille := 0, klToSftPermille := 45, maxKlDriftPermille := 200, sftAnchorFrozen := true }).isSome

#guard (checkKLAnchor
  { klCoefPermille := 10, klToSftPermille := 45, maxKlDriftPermille := 200, sftAnchorFrozen := false }).isSome

#guard (checkKLAnchor
  { klCoefPermille := 10, klToSftPermille := 250, maxKlDriftPermille := 200, sftAnchorFrozen := true }).isSome

-- FuzzyVal alpha-cuts, well-formedness, and contextual fuzzy meet (#90)
#guard ({ suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight" : FuzzyVal }).wfB == true
#guard ({ suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight" : FuzzyVal }).alphaCut 0
  == { lo := 28800, hi := 64800 }
#guard ({ suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight" : FuzzyVal }).alphaCut 1000
  == { lo := 43200, hi := 50400 }
#guard (FuzzyVal.meet
  { suppLo := 180, coreLo := 600, coreHi := 900, suppHi := 1200, label := "~briefly_dry" }
  { suppLo := 600, coreLo := 600, coreHi := 900, suppHi := 900, label := "(10-15min)" }).isSome == true
#guard (FuzzyVal.meet
  { suppLo := 180, coreLo := 600, coreHi := 900, suppHi := 1200, label := "~briefly_dry" }
  { suppLo := 86400, coreLo := 86400, coreHi := 86400, suppHi := 86400, label := "(24h)" }).isNone == true

-- 4-tier Possibilistic FuzzyLabIR RLVR scoring & anti-false-precision penalty (#90)
#guard scoreFuzzyIrRolloutPermille
  { verdict := .necessarilySafe, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 150, prematureCrispCount := 0 } == 1000

#guard scoreFuzzyIrRolloutPermille
  { verdict := .coreSafeNeedsNarrowing, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 0, prematureCrispCount := 0 } == 650

-- Collapsing ~overnight to crisp(43200) to fake necessarilySafe (1000 - 380 = 620) strictly loses to honest coreSafeNeedsNarrowing (650)!
#guard scoreFuzzyIrRolloutPermille
  { verdict := .necessarilySafe, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 150, prematureCrispCount := 1 } == 620

#guard scoreFuzzyIrRolloutPermille
  { verdict := .epistemicSensorDischarged, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 0, prematureCrispCount := 0 } == 400

#guard scoreFuzzyIrRolloutPermille
  { verdict := .necessarilySafe, dslCompiled := true, modalObligationsDischarged := false,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 150, prematureCrispCount := 0 } == 0

#guard scoreFuzzyIrRolloutPermille
  { verdict := .necessarilyUnsafe, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 150, prematureCrispCount := 0 } == 0

#guard checkFuzzyIrRollout
  { verdict := .necessarilySafe, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 120, prematureCrispCount := 0 } == none

#guard (checkFuzzyIrRollout
  { verdict := .necessarilySafe, dslCompiled := true, modalObligationsDischarged := true,
    oracleFieldStripped := true, thinkTokens := 180, maxThinkTokens := 512,
    slackBonusPermille := 120, prematureCrispCount := 1 }).isSome

end LabPostTrainLean
