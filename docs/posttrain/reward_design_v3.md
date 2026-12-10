# Reward design v3: patched verifiers

This note lists the reward holes found by adversarial probing and how each one is closed.
The earlier rewards (`v1`, `v2` in `src/labpt/rewards.py`) are kept byte-for-byte so old result
files stay reproducible; the patched reward is selected with `reward_version="v3"`.
Every fix has an adversarial unit test in `tests/test_reward_hack_suite.py`.

## Composition rule

Each scenario reward is `gate x (one primary channel + at most two shaping channels)`.

* Gates (parsed, schema-valid, feasible, simulation passes, ...) are hard 0/1 multipliers.
  They are never normalized and never averaged with other channels.
* Channels are reported individually (`reward/*`) so GDPO can normalize them per channel.
* GDPO (`posttrain/advantages.py::gdpo_advantages`) now takes `std_floor` (default 0.0 keeps the
  old behaviour; the ablation uses 0.05) and an optional `gate`. With a gate, each group is
  centred on its gated-in rows only, divided by `max(std, floor)`, gate failures get a fixed
  advantage of -1, an all-fail group gets 0, and there is no second batch-level
  re-standardization.

## Fixes

| Hole | Exploit | Fix |
|---|---|---|
| `ordered_action_reward` (v1/v2) | A skeleton of verbs with empty params, or a truncated prefix, scores high on order/F1 | v3: a step only matches if its param score is >= 0.5; order is multiplied by coverage; `total = gate * (0.4 F1 + 0.3 order + 0.3 param)` |
| `schema_valid_actions` | Unknown parameter keys pass, so free text can be smuggled into params | v3 closed schema: `REQUIRED[verb] <= keys <= ALLOWED[verb]`, every numeric key must have a bound, strict JSON (a single fenced block is tolerated) |
| v1 IR total | A verb skeleton earned 2.0 / 3.0 | Same as above; old checkpoints are rescored under v1, v2 and v3 with `scripts/posttrain/rescore_protocol2actions.py` |
| Protocol QA abstain | Abstaining earned a calibration credit of 0.5, above the expected value of guessing on k-way items | `abstain_mode="fair"` (default): calibration `0.25 * (1 - (1/k)^2)`; `"legacy"` keeps the old values |
| Device-code checker (separate repo) | A protocol with no commands simulates cleanly and passes | `check_protocol_source(..., require_commands=True)` fails a no-op; the scenario reward also gates on command count > 0 |
| Liquid declarations | The program declares its own starting stocks, so any volume check can be satisfied | The S4 gate requires the declared liquids to equal the task spec exactly |
| Scheduling metrics (separate repo) | Model-supplied `best_bound` / `status` fields were trusted, so the gap could be faked | `compute_metrics(..., trust_solver_fields=False)` ignores model-supplied bound/status and discards a bound above a feasible makespan; the S3 reward decodes the job order server-side |
| OCSR `reward_batch` (separate repo) | Rows scored by self-agreement were used as if they were gold | New `gold_reward_batch` (InChIKey match 1.0, connectivity match 0.5, invalid 0); pseudo-label rows are tagged `label_source: model_pseudo_label` |

## Data and licence rules used by the ablation

* LAB-Bench items are evaluation-only and never enter training data.
* BioProBench is CC-BY-NC; it is used for non-commercial research only.
* The OCSR frozen test split is not used; validation uses the PMC validation split.
