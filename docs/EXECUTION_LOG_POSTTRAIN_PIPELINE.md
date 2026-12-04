# Agent Execution & Protocol-Repair Trace Post-Training Pipeline (Pipeline 8)

`posttrain/execution_log_pipeline.py` converts multi-step scientific coding and wet-lab simulator execution traces into leak-free SFT, DPO, and RLVR post-training datasets.

## Supported Public Trace Sources

| Source ID | Upstream Repository | SPDX License | Commercial OK | Primary Schema |
|---|---|---|---|---|
| `science_agent_bench` | `osu-nlp-group/ScienceAgentBench` | `MIT` | Yes | Multi-step scientific coding & self-debug execution history (`task_inst`, `history`, `pred_program`, `traceback`, `verifier_score`) |
| `hal_harness` | `princeton-pli/hal-harness` | `MIT` | Yes | Multi-turn agent tool/code execution logs (`benchmark_name`, `run_id`, `steps`, `stdout_stderr_log`, `score`) |
| `opentrons_stepbot_repair` | `Opentrons/opentrons` + `stepbot` | `Apache-2.0` / `MIT` | Yes | Robot protocol simulator execution-repair traces (`task_id`, `prompt`, `attempts=[{code, stdout_stderr_log, exit_code, verifier_score}]`) |

## Fail-Closed Contamination & License Gate (`ExecutionTraceGate`)

Before any trace can enter `train`, `val`, or `test` post-training views, `ExecutionTraceGate.validate_for_training()` enforces four fail-closed checks:

1. **Evaluation Benchmark Block (`EvalBenchmarkContaminationError`)**: Blocks `purpose_tag="eval_only"` and any trace referencing held-out benchmarks (`LAB-Bench`, `ScienceBench`, `ChemBench`, `SuperGPQA`, `BixBench`, `ether0-benchmark`), including `HAL` logs recorded on evaluation benchmarks.
2. **Obfuscation-Resilient Canary & 13-Gram Scan**: Scans prompts, code attempts, rationales, and simulator logs through `normalize_and_scan_canary` (`NFKC`, homoglyph folding, percent/unicode/hex/Base64 decoding) plus 13-gram overlap against `load_labbench_index()`.
3. **Non-Commercial Gate (`NonCommercialTraceBlockedError`)**: Rejects `LicenseRef-FineBio-NC`, `CC-BY-NC-4.0`, and `commercial_use_ok=False` records by default (`commercial_only=True`).
4. **Unlicensed Provenance Block (`UnlicensedTraceBlockedError`)**: Rejects `UNASSERTED` / missing licenses and unlicensed `Opentrons/Protocols` scrapes.

## Lineage-Aware `SplitGuard` & 3-Stage Exporters

- **Lineage Isolation (`partition_traces_by_lineage`)**: Strips rollout/attempt/seed/revision suffixes (`_attempt1`, `_repair2`, `_seed3`, `_v2`) so all attempts and revisions of a task/protocol share one `lineage_id` guarded by `labrl.data.SplitGuard`.
- **Stage A — Multi-Turn Execution-Repair SFT (`export_sft_sequences` + `pack_sft_for_protocol_seq_norm`)**: Emits explicit segment boundaries (`prompt`, `failed_attempt`, `simulator_feedback`, `repair_cue` with `loss_mask=0`, and `repair_completion` with `loss_mask=1`) and packs them into 4D block-diagonal `protocol_pack_seq_norm` batches with zero cross-protocol attention leakage.
- **Stage B — Verified Preference Pairs (`export_dpo_preference_pairs`)**: Pairs verified passing repairs (`exit_code == 0`, high `verifier_score`) against logged failing attempts from the same `task_id` for DPO.
- **Stage C — RLVR Prompts & Deterministic Log Verifiers (`export_rlvr_prompts_and_specs` + `verify_execution_repair_rollout`)**: Emits multi-channel `RewardPacket`s (`reward/syntax_and_safety`, `reward/bug_remediation`, `reward/conciseness_and_hygiene`) ready for GRPO and GDPO.

## CLI Usage

```bash
python -m posttrain.execution_log_pipeline --list-sources
python -m posttrain.execution_log_pipeline --output-dir outputs/execution_posttrain
python scripts/posttrain/fetch_execution_traces.py
```
