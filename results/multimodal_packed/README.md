# Wave 8 Multimodal 4D-Packed `SFT -> DPO -> GDPO` Results Directory

Structured JSON and Markdown evaluation summaries produced by `scripts/posttrain/run_multimodal_packed_gpu.py` are written here:

- `bioenvs_audit.json`: Verifier threshold & anti-hack audit snapshot.
- `base_zero_shot.json`: Arm 1 (`base_zero_shot`) evaluation across `plain`, `matched`, and `distractor` context conditions.
- `seed_{0,1,2}_report.json`: Per-seed training, packing telemetry, zero-leakage probe, DPO/GDPO alignment metrics, and held-out evaluations across Arms 2–4 (`text_only_packed_sft`, `mm_packed_sft`, `mm_packed_sft_dpo_gdpo`).
- `summary.json` & `summary.md`: 3-seed `mean +- std` summary across all 4 controlled arms and 3 context conditions.

> Note: Compact LoRA adapter `.pt` checkpoints are written outside git (`--checkpoint-root`) so binary model weights (`> 2 MB`) are never committed.
