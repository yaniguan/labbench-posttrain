# Hoffman2 jobs for the alignment verifier

1. Rebuild deduplicated data with `scripts/align/build_mutation_set.py` into `$SCRATCH/protocol_align/data` (asserts 0 cross-split exact `(source, ir)` duplicates and records dropped counts in `summary_bio.json`).
2. Create a venv at `$HOME/venvs/labpt` with torch (CUDA), transformers, peft and this package.
3. Check the GPU types the queue offers (`qhost -F gpu`, or the Hoffman2 GPU docs).
4. Submit selection sweep on `pairs_bio_val.jsonl` on the Slurm login host (`login.hoffman2.oarc.ucla.edu`): `bash scripts/align/hoffman2/sweep.sh` (9 jobs), or one job with `sbatch --export=ALL,MODEL=...,SEED=... scripts/align/hoffman2/train_verifier.slurm`.
5. After choosing the model on `pairs_bio_val.jsonl`, evaluate the selected model once on `pairs_bio_test.jsonl` by passing `TEST_DATA=$ROOT/data/pairs_bio_test.jsonl`.

Every run writes `profile.json`, `torch_trace.json`, `profiler_table.txt`, `eval.json` (deterministic tier-1 baseline, base LM, and trained LM per-label precision/recall and accuracy by mutation type), and `val_preds.jsonl` (plus `test_preds.jsonl` when `TEST_DATA` is set).
