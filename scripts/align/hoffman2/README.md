# Hoffman2 jobs for the alignment verifier

1. Copy the repo and the data built by scripts/align/build_mutation_set.py to $SCRATCH/protocol_align/data.
2. Create a venv at $HOME/venvs/labpt with torch (CUDA), transformers, peft and this package.
3. Check the GPU types the queue offers (qhost -F gpu, or the Hoffman2 GPU docs).
4. Submit on the Slurm login host (login.hoffman2.oarc.ucla.edu): bash scripts/align/hoffman2/sweep.sh (9 jobs), or one job with sbatch --export=ALL,MODEL=...,SEED=... scripts/align/hoffman2/train_verifier.slurm.

Every run writes profile.json (samples/s, tokens/s, step-time breakdown into data, forward, backward and optimizer,
peak CUDA memory, nvidia-smi utilization samples), torch_trace.json (torch.profiler, 5 steps), profiler_table.txt,
eval.json (base and trained per-label precision and recall, accuracy by mutation type) and val_preds.jsonl.
