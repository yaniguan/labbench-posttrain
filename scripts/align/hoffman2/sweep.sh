#!/bin/bash
# Verifier sweep on the Hoffman2 Slurm cluster: three cached model sizes x three seeds.
set -euo pipefail
cd /u/scratch/y/yaniguan/protocol_align/code
mkdir -p logs
for MODEL in Qwen/Qwen3-0.6B Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct; do
  for SEED in 0 1 2; do
    BS=32; [ "$MODEL" = "Qwen/Qwen2.5-7B-Instruct" ] && BS=8
    sbatch --parsable --export=ALL,MODEL=$MODEL,SEED=$SEED,BS=$BS,STEPS=2000 scripts/align/hoffman2/train_verifier.slurm
  done
done
squeue -u "$USER"
