#!/bin/bash
#SBATCH --job-name=bioworld_v2_scale
#SBATCH --account=pi_sautet
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/bioworld_v2_%j.out
#SBATCH --error=logs/bioworld_v2_%j.err
#
# Note: On UCLA Hoffman2 Slurm under --account=pi_sautet, do NOT pass -p campus or -p pi_shared
# (rejected by the cluster job_submit filter). Activate your repo venv before submitting.

set -euo pipefail
mkdir -p logs

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPU ==="
nvidia-smi

# 1. Scaled BioWorldJEPA v2 (CALiSol-23 13,228 rows + 20,517 robot frames, wider GPU config)
python scripts/posttrain/run_bioworld_decision_v2.py \
  --device cuda \
  --large-gpu \
  --seeds 0 1 2 3 4 \
  --robot-seeds 0 1 2 \
  --out-dir results/posttrain/bioworld_decision_v2_gpu

# 2. Fixed Issue #89 interleaved protocol-trajectory/v1 3-seed GPU run with adequate token budget
python scripts/posttrain/run_interleaved_varlen_operator_gpu.py \
  --model-name Qwen/Qwen3-1.7B \
  --seeds 0 1 2 \
  --eval-max-new-tokens 1792 \
  --rollout-max-new-tokens 1792 \
  --no-resume \
  --out-dir results/posttrain/interleaved_varlen_operator_v2

# 3. Optional CALiSol-23 LCB oracle sanity verification (CPU/GPU)
python scripts/posttrain/calisol_lcb_oracle.py

echo "=== DONE BioWorld v2 Hoffman2 Suite ==="
