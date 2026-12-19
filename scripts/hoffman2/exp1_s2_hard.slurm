#!/bin/bash
# S2-hard experiment 1 on the Hoffman2 Slurm cluster (login.hoffman2.oarc.ucla.edu).
# Array index 0-4: SFT (core stage, seed = index). Index 5-9: GRPO full reward + GRPO format-only
# (seed = index - 5), which waits until the matching SFT adapter exists.
#   sbatch scripts/hoffman2/exp1_s2_hard.slurm
#SBATCH --account=pi_sautet
#SBATCH --partition=pi_shared
#SBATCH --constraint="RTXPRO6000Bw|H200|H100|A100|L40S|A6000"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --job-name=s2hard
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
source /u/local/Modules/default/init/modules.sh && module load cuda/12.8 || true
R=/u/scratch/y/yaniguan/protocol_align
export HF_HOME=/u/scratch/y/yaniguan/autolab_gpu/hf_cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME=/u/scratch/y/yaniguan/autolab_gpu/torch_cache TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$R/tmp/triton_${SLURM_JOB_ID} TMPDIR=$R/tmp/job_${SLURM_JOB_ID}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR"
PY=/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/venv_cu128/bin/python
cd "$R/s2_hard_code"
export PYTHONPATH=$R/s2_hard_code:$R/s2_hard_code/src
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
IDX=${SLURM_ARRAY_TASK_ID}
if [ "$IDX" -lt 5 ]; then
  SEED=$IDX
  "$PY" scripts/posttrain/run_reward_ablation_gpu.py --scenario s2_hard --seed "$SEED" --stage core \
    --out-root "$R/s2_hard/results" --ckpt-root "$R/s2_hard/ckpt"
else
  SEED=$((IDX - 5))
  for i in $(seq 1 240); do
    [ -f "$R/s2_hard/ckpt/s2_hard/seed_${SEED}/sft/adapter_config.json" ] && break
    sleep 60
  done
  test -f "$R/s2_hard/ckpt/s2_hard/seed_${SEED}/sft/adapter_config.json"
  "$PY" scripts/posttrain/run_reward_ablation_gpu.py --scenario s2_hard --seed "$SEED" --stage rl \
    --methods grpo_true,grpo_format --out-root "$R/s2_hard/results" --ckpt-root "$R/s2_hard/ckpt"
fi
echo "done idx=$IDX seed=$SEED"
