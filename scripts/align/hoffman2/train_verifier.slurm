#!/bin/bash
# Slurm job for the Hoffman2 Slurm cluster (login.hoffman2.oarc.ucla.edu):
# LoRA SFT of the small span/IR verifier with profiling.
# Submit from the bundle root:
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-1.5B-Instruct,SEED=0 scripts/align/hoffman2/train_verifier.slurm
#SBATCH --account=pi_sautet
#SBATCH --constraint="RTXPRO6000Bw|H200|H100|A100|L40S|A6000"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=align_verifier
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source /u/local/Modules/default/init/modules.sh && module load cuda/12.8 || true
: "${MODEL:=Qwen/Qwen2.5-1.5B-Instruct}"
: "${STEPS:=2000}"
: "${SEED:=0}"
: "${BS:=32}"
: "${PER_LABEL:=6000}"
: "${ROOT:=/u/scratch/y/yaniguan/protocol_align}"
: "${PY:=/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/venv_cu128/bin/python}"
export HF_HOME=/u/scratch/y/yaniguan/autolab_gpu/hf_cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME=/u/scratch/y/yaniguan/autolab_gpu/torch_cache TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$ROOT/tmp/triton_${SLURM_JOB_ID} TMPDIR=$ROOT/tmp/job_${SLURM_JOB_ID}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR"
OUT=$ROOT/runs/verifier_$(basename $MODEL)_s${SEED}_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$ROOT/code"
export PYTHONPATH=src
nvidia-smi > "$OUT/nvidia_smi_start.txt"
: "${VAL_DATA:=$ROOT/data/pairs_bio_val.jsonl}"
: "${TEST_DATA:=}"
TEST_ARGS=()
if [ -n "$TEST_DATA" ]; then
  TEST_ARGS=(--test "$TEST_DATA")
fi
"$PY" scripts/align/train_verifier.py --model "$MODEL" --max-steps "$STEPS" --bs "$BS" --seed "$SEED" \
  --per-label "$PER_LABEL" --val-per-label 500 --max-len 384 \
  --train "$ROOT/data/pairs_bio_train.jsonl" --val "$VAL_DATA" "${TEST_ARGS[@]}" --out "$OUT" --profile-steps 20,25
nvidia-smi > "$OUT/nvidia_smi_end.txt"
echo "done $OUT"
