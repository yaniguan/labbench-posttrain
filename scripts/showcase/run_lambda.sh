#!/usr/bin/env bash
# Full showcase sequence on ONE already-provisioned GPU machine (for example a Lambda instance).
# This script never creates, resizes, or terminates instances; start it on a machine you launched yourself.
#
#   bash scripts/showcase/run_lambda.sh                 # everything
#   STAGES="gate sft filter pilot" bash scripts/showcase/run_lambda.sh
#
# Stages: deps data leakage controls baselines base gate sft filter pilot grpo eval latency profile
# Each stage writes under results/showcase and runs/showcase; a failed gate stops the run.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=.:src
PY="${PY:-python}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
SEEDS="${SEEDS:-0 1 2}"
STAGES="${STAGES:-deps data leakage controls baselines base gate pilot sft filter grpo eval latency profile}"
RUNS=runs/showcase/full
RES=results/showcase
want() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

if want deps; then
  log "install dependencies"
  $PY -m pip install -q -r requirements.txt
  $PY -m pip install -q "transformers>=4.51" accelerate safetensors pyyaml scipy
  nvidia-smi || true
  command -v nsys >/dev/null || log "nsys missing: sudo apt-get install -y nsight-systems-cli (profiling falls back to the torch profiler)"
fi

if want data; then
  log "build datasets"
  $PY scripts/showcase/build_datasets.py
fi
want leakage && { log "leakage"; $PY scripts/showcase/check_leakage.py; }
want controls && { log "controls"; $PY scripts/showcase/audit_controls.py --n 500 --no-fail; }
want baselines && { log "CPU baselines"; $PY scripts/showcase/run_baselines.py; }

if want base; then
  log "base model baselines (same prompt, schema, token budget)"
  for fs in 0 3; do
    $PY scripts/showcase/run_baselines.py --model "$MODEL" --few-shot $fs --k 4 --temperature 0.7 --splits dev --n 500 --batch-size 8
  done
  $PY scripts/showcase/run_baselines.py --model "$MODEL" --few-shot 3 --few-shot-mode retrieval --splits dev --n 500 --batch-size 8
fi

if want gate; then
  log "headroom gate (before training)"
  $PY scripts/showcase/headroom_gate.py
fi

if want pilot; then
  log "pilot with go/no-go gates"
  $PY scripts/showcase/pilot.py --config configs/showcase/pilot.yaml
fi

if want sft; then
  log "full SFT"
  $PY scripts/showcase/train_sft.py --model "$MODEL" --out $RUNS/sft --steps 1500 --batch-size 16 --micro-batch-size 1 \
    --lr 1e-5 --max-length 24576 --gradient-checkpointing --nvtx
fi

if want filter; then
  log "GRPO prompt filter"
  $PY scripts/showcase/filter_grpo_prompts.py --model $RUNS/sft/hf --n 1000 --group-size 8 --out $RES/grpo_filter
  $PY scripts/showcase/headroom_gate.py --require-complete
fi

if want grpo; then
  for s in $SEEDS; do
    log "GRPO true reward seed $s"
    $PY scripts/showcase/train_grpo.py --sft $RUNS/sft/hf --out $RUNS/grpo_s$s --keep-ids $RES/grpo_filter/kept_ids.json \
      --steps 150 --prompts-per-step 8 --group-size 8 --lr 1e-6 --kl-coef 0.01 --micro-batch-size 1 --batched-group --seed $s
  done
  log "GRPO format-reward control arm seed 0"
  $PY scripts/showcase/train_grpo.py --sft $RUNS/sft/hf --out $RUNS/grpo_format_s0 --keep-ids $RES/grpo_filter/kept_ids.json \
    --reward format --steps 150 --prompts-per-step 8 --group-size 8 --lr 1e-6 --kl-coef 0.01 --micro-batch-size 1 --batched-group --seed 0
fi

if want eval; then
  for split in dev test_id test_ood; do
    $PY scripts/showcase/eval.py --model $RUNS/sft/hf --tag sft --split $split --k 4 --temperature 0.7
    $PY scripts/showcase/eval.py --model $RUNS/sft/hf --tag sft_greedy --split $split
    for s in $SEEDS; do
      $PY scripts/showcase/eval.py --model $RUNS/grpo_s$s/hf --tag grpo_s$s --split $split
    done
    $PY scripts/showcase/eval.py --model $RUNS/grpo_format_s0/hf --tag grpo_format_s0 --split $split
    for sk in protocol recovery design; do
      for s in $SEEDS; do
        $PY scripts/showcase/eval.py --compare $RES/eval/grpo_s$s/$sk/$split.jsonl $RES/eval/sft_greedy/$sk/$split.jsonl
      done
      $PY scripts/showcase/eval.py --compare $RES/eval/grpo_s0/$sk/$split.jsonl $RES/eval/grpo_format_s0/$sk/$split.jsonl
    done
  done
  $PY scripts/showcase/export_checkpoint.py --src $RUNS/grpo_s0/hf --out exports/showcase_grpo_s0 --dtype bfloat16
  $PY scripts/showcase/demo.py --base-model "$MODEL" --trained-model exports/showcase_grpo_s0 | tee $RES/demo.txt
fi

if want latency; then
  $PY scripts/showcase/run_baselines.py --model "$MODEL" --latency --n 32 --batch-size 8 --tag base
  $PY scripts/showcase/run_baselines.py --model exports/showcase_grpo_s0 --latency --n 32 --batch-size 8 --tag grpo_s0
fi

if want profile; then
  log "Nsight Systems profiles (short runs)"
  bash scripts/showcase/profile_nsys.sh $RES/nsys_grpo -- $PY scripts/showcase/train_grpo.py --sft $RUNS/sft/hf \
    --out runs/showcase/profile_grpo --keep-ids $RES/grpo_filter/kept_ids.json --steps 6 --prompts-per-step 8 --batched-group
  bash scripts/showcase/profile_nsys.sh $RES/nsys_sft -- $PY scripts/showcase/train_sft.py --model "$MODEL" \
    --out runs/showcase/profile_sft --steps 10 --batch-size 16 --micro-batch-size 1 --max-length 24576 --gradient-checkpointing --nvtx
fi
log "done"
