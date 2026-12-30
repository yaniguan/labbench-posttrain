#!/usr/bin/env bash
# Staged showcase job for ONE already-provisioned GPU machine (for example a Lambda instance).
# This script never creates, resizes, or terminates instances; start it on a machine you launched yourself.
#
#   bash scripts/showcase/run_lambda.sh                       # all stages, resumable
#   ONLY="pilot_sft pilot_sft_eval" bash scripts/showcase/run_lambda.sh
#   PRICE_PER_HOUR=4.89 BUDGET_USD=90 JOB_START_EPOCH=$(date +%s) bash scripts/showcase/run_lambda.sh
#
# Supervisor interface (all under results/showcase):
#   stages/<stage>.started   epoch seconds when the stage began
#   stages/<stage>.done      JSON {stage, exit, wall_s, ...}: finished (a rerun skips it)
#   stages/<stage>.failed    JSON {stage, exit, wall_s, reason, log_tail}: the job stops after a required stage fails
#   stages/<stage>.skipped   JSON {stage, reason}: optional stage skipped (budget guard or not applicable)
#   stages/CURRENT           name of the running stage; stages/JOB_DONE or stages/JOB_STOPPED at the end
#   logs/<stage>.log         stdout+stderr of the stage
#   metrics_live.json        refreshed every 30 s (stage, step, loss, reward, strict, tokens/s, GPU sample, est. spend)
#   profile/gpu_samples.csv  nvidia-smi samples every 5 s for the whole job
#
# Budget guard: est. spend = (now - JOB_START_EPOCH) / 3600 * PRICE_PER_HOUR. Before each stage, if
# spend + the stage's estimated cost (EST_H below, H100 SXM hours, estimates) would pass BUDGET_USD, an
# optional stage is skipped and a required stage stops the job (stages/budget.failed). BUDGET_USD defaults
# to 90, leaving $10 of a $100 cap for provisioning, download, and teardown. Set JOB_START_EPOCH to the
# instance launch time so the guard counts the whole instance lifetime.
#
# Exit codes: 0 all stages done; 3 pilot no-go (stages/pilot_gates.failed, reason no-go); 4 budget stop;
# 1 a required stage failed.
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
export PYTHONPATH="$ROOT:$ROOT/src"
export TOKENIZERS_PARALLELISM=false
VENV="${VENV:-$ROOT/.venv-showcase}"
PY="${PY:-$VENV/bin/python}"
RES=results/showcase
STAGES_DIR=$RES/stages
LOGS=$RES/logs
PROF=$RES/profile
PILOT_CFG="${PILOT_CFG:-configs/showcase/pilot.yaml}"
FULL_CFG="${FULL_CFG:-configs/showcase/full.yaml}"
PRICE_PER_HOUR="${PRICE_PER_HOUR:-4.89}"
BUDGET_USD="${BUDGET_USD:-90}"
ONLY="${ONLY:-}"
mkdir -p "$STAGES_DIR" "$LOGS" "$PROF"
[[ -f $STAGES_DIR/JOB_START ]] || echo "${JOB_START_EPOCH:-$(date +%s)}" > "$STAGES_DIR/JOB_START"
JOB_START_EPOCH="${JOB_START_EPOCH:-$(cat "$STAGES_DIR/JOB_START")}"
export JOB_START_EPOCH PRICE_PER_HOUR
rm -f "$STAGES_DIR/JOB_DONE" "$STAGES_DIR/JOB_STOPPED"

# Estimated H100 SXM hours per stage (docs/showcase/COST_PLAN.md; estimates, used only by the guard).
declare -A EST_H=(
  [setup]=0.25 [data]=0.10 [leakage]=0.05 [controls]=0.03 [cpu_baselines]=0.10 [headroom_gate]=0.01
  [base_baselines]=0.30 [large_baselines]=0.30 [large_baselines_optional]=0.25
  [pilot_sft]=0.15 [pilot_sft_eval]=0.08 [pilot_sft_full]=0.25 [pilot_variance]=0.08 [pilot_grpo]=0.20 [pilot_gates]=0.01
  [full_sft]=1.00 [full_sft_eval]=0.40 [full_filter]=0.50 [full_grpo_s0]=1.60 [full_grpo_s1]=1.60 [full_grpo_format]=0.80
  [full_grpo_eval]=0.80 [final_select]=0.01 [export]=0.05 [latency]=0.10 [closed_loop]=0.10 [profile]=0.35 [report]=0.02
)
# Optional stages: skipped by the budget guard, and a failure does not stop the job. headroom_gate is the
# pre-registered report (headroom_gate.json); the go/no-go decision is pilot_gates.
OPTIONAL=" large_baselines_optional headroom_gate full_grpo_s1 full_grpo_format "

log() { echo "[$(date +%H:%M:%S)] $*"; }
now() { date +%s; }
spend() { awk -v s="$JOB_START_EPOCH" -v n="$(now)" -v p="$PRICE_PER_HOUR" 'BEGIN { printf "%.2f", (n - s) / 3600 * p }'; }
json_str() { "$PY" -c 'import json,sys; print(json.dumps(sys.stdin.read()))' 2>/dev/null || echo '""'; }
marker() {  # marker <stage> <kind> <json-body>
  echo "$3" > "$STAGES_DIR/$1.$2.tmp" && mv "$STAGES_DIR/$1.$2.tmp" "$STAGES_DIR/$1.$2"
}

# ------------------------------------------------------------------ background samplers
SAMPLERS=()
start_samplers() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,nounits -l 5 >> "$PROF/gpu_samples.csv" 2>/dev/null &
    SAMPLERS+=($!)
  fi
  if [[ -x "$PY" ]]; then
    "$PY" scripts/showcase/live_metrics.py --watch --interval 30 >/dev/null 2>&1 &
    SAMPLERS+=($!)
  fi
}
stop_samplers() { for p in "${SAMPLERS[@]:-}"; do [[ -n "$p" ]] && kill "$p" 2>/dev/null; done; SAMPLERS=(); }
trap 'stop_samplers' EXIT

# ------------------------------------------------------------------ stage runner
STOP=""
stage() {  # stage <name> <command...>
  local name=$1; shift
  [[ -n "$STOP" ]] && return 0
  if [[ -n "$ONLY" && " $ONLY " != *" $name "* ]]; then return 0; fi
  if [[ -f $STAGES_DIR/$name.done ]]; then log "skip $name (done)"; return 0; fi
  rm -f "$STAGES_DIR/$name.failed" "$STAGES_DIR/$name.skipped"
  local est=${EST_H[$name]:-0.1}
  local need
  need=$(awk -v s="$(spend)" -v e="$est" -v p="$PRICE_PER_HOUR" 'BEGIN { printf "%.2f", s + e * p }')
  if awk -v n="$need" -v b="$BUDGET_USD" 'BEGIN { exit !(n > b) }'; then
    if [[ "$OPTIONAL" == *" $name "* ]]; then
      log "skip $name: budget guard (spend \$$(spend) + est \$$(awk -v e="$est" -v p="$PRICE_PER_HOUR" 'BEGIN{printf "%.2f", e*p}') > \$$BUDGET_USD)"
      marker "$name" skipped "{\"stage\": \"$name\", \"reason\": \"budget guard\", \"spend_usd\": $(spend), \"budget_usd\": $BUDGET_USD}"
      return 0
    fi
    log "STOP before $name: budget guard (projected \$$need > \$$BUDGET_USD)"
    marker budget failed "{\"stage\": \"$name\", \"reason\": \"budget guard\", \"spend_usd\": $(spend), \"projected_usd\": $need, \"budget_usd\": $BUDGET_USD}"
    STOP=4; return 0
  fi
  echo "$name" > "$STAGES_DIR/CURRENT"
  echo "$(now) spend_usd=$(spend)" > "$STAGES_DIR/$name.started"
  log "stage $name (est ${est} h; spend so far \$$(spend))"
  local t0 rc
  t0=$(now)
  "$@" > "$LOGS/$name.log" 2>&1
  rc=$?
  local wall=$(( $(now) - t0 ))
  if [[ $rc -eq 0 ]]; then
    marker "$name" done "{\"stage\": \"$name\", \"exit\": 0, \"wall_s\": $wall, \"spend_usd\": $(spend)}"
    log "done $name (${wall}s)"
  else
    local reason="exit $rc"
    [[ $name == pilot_gates && $rc -eq 3 ]] && reason="no-go: no skill passed the pilot gates"
    marker "$name" failed "{\"stage\": \"$name\", \"exit\": $rc, \"wall_s\": $wall, \"spend_usd\": $(spend), \"reason\": \"$reason\", \"log_tail\": $(tail -n 30 "$LOGS/$name.log" | json_str)}"
    log "FAILED $name ($reason); see $LOGS/$name.log"
    if [[ "$OPTIONAL" == *" $name "* ]]; then return 0; fi
    STOP=$([[ $rc -eq 3 ]] && echo 3 || echo 1)
  fi
}

# ------------------------------------------------------------------ stage bodies
do_setup() (  # subshell: set -e stays local to this stage
  set -e
  nvidia-smi || true
  if [[ ! -x "$PY" ]]; then python3 -m venv "$VENV"; fi
  "$PY" -m pip install -q -U pip wheel
  # vLLM brings a matching torch; if it cannot install, the batched HF engine is used (--engine auto).
  "$PY" -m pip install -q vllm || echo "vllm install failed; generation falls back to batched HF generate"
  "$PY" -m pip install -q torch "transformers>=4.56" "peft>=0.17" accelerate safetensors pyyaml scipy numpy pytest
  "$PY" -m pip install -q -r requirements.txt || echo "some optional requirements failed to install (not needed by the showcase)"
  "$PY" - <<'EOF'
import importlib.util, json, torch
info = {"torch": torch.__version__, "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vllm": importlib.util.find_spec("vllm") is not None, "peft": importlib.util.find_spec("peft") is not None}
print(json.dumps(info))
open("results/showcase/env.json", "w").write(json.dumps(info, indent=1))
EOF
  command -v nsys >/dev/null || sudo apt-get install -y -q nsight-systems-cli >/dev/null 2>&1 || \
    echo "nsys unavailable: the profile stage falls back to the torch profiler"
  command -v nsys && nsys --version || true
)

do_data() {
  # Reuse uploaded datasets when every file matches manifest.json; otherwise rebuild (same seeds and sizes).
  if "$PY" - <<'EOF'
import hashlib, json, sys
from pathlib import Path
m = json.loads(Path("data/showcase/manifest.json").read_text())
for skill, splits in m["skills"].items():
    for split, e in splits.items():
        if not isinstance(e, dict) or "sha256" not in e:
            continue
        p = Path(e["path"])
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
            sys.exit(1)
print("datasets present and match manifest.json; not rebuilt")
EOF
  then return 0; fi
  "$PY" scripts/showcase/build_datasets.py
}

do_report() {
  "$PY" scripts/showcase/report_tables.py > "$RES/tables.md"
  "$PY" scripts/showcase/profile_summary.py --out "$PROF" > /dev/null || true
  "$PY" scripts/showcase/live_metrics.py > /dev/null
}

pilot() { "$PY" scripts/showcase/pilot.py --config "$PILOT_CFG" --stage "$1"; }
full() { "$PY" scripts/showcase/full_run.py --config "$FULL_CFG" --stage "$1"; }

# ------------------------------------------------------------------ the job
stage setup do_setup
start_samplers
stage data do_data
stage leakage "$PY" scripts/showcase/check_leakage.py
stage controls "$PY" scripts/showcase/audit_controls.py --n 500 --workers "$(nproc)"
stage cpu_baselines "$PY" scripts/showcase/run_baselines.py --workers "$(nproc)"
stage base_baselines pilot base_baselines
stage large_baselines pilot large_baselines
stage large_baselines_optional pilot large_baselines_optional
stage headroom_gate "$PY" scripts/showcase/headroom_gate.py
stage pilot_sft pilot pilot_sft
stage pilot_sft_eval pilot pilot_sft_eval
stage pilot_sft_full pilot pilot_sft_full
stage pilot_variance pilot pilot_variance
stage pilot_grpo pilot pilot_grpo
stage pilot_gates pilot pilot_gates
stage full_sft full full_sft
stage full_sft_eval full full_sft_eval
stage full_filter full full_filter
stage full_grpo_s0 full full_grpo_s0
stage full_grpo_format full full_grpo_format
stage full_grpo_s1 full full_grpo_s1
stage full_grpo_eval full full_grpo_eval
stage final_select full final_select
stage export full export
stage latency full latency
stage closed_loop full closed_loop
stage profile full profile
stage report do_report

stop_samplers
rm -f "$STAGES_DIR/CURRENT"
if [[ -n "$STOP" ]]; then
  echo "{\"exit\": $STOP, \"spend_usd\": $(spend)}" > "$STAGES_DIR/JOB_STOPPED"
  log "job stopped (exit $STOP); est. spend \$$(spend)"
  exit "$STOP"
fi
echo "{\"spend_usd\": $(spend)}" > "$STAGES_DIR/JOB_DONE"
log "job done; est. spend \$$(spend)"
