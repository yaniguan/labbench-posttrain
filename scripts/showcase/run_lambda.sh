#!/usr/bin/env bash
# Staged showcase job for ONE already-provisioned GPU machine (for example a Lambda instance).
# This script never creates, resizes, or terminates instances; start it on a machine you launched yourself.
#
#   bash scripts/showcase/run_lambda.sh                       # all stages, resumable
#   ONLY="pilot_sft pilot_sft_eval" bash scripts/showcase/run_lambda.sh
#   PRICE_PER_HOUR=4.89 BUDGET_USD=90 JOB_START_EPOCH=$(date +%s) bash scripts/showcase/run_lambda.sh
#   REUSE_FROM=results/showcase_prev bash scripts/showcase/run_lambda.sh      # reuse uploaded CPU baselines
#   REUSE_FROM=results/showcase_prev REUSE_STAGES="cpu_baselines base_baselines large_baselines large_baselines_optional" \
#     bash scripts/showcase/run_lambda.sh                                      # reuse GPU baselines too
#
# Supervisor interface (all under results/showcase):
#   stages/<stage>.started   epoch seconds when the stage began
#   stages/<stage>.done      JSON {stage, exit, wall_s, ...}: finished (a rerun skips it)
#   stages/<stage>.failed    JSON {stage, exit, wall_s, reason, log_tail}: the job stops after a required stage fails
#   stages/<stage>.skipped   JSON {stage, reason}: optional stage skipped (budget guard or not applicable)
#   stages/CURRENT           name of the running stage; stages/JOB_DONE or stages/JOB_STOPPED at the end
#   stages/JOB_SMOKE_FAILED  the GPU smoke failed (exit 5): the job did NOT finish and wrote neither JOB_DONE nor
#                            JOB_STOPPED; keep the instance, fix over SSH, and rerun this script (it resumes at gpu_smoke)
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
# GPU smoke (stage gpu_smoke, right after setup and data): a few LoRA SFT steps, a few GRPO steps with real
# rollouts, one eval generation, and a short Nsight Systems capture (scripts/showcase/gpu_smoke.py, a few
# minutes). SMOKE_ARGS adds flags, for example "--allow-no-nsys" or "--allow-fallback".
#
# Baseline reuse: with REUSE_FROM=<dir> (a results/showcase directory from an earlier run, with
# baseline_provenance.json from scripts/showcase/baseline_cache.py stamp), each stage in REUSE_STAGES (default
# cpu_baselines) is restored instead of run when the dataset manifest, the scoring/prompt code, and the stage
# settings are unchanged and the stored files pass validation (baseline_cache.py restore); otherwise the stage
# runs. Its .done marker then records "reused": true. GPU baseline stages are reused only when listed.
#
# Exit codes: 0 all stages done; 3 pilot no-go (stages/pilot_gates.failed, reason no-go); 4 budget stop;
# 5 GPU smoke failed (stages/gpu_smoke.failed and stages/JOB_SMOKE_FAILED; not a finished job); 1 a required stage failed.
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
export PYTHONPATH="$ROOT:$ROOT/src"
export TOKENIZERS_PARALLELISM=false
# vLLM must never fork its engine after CUDA is initialized ("Cannot re-initialize CUDA in forked subprocess").
export VLLM_WORKER_MULTIPROC_METHOD=spawn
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
REUSE_FROM="${REUSE_FROM:-}"
REUSE_STAGES="${REUSE_STAGES:-cpu_baselines}"
SMOKE_ARGS="${SMOKE_ARGS:-}"
SMOKE_EXIT=5
HOLD_EXIT=6
FAILED_STAGE=""
# Required stages whose failure keeps the instance for an SSH fix instead of writing JOB_STOPPED.
HOLD_STAGES=" setup data gpu_smoke leakage controls cpu_baselines base_baselines large_baselines pilot_sft pilot_sft_eval pilot_sft_full pilot_variance pilot_grpo pilot_gates "
mkdir -p "$STAGES_DIR" "$LOGS" "$PROF"
[[ -f $STAGES_DIR/JOB_START ]] || echo "${JOB_START_EPOCH:-$(date +%s)}" > "$STAGES_DIR/JOB_START"
JOB_START_EPOCH="${JOB_START_EPOCH:-$(cat "$STAGES_DIR/JOB_START")}"
export JOB_START_EPOCH PRICE_PER_HOUR
rm -f "$STAGES_DIR/JOB_DONE" "$STAGES_DIR/JOB_STOPPED" "$STAGES_DIR/JOB_SMOKE_FAILED" "$STAGES_DIR/JOB_HOLD_FAILED"

# Estimated H100 SXM hours per stage (docs/showcase/COST_PLAN.md; estimates, used only by the guard).
declare -A EST_H=(
  [setup]=0.25 [data]=0.10 [gpu_smoke]=0.15 [leakage]=0.05 [controls]=0.03 [cpu_baselines]=0.10 [headroom_gate]=0.01
  [base_baselines]=0.30 [large_baselines]=0.30 [large_baselines_optional]=0.25
  [pilot_sft]=0.85 [pilot_sft_eval]=0.10 [pilot_sft_full]=0.01 [pilot_variance]=0.15 [pilot_grpo]=0.50 [pilot_gates]=0.01
  [full_sft]=2.80 [full_sft_eval]=0.80 [full_filter]=0.80 [full_grpo_s0]=5.00 [full_grpo_s1]=5.00 [full_grpo_format]=2.50
  [full_grpo_eval]=1.50 [final_select]=0.01 [export]=0.05 [latency]=0.10 [closed_loop]=0.10 [profile]=0.35 [report]=0.02
)
# Optional stages: skipped by the budget guard, and a failure does not stop the job. headroom_gate is the
# pre-registered report (headroom_gate.json); the go/no-go decision is pilot_gates.
OPTIONAL=" large_baselines_optional headroom_gate full_grpo_s1 full_grpo_format "

log() { echo "[$(date +%H:%M:%S)] $*"; }
now() { date +%s; }
PRIOR_SPEND_USD="${PRIOR_SPEND_USD:-0}"
spend() { awk -v s="$JOB_START_EPOCH" -v n="$(now)" -v p="$PRICE_PER_HOUR" -v prior="$PRIOR_SPEND_USD" 'BEGIN { printf "%.2f", prior + (n - s) / 3600 * p }'; }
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
  if [[ -n "$REUSE_FROM" && " $REUSE_STAGES " == *" $name "* ]]; then
    local info
    if info=$("$PY" scripts/showcase/baseline_cache.py restore --from "$REUSE_FROM" --stage "$name" 2> "$LOGS/$name.reuse.err" \
                | tee "$LOGS/$name.reuse.log" | tail -n 1) && [[ "$info" == "{"* ]]; then
      marker "$name" done "$info"
      log "reused $name from $REUSE_FROM"
      "$PY" scripts/showcase/baseline_cache.py stamp --results "$RES" >> "$LOGS/$name.reuse.log" 2>&1 || true
      return 0
    fi
    log "cannot reuse $name from $REUSE_FROM (see $LOGS/$name.reuse.log); running it"
  fi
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
    if [[ " cpu_baselines base_baselines large_baselines large_baselines_optional " == *" $name "* ]]; then
      "$PY" scripts/showcase/baseline_cache.py stamp --results "$RES" >> "$LOGS/$name.log" 2>&1 || log "baseline stamp failed (reuse unavailable later)"
    fi
  else
    local reason="exit $rc"
    [[ $name == pilot_gates && $rc -eq 3 ]] && reason="no-go: no skill passed the pilot gates"
    [[ $name == gpu_smoke ]] && reason="gpu smoke failed (exit $rc); see results/showcase/gpu_smoke.json"
    marker "$name" failed "{\"stage\": \"$name\", \"exit\": $rc, \"wall_s\": $wall, \"spend_usd\": $(spend), \"reason\": \"$reason\", \"log_tail\": $(tail -n 30 "$LOGS/$name.log" | json_str)}"
    log "FAILED $name ($reason); see $LOGS/$name.log"
    if [[ "$OPTIONAL" == *" $name "* ]]; then return 0; fi
    if [[ $name == gpu_smoke ]]; then STOP=$SMOKE_EXIT; return 0; fi
    if [[ " $HOLD_STAGES " == *" $name "* ]]; then
      FAILED_STAGE=$name
      STOP=$HOLD_EXIT
      return 0
    fi
    STOP=$([[ $rc -eq 3 ]] && echo 3 || echo 1)
  fi
}

# ------------------------------------------------------------------ stage bodies
install_nsys() {  # best effort: an existing install, the configured apt repositories, then NVIDIA's devtools repository
  command -v nsys >/dev/null && return 0
  local d
  for d in /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/nvidia/nsight-systems/*/bin /opt/nvidia/nsight-systems-cli/*/bin; do
    if [[ -x "$d/nsys" ]]; then sudo ln -sf "$d/nsys" /usr/local/bin/nsys && return 0; fi
  done
  sudo apt-get update -q >/dev/null 2>&1 || true
  sudo apt-get install -y -q nsight-systems-cli >/dev/null 2>&1 && return 0
  sudo apt-get install -y -q cuda-nsight-systems-13-0 >/dev/null 2>&1 && return 0
  local rel arch
  rel="ubuntu$(. /etc/os-release && echo "${VERSION_ID//./}")"; arch=$(dpkg --print-architecture)
  curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/$rel/x86_64/cuda-keyring_1.1-1_all.deb" &&
    sudo dpkg -i /tmp/cuda-keyring.deb >/dev/null &&
    echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/devtools/repos/$rel/$arch/ /" |
      sudo tee /etc/apt/sources.list.d/nvidia-devtools.list >/dev/null &&
    sudo apt-get update -q >/dev/null 2>&1 &&
    sudo apt-get install -y -q nsight-systems-cli >/dev/null 2>&1
}


ensure_python312() {  # always build the venv with Python 3.12, independent of the image python
  local ver=""
  if [[ -x "$PY" ]]; then
    ver=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])' || true)
  fi
  if [[ $ver == 3.12 ]]; then return 0; fi
  if [[ -e "$VENV" ]]; then
    echo "existing venv python is ${ver:-missing}; recreating it with Python 3.12"
    rm -rf "$VENV"
  fi
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  command -v uv >/dev/null 2>&1 || { echo "uv is required to install Python 3.12"; return 1; }
  uv python install 3.12
  uv venv --python 3.12 --seed "$VENV"
  ver=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  echo "venv python $ver ($PY)"
  [[ $ver == 3.12 ]]
}

do_setup() (  # subshell: set -e stays local to this stage
  set -e
  nvidia-smi || true
  ensure_python312
  "$PY" -m pip install -q -U pip wheel
  # Pinned versions (scripts/showcase/requirements-gpu.txt); the lock is the full resolved set for Python 3.12.
  local cons=() pyver driver major
  pyver=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  if [[ $pyver != 3.12 ]]; then echo "venv python is $pyver, expected 3.12"; exit 1; fi
  cons=(-c scripts/showcase/requirements-gpu.lock.txt)
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ')
  major=${driver%%.*}
  echo "nvidia driver $driver"
  if [[ -z $major || ! $major =~ ^[0-9]+$ ]]; then echo "could not read NVIDIA driver version"; exit 1; fi
  if (( major >= 580 )); then
    echo "driver $driver supports CUDA 13; installing pinned torch 2.14.0 (CUDA 13 build)"
    "$PY" -m pip install -q -r scripts/showcase/requirements-gpu.txt "${cons[@]}"
  elif (( major >= 525 )); then
    echo "driver $driver is below 580; installing torch 2.14.0+cu126"
    "$PY" -m pip install -q 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
    "$PY" -m pip install -q -r scripts/showcase/requirements-gpu.txt "${cons[@]}"
    "$PY" -m pip install -q --force-reinstall --no-deps 'torch==2.14.0+cu126' --index-url https://download.pytorch.org/whl/cu126
    "$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available()); raise SystemExit(0 if str(torch.version.cuda or "").startswith("12") and torch.cuda.is_available() else "torch CUDA 12.x is not usable")'
  else
    echo "driver $driver is too old for CUDA 12.6 torch builds"; exit 1
  fi
  "$PY" -m pip install -q -r requirements.txt "${cons[@]}" || echo "some optional requirements failed to install (not needed by the showcase)"
  install_nsys || echo "nsys unavailable: gpu_smoke fails unless SMOKE_ARGS=--allow-no-nsys; the profile stage uses the torch profiler"
  command -v nsys && nsys --version || true
  # Versions actually installed -> results/showcase/env.json; a pinned package with another version fails setup.
  "$PY" scripts/showcase/env_report.py --pins scripts/showcase/requirements-gpu.txt --out "$RES/env.json" --check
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
# shellcheck disable=SC2086
stage gpu_smoke "$PY" scripts/showcase/gpu_smoke.py $SMOKE_ARGS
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
if [[ "$STOP" == "$SMOKE_EXIT" ]]; then
  # Not a finished job: no JOB_DONE / JOB_STOPPED. The supervisor keeps the instance for an SSH fix; rerunning
  # this script resumes at gpu_smoke (setup and data are already done).
  echo "{\"exit\": $SMOKE_EXIT, \"stage\": \"gpu_smoke\", \"spend_usd\": $(spend), \"report\": \"$RES/gpu_smoke.json\", \"rerun\": \"bash scripts/showcase/run_lambda.sh\"}" \
    > "$STAGES_DIR/JOB_SMOKE_FAILED"
  log "GPU smoke failed (exit $SMOKE_EXIT); job not finished, waiting for a fix; est. spend \$$(spend)"
  exit "$SMOKE_EXIT"
fi
if [[ "$STOP" == "$HOLD_EXIT" ]]; then
  echo "{\"exit\": $HOLD_EXIT, \"stage\": \"$FAILED_STAGE\", \"spend_usd\": $(spend), \"rerun\": \"bash scripts/showcase/run_lambda.sh\"}" \
    > "$STAGES_DIR/JOB_HOLD_FAILED"
  log "$FAILED_STAGE failed (exit $HOLD_EXIT); job not finished, waiting for a fix; est. spend \$$(spend)"
  exit "$HOLD_EXIT"
fi
if [[ -n "$STOP" ]]; then
  echo "{\"exit\": $STOP, \"spend_usd\": $(spend)}" > "$STAGES_DIR/JOB_STOPPED"
  log "job stopped (exit $STOP); est. spend \$$(spend)"
  exit "$STOP"
fi
echo "{\"spend_usd\": $(spend)}" > "$STAGES_DIR/JOB_DONE"
log "job done; est. spend \$$(spend)"
