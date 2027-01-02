#!/usr/bin/env bash
# Profile a showcase training command with Nsight Systems and export stats plus the .nsys-rep timeline.
#
#   scripts/showcase/profile_nsys.sh <out_dir> -- python scripts/showcase/train_grpo.py --sft ... --steps 6 --profile
#
# The training scripts label rollout / score / fwd_bwd / opt (GRPO) and fwd (SFT, with --nvtx) with NVTX
# ranges, so the swimlane timeline in the Nsight Systems GUI shows each phase per step.
# The torch profiler and nsys both use CUPTI, so the nsys capture runs without --profile; take torch
# profiler traces in a separate short run. Without nsys, the command runs with the torch profiler
# (--profile added) and the script prints how to install Nsight Systems.
set -euo pipefail

if [[ $# -lt 3 || "$2" != "--" ]]; then
  echo "usage: $0 <out_dir> -- <command ...>" >&2
  exit 2
fi
OUT="$1"; shift 2
mkdir -p "$OUT"
export PYTHONPATH="${PYTHONPATH:-.:src}"

CMD=()
for a in "$@"; do [[ "$a" == "--profile" ]] || CMD+=("$a"); done

if command -v nsys >/dev/null 2>&1; then
  echo "nsys: $(nsys --version)"
  nsys profile \
    --trace=cuda,nvtx,osrt,cublas \
    --sample=none --cpuctxsw=none \
    --cuda-memory-usage=true \
    --force-overwrite=true \
    --output="$OUT/showcase" \
    "${CMD[@]}"
  nsys stats --force-export=true \
    --report nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,osrt_sum \
    --format csv --output "$OUT/stats" "$OUT/showcase.nsys-rep" || true
  nsys stats --report nvtx_sum "$OUT/showcase.nsys-rep" | tee "$OUT/nvtx_summary.txt" || true
  echo "timeline: $OUT/showcase.nsys-rep (open in the Nsight Systems GUI); stats: $OUT/stats_*.csv"
else
  cat >&2 <<'MSG'
nsys (Nsight Systems) is not installed; running with the torch profiler only.
Install on Ubuntu with the CUDA repository configured:
  sudo apt-get update && sudo apt-get install -y nsight-systems-cli
or download the CLI from https://developer.nvidia.com/nsight-systems and add its bin/ to PATH.
MSG
  FALLBACK_CMD=()
  for a in "${CMD[@]}"; do [[ "$a" == "--nvtx" ]] || FALLBACK_CMD+=("$a"); done
  "${FALLBACK_CMD[@]}" --profile
  echo "torch profiler trace: see <run out_dir>/profile/trace.json (chrome://tracing or Perfetto)"
fi
