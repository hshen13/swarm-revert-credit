#!/usr/bin/env bash
set -euo pipefail
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" OPENBLAS_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
base=$1
shift
# The in-flight Amendment 12 dispatcher may still reach this wrapper after A6.
if [[ "$base" == gemma4_12b && -f amend/AMENDMENT_13_relay_direction.md &&
      ${SWARM_A12_RUN:-train_a12} != train_a13 ]]; then
    exit 0
fi
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
[[ -n "$repo" ]]
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s 1500s "$python" -u -m swarm.ours_a42 "$base" "$@"
