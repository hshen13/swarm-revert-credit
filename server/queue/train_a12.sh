#!/usr/bin/env bash
set -euo pipefail
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"

action=$1 base=$2
shift 2
if [[ "$base" == gemma4_12b && -f amend/AMENDMENT_13_relay_direction.md ]]; then
    exit 0
fi
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
[[ -n "$repo" ]]
remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a12 remaining "$base")
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A12_LINK_SECONDS=$remaining VLLM_WORKER_MULTIPROC_METHOD=spawn
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_a12 "$action" "$base" "$@"
