#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_DISABLE_XET=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
measurement=$1
case "$measurement" in
    A)
        seconds=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a21_run A-remaining)
        (( seconds > 0 )) || exit 125
        ;;
    B-fit|B-test)
        seconds=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a21_run B-remaining)
        (( seconds > 0 )) || exit 125
        (( seconds <= 7180 )) || seconds=7180
        ;;
    C) seconds=1780 ;;
    *) exit 2 ;;
esac
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${seconds}s" "$python" -u -m swarm.ours_a21_run "$measurement"
