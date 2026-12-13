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
export HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

case "$1" in
    dispatch)
        until [[ -f queue/train_a24_dispatch.exit && ! -f queue/train_a24_dispatch.running ]]; do
            sleep 5
        done
        [[ ! -f queue/timing_a68.exit && ! -f queue/timing_a68.running ]] || exit 0
        indices=$(cpu -m swarm.ours_a68)
        [[ -n "$indices" ]]
        mapfile -t checkpoints <<< "$indices"
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" timing_a68 \
            bash "$root/queue/timing_a68.sh" hold "${checkpoints[@]}" >/dev/null 2>&1 </dev/null &
        until [[ -f queue/timing_a68.exit && ! -f queue/timing_a68.running ]]; do
            sleep 5
        done
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a19_report
        exit "$(cat queue/timing_a68.exit)"
        ;;
    hold)
        shift
        repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
        [[ -n "$repo" ]]
        MAX_TRIES=1 GPU_RUN_MEMCMD="bash '$root/queue/wait_gpu_a69.sh'" \
            bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
            timeout -k 15s 1784s bash "$root/queue/timing_a68.sh" session "$@"
        ;;
    session)
        shift
        status=0
        for checkpoint in "$@"; do
            "$python" -u -m swarm.ours_a68 "$checkpoint" || status=$?
        done
        exit "$status"
        ;;
esac
