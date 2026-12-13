#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

mode=$1
part=$2
case "$part" in
    E1) limit=7160 ;;
    E2) limit=3560 ;;
    E3) limit=7160 ;;
    *) exit 2 ;;
esac

case "$mode" in
    hold)
        [[ -f results/a25/E0_deletion_audit.json ]]
        if [[ $part == E2 ]]; then
            [[ $(cat queue/a25_e1.exit) == 0 ]]
        elif [[ $part == E3 ]]; then
            [[ $(cat queue/a25_e2.exit) == 0 && -f results/a25/E3/sample.json ]]
        fi
        repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
        [[ -n "$repo" ]]
        status=0
        MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
            timeout -k 15s "${limit}s" bash "$root/queue/a25_eval.sh" session "$part" || status=$?
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a25_report
        exit "$status"
        ;;
    session)
        if [[ $part == E3 ]]; then
            exec "$python" -u -B -m swarm.ours_a25_replay run
        fi
        count=9
        if [[ $part == E2 ]]; then count=4; fi
        for (( index=1; index<=count; index++ )); do
            "$python" -u -B -m swarm.ours_a25_eval "$part" "$index"
        done
        ;;
    *) exit 2 ;;
esac
