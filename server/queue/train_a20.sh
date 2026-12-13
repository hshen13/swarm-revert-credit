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
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

if [[ $1 == dispatch ]]; then
    if [[ $# -ge 2 ]]; then
        until [[ -f "queue/$2.exit" && ! -f "queue/$2.running" ]]; do
            sleep 5
        done
    fi
    link=0
    rc=0
    saved_progress() {
        local folder=results/train_a20/qwen35_9b/L
        if [[ -d "$folder" ]]; then
            find "$folder" -type f -name '*.json' -printf '%P\n' | sort
        fi
    }
    while ! cpu -m swarm.ours_a20 completed; do
        remaining=$(cpu -m swarm.ours_a20 remaining)
        (( remaining > 30 )) || break
        link=$((link + 1))
        name="train_a20_qwen35_9b_L_link$link"
        before=$(saved_progress)
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/train_a20.sh" train >/dev/null 2>&1 </dev/null &
        fi
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 5
        done
        rc=$(cat "queue/$name.exit")
        (( rc == 0 || rc == 124 )) || break
        if [[ $(saved_progress) == "$before" ]] && ! cpu -m swarm.ours_a20 completed; then
            rc=1
            echo "$name made no durable progress"
            break
        fi
    done
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report
    exit "$rc"
fi

repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
remaining=$(cpu -m swarm.ours_a20 remaining)
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A20_LINK_SECONDS=$remaining
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_a20 cell
