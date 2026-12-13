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
base=qwen35_9b
arm=$2
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

if [[ $1 == dispatch ]]; then
    if [[ $# -ge 3 ]]; then
        until [[ -f "queue/$3.exit" && ! -f "queue/$3.running" ]]; do
            sleep 5
        done
    fi
    link=0
    rc=0
    saved_progress() {
        local folder="results/train_a19/$base/$arm"
        if [[ -d "$folder" ]]; then
            find "$folder" -type f -name '*.json' -printf '%P\n' | sort
        fi
    }
    while ! cpu -m swarm.ours_a19_train completed "$arm"; do
        remaining=$(cpu -m swarm.ours_a19_train remaining "$arm")
        (( remaining > 30 )) || break
        link=$((link + 1))
        name="train_a19_${base}_${arm}_link$link"
        before=$(saved_progress)
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/train_a19.sh" train "$arm" >/dev/null 2>&1 </dev/null &
        fi
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 5
        done
        rc=$(cat "queue/$name.exit")
        if (( rc != 0 && rc != 124 )); then
            break
        fi
        if [[ $(saved_progress) == "$before" ]] && ! cpu -m swarm.ours_a19_train completed "$arm"; then
            echo "$name made no durable progress"
            rc=1
            break
        fi
    done
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a19_report
    exit "$rc"
fi

# A59 arrived after MAGRPO took the lock. The already-staged dispatchers
# can reach this entry point only after MAGRPO exits. Hold their tickets for L.
if [[ $arm != BL-MAGRPO ]]; then
    until [[ -f queue/train_a20_dispatch.exit && ! -f queue/train_a20_dispatch.running ]]; do
        sleep 5
    done
fi
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
[[ -n "$repo" ]]
remaining=$(cpu -m swarm.ours_a19_train remaining "$arm")
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A19_LINK_SECONDS=$remaining
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_a19_train cell "$arm"
