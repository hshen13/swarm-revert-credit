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
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

refresh_reports() {
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report &&
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a19_report
}

if [[ $1 == dispatch ]]; then
    status=0
    arms=(S BL-MAGRPO-8)
    if [[ $# == 3 ]]; then
        arms=("$2")
    fi
    for arm in "${arms[@]}"; do
        link=${3:-0}
        while ! cpu -m swarm.ours_a22 completed "$arm"; do
            remaining=$(cpu -m swarm.ours_a22 remaining "$arm")
            (( remaining > 30 )) || break
            link=$((link + 1))
            name="train_a22_qwen35_9b_${arm}_link$link"
            dest="$root/results/train_a22/qwen35_9b/$arm"
            progress() {
                if [[ -d "$dest" ]]; then find "$dest" -type f -name '*.json' -printf '%P\n' | sort; fi
            }
            before=$(progress)
            if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
                setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                    bash "$root/queue/train_a22.sh" train "$arm" >/dev/null 2>&1 </dev/null &
            fi
            until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
                sleep 5
            done
            rc=$(cat "queue/$name.exit")
            if (( rc != 0 && rc != 124 )); then
                status=$rc
                break
            fi
            if [[ $(progress) == "$before" ]] && ! cpu -m swarm.ours_a22 completed "$arm"; then
                echo "$name made no durable progress"
                status=1
                break
            fi
        done
        refresh_reports || status=$?
    done
    exit "$status"
fi

[[ $1 == train ]]
arm=$2
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
remaining=$(cpu -m swarm.ours_a22 remaining "$arm")
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A22_LINK_SECONDS=$remaining
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_a22 cell "$arm"
