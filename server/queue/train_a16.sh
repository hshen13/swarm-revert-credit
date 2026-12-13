#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn SWARM_A12_RUN=train_a16
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
base=qwen35_9b
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

if [[ $1 == dispatch ]]; then
    [[ -s "results/train_a16/$base/p_cpu.json" ]]
    link=0
    saved_progress() {
        local folder="results/train_a16/$base/B"
        if [[ -d "$folder" ]]; then
            find "$folder" -type f \( -name rollout.json -o -name summary.json -o -name timing.json \
                -o -path '*/batches/*.json' -o -path '*/branches/*.json' -o -name 'musique_*.json' \) \
                -printf '%P\n' | sort
        fi
    }
    while ! cpu -m swarm.ours_a12 completed "$base" B 8; do
        remaining=$(cpu -m swarm.ours_a16 remaining)
        (( remaining > 30 )) || break
        link=$((link + 1))
        name="train_a16_${base}_B_link$link"
        before=$(saved_progress)
        if [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            continue
        fi
        if [[ ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/train_a16.sh" train >/dev/null 2>&1 </dev/null &
        fi
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 5
        done
        rc=$(cat "queue/$name.exit")
        if (( rc != 0 && rc != 124 )); then
            CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report
            exit "$rc"
        fi
        if [[ $(saved_progress) == "$before" ]] && ! cpu -m swarm.ours_a12 completed "$base" B 8; then
            remaining=$(cpu -m swarm.ours_a16 remaining)
            (( remaining > 30 )) || break
            echo "$name made no durable progress with $remaining GPU-lock seconds remaining"
            exit 1
        fi
    done
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report
    next=$(cat queue/varcomp_after_a15)
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" varcomp_after_a16_dispatch \
        bash "$root/queue/varcomp.sh" "$next" dispatch after-a16 >/dev/null 2>&1 </dev/null &
    exit 0
fi

repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
[[ -n "$repo" ]]
remaining=$(cpu -m swarm.ours_a16 remaining)
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A12_LINK_SECONDS=$remaining
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_a12 cell "$base" B 8
