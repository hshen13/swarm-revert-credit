#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn SWARM_A12_RUN=train_a15
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
base=qwen35_9b
action=$1
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

if [[ "$action" == dispatch ]]; then
    [[ -s "results/train_a15/$base/oa_update4_cpu.json" ]]
    run_link() {
        local name=$1 phase=$2
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/train_a15.sh" "$phase" >/dev/null 2>&1 </dev/null &
        fi
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 5
        done
        return "$(cat "queue/$name.exit")"
    }
    run_link "train_a15_${base}_d0" d0
    link=0
    saved_progress() {
        local folder="results/train_a15/$base/P"
        if [[ -d "$folder" ]]; then
            find "$folder" -type f \( -name rollout.json -o -name summary.json -o -path '*/batches/*.json' \) \
                -printf '%P\n' | sort
        fi
    }
    while ! cpu -m swarm.ours_a12 completed "$base" P 8; do
        remaining=$(cpu -m swarm.ours_a15 remaining)
        (( remaining > 30 )) || break
        link=$((link + 1))
        name="train_a15_${base}_P_link$link"
        before=$(saved_progress)
        durable_exit="queue/$name.exit"
        if [[ -f "$durable_exit" && ! -f "queue/$name.running" ]]; then
            continue
        fi
        rc=0
        run_link "$name" train || rc=$?
        (( rc == 0 || rc == 124 )) || exit "$rc"
        after=$(saved_progress)
        if [[ "$after" == "$before" ]] && ! cpu -m swarm.ours_a12 completed "$base" P 8; then
            remaining=$(cpu -m swarm.ours_a15 remaining)
            (( remaining > 30 )) || break
            echo "$name made no durable progress with $remaining GPU-lock seconds remaining"
            exit 1
        fi
    done
    cpu -m swarm.ours_a13_report
    next=$(cat queue/varcomp_after_a15)
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" varcomp_after_a15_dispatch \
        bash "$root/queue/varcomp.sh" "$next" dispatch after-a15 >/dev/null 2>&1 </dev/null &
    exit 0
fi

repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
[[ -n "$repo" ]]
remaining=$(cpu -m swarm.ours_a15 remaining)
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A12_LINK_SECONDS=$remaining
command=("$python" -u -m swarm.ours_a15 d0)
if [[ "$action" == train ]]; then
    command=("$python" -u -m swarm.ours_a12 cell "$base" P 8)
fi
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "${command[@]}"
