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

if [[ $1 == dispatch ]]; then
    shift
    status=0
    for arm in "$@"; do
        link=0
        dest="results/train_a24/qwen35_9b/$arm"
        progress() {
            if [[ -d "$dest" ]]; then find "$dest" -type f -name '*.json' -printf '%P\n' | sort; fi
        }
        while ! cpu -m swarm.ours_a24 completed "$arm"; do
            remaining=$(cpu -m swarm.ours_a24 remaining "$arm")
            (( remaining > 30 )) || break
            link=$((link + 1))
            name="train_a24_qwen35_9b_${arm}_link$link"
            if [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then continue; fi
            before=$(progress)
            if [[ ! -f "queue/$name.running" ]]; then
                setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                    bash "$root/queue/train_a24.sh" train "$arm" >/dev/null 2>&1 </dev/null &
            fi
            until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
                sleep 5
            done
            rc=$(cat "queue/$name.exit")
            if (( rc != 0 && rc != 124 )); then
                status=$rc
                break
            fi
            if [[ $(progress) == "$before" ]] && ! cpu -m swarm.ours_a24 completed "$arm"; then
                echo "$name made no durable progress"
                status=1
                break
            fi
        done
        printf '%s\n' "$(date -u +%FT%TZ) $arm chain closed" > "queue/train_a24_${arm}.done"
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report || status=$?
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a19_report || status=$?
    done
    exit "$status"
fi

[[ $1 == train ]]
arm=$2
# The old dispatcher advanced after ATGRPO's successful workload hit a shell error.
# Its queued LEAD link defers at cell entry, then this handoff restores A24 order.
if [[ $arm == BL-1GRPO && -f queue/train_a24_BL-ATGRPO-8.link1-shell-error &&
      ! -f queue/train_a24_BL-ATGRPO-8.done ]]; then
    [[ $(cat queue/train_a24_qwen35_9b_BL-LEAD-8_link1.exit) == 75 ]]
    mv queue/train_a24_BL-LEAD-8.done queue/train_a24_BL-LEAD-8.link1-deferred
    if ! bash "$0" dispatch BL-ATGRPO-8 BL-LEAD-8; then
        echo "A24 ATGRPO/LEAD recovery dispatcher returned an error" >&2
    fi
    [[ -f queue/train_a24_BL-ATGRPO-8.done && -f queue/train_a24_BL-LEAD-8.done ]]
fi
# The active dispatcher was started before A67 and skips COSAC in its arm list.
# Run its detached GPU links after MAPPO closes, before C3 can request a ticket.
if [[ $arm == BL-C3-8 && ! -f queue/train_a24_BL-COSAC.done ]]; then
    [[ -f queue/train_a24_BL-MAPPO.done ]]
    if ! bash "$0" dispatch BL-COSAC; then
        echo "BL-COSAC dispatcher returned an error"
    fi
    [[ -f queue/train_a24_BL-COSAC.done ]]
fi
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
remaining=$(cpu -m swarm.ours_a24 remaining "$arm")
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A24_LINK_SECONDS=$remaining
HF_HUB_OFFLINE=1 MAX_TRIES=1 GPU_RUN_MEMCMD="bash '$root/queue/wait_gpu_a69.sh'" \
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_a24 cell "$arm"
