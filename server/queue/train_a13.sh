#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" OPENBLAS_NUM_THREADS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn SWARM_A12_RUN=train_a13
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
action=$1
shift

if [[ "$action" == after-a6 ]]; then
    # The active after-Qwen dispatcher still owns the pilot and A6 handoff.
    until [[ -f queue/smoke_v4pp_a6_dispatch.exit && ! -f queue/smoke_v4pp_a6_dispatch.running ]]; do
        sleep 5
    done
    [[ $(cat queue/smoke_v4pp_a6_dispatch.exit) == 0 ]]
    name=train_a13_qwen35_9b_d0
    if [[ ${1:-} == recover ]]; then
        # The running waiter holds the old script inode. Retry only its
        # malformed invocation, which exits before taking a GPU ticket.
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 5
        done
        [[ $(cat "queue/$name.exit") == 127 ]] || exit 0
        rg -q -F "launch $name: + " "logs/$name.log"
    elif [[ -f "queue/$name.exit" || -f "queue/$name.running" ]]; then
        exit 0
    fi
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
        bash "$root/queue/train_a13.sh" d0 qwen35_9b >/dev/null 2>&1 </dev/null &
    exit 0
fi

base=$1
shift
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
[[ -n "$repo" ]]
remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a13 remaining "$base")
(( remaining > 0 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A12_LINK_SECONDS=$remaining
if [[ "$action" == d0 ]]; then
    module=swarm.ours_a13
else
    module=swarm.ours_a12
fi
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m "$module" "$action" "$base" "$@"
