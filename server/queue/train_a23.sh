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
    status=0
    cells=(K1 K2 D)
    if [[ $# == 3 ]]; then cells=("$2"); fi
    for cell in "${cells[@]}"; do
        name="a23_${cell}_link${3:-1}"
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/train_a23.sh" run "$cell" >/dev/null 2>&1 </dev/null &
        fi
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 3
        done
        rc=$(cat "queue/$name.exit")
        if (( rc != 0 )); then status=$rc; fi
    done
    if [[ -f results/a23/K1.json || -f results/a23/K2.json || -d results/a23/D ]]; then
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a13_report || status=$?
    fi
    exit "$status"
fi

[[ $1 == run ]]
cell=$2
seconds=$(cpu -m swarm.ours_a23 remaining "$cell")
(( seconds > 0 )) || exit 125
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${seconds}s" "$python" -u -m swarm.ours_a23 run "$cell"
