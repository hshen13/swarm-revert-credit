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
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_DISABLE_XET=1
python="$root/code/.venv/bin/python"

ready() {
    [[ ! -e queue/DRIVER_STOP ]] || return 1
    local marker pid
    for marker in /workspace/repro_similar/queue/*.running; do
        [[ -f "$marker" ]] || continue
        read -r pid < "$marker" || continue
        if [[ "$pid" =~ ^[0-9]+$ && -d "/proc/$pid" ]]; then
            return 1
        fi
    done
    for marker in /workspace/arr_shared/gpu_queue/*; do
        pid=${marker##*_}
        if [[ "$pid" =~ ^[0-9]+$ && -d "/proc/$pid" ]]; then
            return 1
        fi
    done
    (flock -sn 9) 9</workspace/arr_shared/gpu.lock
}

case "$1" in
    ready)
        ready
        ;;
    hold)
        ready || exit 75
        (cd amend && sha256sum -c AMENDMENT_26_expected_consequence_credit.md.sha256)
        [[ -s amend/AMENDMENT_26_expected_consequence_credit.md.REGISTERED_AT ]]
        repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
        [[ -n "$repo" ]]
        ready || exit 75
        MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
            timeout -k 15s 7160s bash "$root/queue/a26_e5a.sh" session
        ;;
    session)
        mkdir -p "$TMPDIR"
        for step in {1..8}; do
            "$python" -u -B -m swarm.ours_a26 "$step"
        done
        ;;
    *)
        exit 2
        ;;
esac
