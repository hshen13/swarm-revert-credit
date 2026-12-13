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
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

arm=$1
[[ $(cat queue/a25_e3.exit) == 0 ]]
case "$arm" in
    F-GS) ;;
    S-s2) [[ -f queue/a25_e4_F-GS.done ]] ;;
    F-RU) [[ -f queue/a25_e4_S-s2.done ]] ;;
    F-GU) [[ -f queue/a25_e4_F-RU.done ]] ;;
    *) exit 2 ;;
esac

remaining=$(cpu -m swarm.ours_a25_train remaining "$arm")
(( remaining > 30 )) || exit 125
(( remaining <= 7180 )) || remaining=7180
export SWARM_A22_LINK_SECONDS=$remaining
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
status=0
MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -B -m swarm.ours_a25_train cell "$arm" || status=$?
remaining=$(cpu -m swarm.ours_a25_train remaining "$arm")
if cpu -m swarm.ours_a25_train completed "$arm"; then
    printf 'completed\n' > "queue/a25_e4_$arm.done"
elif (( remaining <= 30 )); then
    printf 'cap reached\n' > "queue/a25_e4_$arm.done"
fi
CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a25_report
exit "$status"
