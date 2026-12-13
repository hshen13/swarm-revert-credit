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
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

mode=$1
link=$2
resume_h1=$3
case "$mode" in
    session)
        max=7
        if (( link == 1 )); then max=4; fi
        for (( index=1; index<=max; index++ )); do
            [[ ! -e queue/DRIVER_STOP ]] || exit 75
            "$python" -u -B -m swarm.ours_a33 x1 "$index"
        done
        exit 0
        ;;
    hold) ;;
    *) exit 2 ;;
esac

registration=amend/AMENDMENT_33_experiment_volume.md
[[ ! -e queue/DRIVER_STOP && -e queue/a31_a33_boundary.stop && ! -e queue/a33_x1.done ]]
[[ -s "$registration.REGISTERED_AT" && -s results/a33/X1/plan.json && -s results/preflight/qwen35_9b.json ]]
read -r expected _ < "$registration.sha256"
printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
mkdir -p "$TMPDIR"

remaining() {
    cpu - <<'PY'
from swarm.ours_a33 import OUT
from swarm.ours_v3 import read
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds

cap = read(OUT / "X1/plan.json")["hold_cap_seconds"]
used = sum(int((end - start).total_seconds()) + 1 for _, start, end in
           gpu_holds(ROOT / "logs", "a33_x1_link*.log"))
print(max(0, cap - used - 16))
PY
}

limit=$(remaining)
(( limit > 0 )) || exit 125
(( limit <= 7160 )) || limit=7160
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
status=0
MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${limit}s" bash "$root/queue/a33_x1.sh" session "$link" "$resume_h1" || status=$?

if [[ -n $(find results/a33/X1 -name a25_summary.json -print -quit) ]]; then
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a33_report
fi
[[ ! -e queue/DRIVER_STOP ]] || exit "$status"
if (( status != 0 && status != 124 )); then exit "$status"; fi

left=$(remaining)
if (( (link > 1 && status == 0) || left <= 0 )); then
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$([[ $status == 0 ]] && printf complete || printf cap-reached)" > queue/a33_x1.done
    mv queue/a31_a33_boundary.stop queue/a31_a33_boundary.released
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a31_a32_H1_link$resume_h1" \
        bash "$root/queue/a31.sh" H1 "$resume_h1" a32 > /dev/null 2>&1 < /dev/null &
else
    next=$((link + 1))
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a33_x1_link$next" \
        bash "$root/queue/a33_x1.sh" hold "$next" "$resume_h1" > /dev/null 2>&1 < /dev/null &
fi
exit "$status"
