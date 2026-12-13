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

index=$1
phase=$2
link=$3
[[ $phase == train || $phase == eval ]]
registration=amend/AMENDMENT_33_experiment_volume.md
[[ ! -e queue/DRIVER_STOP && ! -e queue/a33_x2.done && -s queue/a33_x1.done ]]
[[ -s results/a31/a32/H1/summary.json && -s results/a27/fit/qwen38/summary.json ]]
[[ -s "$registration.REGISTERED_AT" && -s results/preflight/qwen35_9b.json ]]
read -r expected _ < "$registration.sha256"
printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
mapfile -t labels < <(jq -r '.variants | keys_unsorted[]' results/a33/X2/plan.json)
(( index >= 1 && index <= ${#labels[@]} ))
for (( prior=1; prior<index; prior++ )); do
    [[ -s results/a33/X2/evaluation/${labels[prior-1]}/H300/a25_summary.json ]]
done
label=${labels[index-1]}

launch_link() {
    local next_label=${labels[$1-1]}
    [[ ! -e queue/DRIVER_STOP ]] || return 0
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a33_x2_${next_label}_${2}_link$3" \
        bash "$root/queue/a33_x2.sh" "$1" "$2" "$3" > /dev/null 2>&1 < /dev/null &
}

remaining=$(cpu -m swarm.ours_a33 x2-budget "$label" "$phase")
if [[ $phase == train ]] && (( remaining <= 30 )); then
    (( $(cpu -m swarm.ours_a33 x2-update "$label") > 0 )) || exit 125
    launch_link "$index" eval 1
    exit 0
fi
(( remaining > 30 )) || exit 125
(( remaining <= 7160 )) || remaining=7160
mkdir -p "$TMPDIR"
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
export SWARM_A22_LINK_SECONDS=$remaining SWARM_A24_LINK_SECONDS=$remaining
before=$(cpu -m swarm.ours_a33 x2-update "$label")
status=0
MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -B -m swarm.ours_a33 "x2-$phase" "$label" || status=$?
[[ ! -e queue/DRIVER_STOP ]] || exit "$status"
(( status == 0 || status == 124 )) || exit "$status"

if [[ $phase == train ]]; then
    after=$(cpu -m swarm.ours_a33 x2-update "$label")
    remaining=$(cpu -m swarm.ours_a33 x2-budget "$label" train)
    if (( remaining <= 30 && after > 0 )); then
        launch_link "$index" eval 1
    elif (( after > before )); then
        launch_link "$index" train "$((link + 1))"
    else
        echo "Training link saved no update for $label" >&2
        exit 1
    fi
elif [[ -s results/a33/X2/evaluation/$label/dev50/a25_summary.json &&
        -s results/a33/X2/evaluation/$label/H300/a25_summary.json ]]; then
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a33_report X2
    if (( index == ${#labels[@]} )); then
        date -u +%FT%TZ > queue/a33_x2.done
        if [[ ! -e queue/DRIVER_STOP ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a33_x3_S_train_link1 \
                bash "$root/queue/a33_x3.sh" train 1 1 > /dev/null 2>&1 < /dev/null &
        fi
    else
        launch_link "$((index + 1))" train 1
    fi
else
    exit 1
fi
exit "$status"
