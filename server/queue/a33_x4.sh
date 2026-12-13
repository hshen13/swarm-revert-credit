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

phase=$1
index=$2
link=$3
[[ $phase == train || $phase == eval ]]
[[ ! -e queue/DRIVER_STOP && ! -e queue/a33_x4.done && -s queue/a33_x3.done ]]
[[ -s results/preflight/qwen38.json && -s results/a33/X4/plan.json ]]
jq -e '.projected_updates_within_cap >= 4' results/a33/X4/plan.json >/dev/null
registration=amend/AMENDMENT_33_experiment_volume.md
[[ -s "$registration.REGISTERED_AT" ]]
read -r expected _ < "$registration.sha256"
printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
mapfile -t arms < <(cpu -c 'from swarm.ours_a33 import X4_ARMS; print(*X4_ARMS, sep="\n")')
mapfile -t evaluations < <(jq -r '.evaluation_order[]' results/a33/X4/plan.json)
labels=("${evaluations[@]}")
if [[ $phase == train ]]; then labels=("${arms[@]}"); fi
(( index >= 1 && index <= ${#labels[@]} ))
label=${labels[index-1]}

launch_link() {
    local next_phase=$1 next_index=$2 next_link=$3 next_label
    [[ ! -e queue/DRIVER_STOP ]] || return 0
    if [[ $next_phase == train ]]; then next_label=${arms[next_index-1]}; else next_label=${evaluations[next_index-1]}; fi
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a33_x4_${next_label}_${next_phase}_link$next_link" \
        bash "$root/queue/a33_x4.sh" "$next_phase" "$next_index" "$next_link" > /dev/null 2>&1 < /dev/null &
}

next_training_arm() {
    if (( index < ${#arms[@]} )); then
        launch_link train "$((index + 1))" 1
    else
        launch_link eval 1 1
    fi
}

ccpo_credit_progress() {
    local folder="results/a33/X4/training/BL-CCPO/update_$1" count
    if [[ -s "$folder/rollout.json" ]]; then
        count=$(find "$folder" -type f \( -path "$folder/ablations/*.json" -o -name advantages.json \) | wc -l)
        printf '2%03d\n' "$count"
    elif [[ -d "$folder/batches" ]]; then
        count=$(find "$folder/batches" -type f -name '*.json' | wc -l)
        printf '1%03d\n' "$count"
    else
        printf '0\n'
    fi
}

limit=$(cpu -m swarm.ours_a33 x4-budget "$label" "$phase")
if [[ $phase == train ]] && (( limit <= 30 )); then
    (( $(cpu -m swarm.ours_a33 x4-update "$label") > 0 )) || exit 125
    next_training_arm
    exit 0
fi
(( limit > 30 )) || exit 125
(( limit <= 7160 )) || limit=7160
mkdir -p "$TMPDIR"
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen38 --value-only)
[[ -n "$repo" ]]
arguments=()
if [[ $phase == train ]]; then
    before=$(cpu -m swarm.ours_a33 x4-update "$label")
    if [[ $label == BL-CCPO ]]; then
        credit_before=$(ccpo_credit_progress "$((before + 1))")
    fi
    arguments+=("$((limit - 25))")
else
    evaluation="results/a33/X4/evaluation/$label"
    before=$(find "${evaluation%/*}" -path "$evaluation/*" -name 'musique_*.json' 2>/dev/null | wc -l) || before=0
fi

status=0
bash "$root/queue/wait_gpu_a69.sh" 'A33 X4' >/dev/null
[[ ! -e queue/DRIVER_STOP ]] || exit 0
MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${limit}s" "$python" -u -B -m swarm.ours_a33 "x4-$phase" "$label" "${arguments[@]}" || status=$?
[[ ! -e queue/DRIVER_STOP ]] || exit "$status"
(( status == 0 || status == 124 )) || exit "$status"
if [[ $phase == train ]]; then
    after=$(cpu -m swarm.ours_a33 x4-update "$label")
    remaining=$(cpu -m swarm.ours_a33 x4-budget "$label" train)
    if (( remaining <= 30 && after > 0 )); then
        next_training_arm
    elif (( after > before )); then
        launch_link train "$index" "$((link + 1))"
    elif [[ $label == BL-CCPO && $status == 124 ]] && (( remaining > 30 )) &&
        (( $(ccpo_credit_progress "$((before + 1))") > credit_before )); then
        launch_link train "$index" "$((link + 1))"
    else
        printf 'Training link saved no update for %s\n' "$label" >&2
        exit 1
    fi
elif [[ -s "$evaluation/dev50/a25_summary.json" && -s "$evaluation/H300/a25_summary.json" && $status == 0 ]]; then
    if (( index < ${#evaluations[@]} )); then
        launch_link eval "$((index + 1))" 1
    else
        CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a33_grid_report X4
        date -u +%FT%TZ > queue/a33_x4.done
        if [[ -x queue/a34.sh && -s results/a34/sample.json.sha256 ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a34_F-CS_train_link1 \
                bash "$root/queue/a34.sh" train 1 1 > /dev/null 2>&1 < /dev/null &
        fi
    fi
else
    after=$(find "$evaluation" -name 'musique_*.json' | wc -l)
    (( status == 124 && after > before )) || exit 1
    launch_link eval "$index" "$((link + 1))"
fi
exit "$status"
