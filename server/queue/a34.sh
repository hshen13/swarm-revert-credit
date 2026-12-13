#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code:$root/code/tests" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_DISABLE_XET=1
python="$root/code/.venv/bin/python"
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

phase=$1
index=$2
link=$3
[[ ! -e queue/DRIVER_STOP && ! -e queue/a34.done && -s queue/a33_x4.done ]]
[[ -s results/preflight/qwen35_9b.json && -s results/a34/bridge_references.json ]]
jq -e '.estimated_total_seconds < .cap_seconds' plan/a34_gpu_budget.json >/dev/null
registration=amend/AMENDMENT_34_cone_onewave_audit.md
[[ -s "$registration.REGISTERED_AT" ]]
read -r expected _ < "$registration.sha256"
printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
(cd results/a34 && sha256sum -c sample.json.sha256)
mapfile -t arms < <(cpu -c 'from swarm.ours_a34 import ARMS; print(*ARMS, sep="\n")')
case "$phase" in
    train|full|wave1) label=${arms[index-1]} ;;
    rerun|score|gradient) label=audit ;;
    *) exit 2 ;;
esac

launch_link() {
    local next_phase=$1 next_index=$2 next_link=$3 next_label=audit
    [[ ! -e queue/DRIVER_STOP ]] || return 0
    if (( next_index <= ${#arms[@]} )); then next_label=${arms[next_index-1]}; fi
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a34_${next_label}_${next_phase}_link$next_link" \
        bash "$root/queue/a34.sh" "$next_phase" "$next_index" "$next_link" > /dev/null 2>&1 < /dev/null &
}

report() {
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a34_report
}

readout_progress() {
    find "$evaluation" -name 'musique_*.json' | wc -l
}

limit=$(cpu -m swarm.ours_a34 budget "$label" "$phase")
if [[ $phase == train ]] && (( limit <= 30 )); then
    (( $(cpu -m swarm.ours_a34 update "$label") > 0 )) || exit 125
    launch_link full "$index" 1
    exit 0
fi
(( limit > 30 )) || exit 125
(( limit <= 7160 )) || limit=7160
mkdir -p "$TMPDIR"
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
cpu -m unittest test_ours_a34 test_ours_a25_train test_ours_a25_replay
case "$phase" in
    train)
        before=$(cpu -m swarm.ours_a34 update "$label")
        args=(swarm.ours_a34 train "$label")
        export SWARM_A22_LINK_SECONDS=$((limit - 25))
        ;;
    full|wave1)
        evaluation="results/a34/evaluation/$label/$phase"
        mkdir -p "$evaluation"
        before=$(readout_progress)
        args=(swarm.ours_a34 evaluate "$label" "$phase")
        ;;
    rerun)
        before=$(cpu -m swarm.ours_a34_audit progress)
        args=(swarm.ours_a34_audit rerun)
        ;;
    score|gradient) args=(swarm.ours_a34_audit "$phase") ;;
esac

status=0
bash "$root/queue/wait_gpu_a69.sh" 'A34' >/dev/null
[[ ! -e queue/DRIVER_STOP ]] || exit 0
MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${limit}s" "$python" -u -B -m "${args[@]}" || status=$?
[[ ! -e queue/DRIVER_STOP ]] || exit "$status"
(( status == 0 || status == 124 )) || exit "$status"

case "$phase" in
    train)
        after=$(cpu -m swarm.ours_a34 update "$label")
        remaining=$(cpu -m swarm.ours_a34 budget "$label" train)
        if (( remaining <= 30 && after > 0 )); then
            launch_link full "$index" 1
        elif (( after > before )); then
            launch_link train "$index" "$((link + 1))"
        else
            printf 'Training link saved no update for %s\n' "$label" >&2
            exit 1
        fi
        ;;
    full|wave1)
        if [[ -s "$evaluation/dev50/a25_summary.json" && -s "$evaluation/H300/a25_summary.json" ]]; then
            if [[ $phase == full ]]; then
                launch_link wave1 "$index" 1
            else
                report
                if (( index < ${#arms[@]} )); then
                    launch_link train "$((index + 1))" 1
                else
                    launch_link rerun "$((index + 1))" 1
                fi
            fi
        else
            (( status == 124 && $(readout_progress) > before )) || exit 1
            launch_link "$phase" "$index" "$((link + 1))"
        fi
        ;;
    rerun)
        if (( status == 0 )); then
            launch_link score "$index" 1
        else
            (( $(cpu -m swarm.ours_a34_audit progress) > before )) || exit 1
            launch_link rerun "$index" "$((link + 1))"
        fi
        ;;
    score)
        [[ -s results/a34/audit/scores.json ]] || exit 1
        launch_link gradient "$index" 1
        ;;
    gradient)
        [[ -s results/a34/audit/summary.json ]] || exit 1
        report
        date -u +%FT%TZ > queue/a34.done
        if [[ ! -e queue/DRIVER_STOP ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a31_a32_H2_link1 \
                bash "$root/queue/a31.sh" H2 1 a32 > /dev/null 2>&1 < /dev/null &
        fi
        ;;
esac
exit "$status"
