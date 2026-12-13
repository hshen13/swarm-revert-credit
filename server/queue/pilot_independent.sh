#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp"
mkdir -p "$TMPDIR"

model=$1
phase=$2
shift 2

# A23 takes the next GPU turn after the pilot hold that was active at registration.
# A pilot continuation can already have been spawned when the current hold ends.
# Let the active pilot finish its hold before the 07c recovery takes priority.
for v2_job in queue/smoke_v2_qwen35_9b_musique_n1.running queue/smoke_v2_dispatch.running queue/matched_07c_resume_dispatch.running; do
    while [[ -s "$v2_job" ]] && kill -0 "$(cat "$v2_job")" 2>/dev/null; do
        sleep 5
    done
done
# A33 gives Amendment 10 the next turn after 07c. The detached pilot
# continuation can wait here without taking a GPU ticket.
while [[ -f plan/credit_v3_pending && ! -f results/credit_v3/gpu_complete.json ]]; do
    sleep 5
done
# A36 gives I8 Stage A, B, and Qwen Stage C priority after pilot part 19.
if [[ "$model" != qwen35_9b || "$phase" != seed || ${1:-1} -gt 19 ]]; then
    while [[ -f plan/smoke_v4.json && ! -f results/train_v4/qwen35_9b/dispatch_complete.json ]]; do
        sleep 5
    done
fi
# A43 puts A6 and Amendment 13 immediately after Qwen pilot part 20.
if [[ -f amend/AMENDMENT_12_training_steps.md ]] &&
   { [[ "$model" != qwen35_9b || "$phase" != seed ]] || (( ${1:-1} > 20 )); }; then
    next_stage=results/train_a12/gemma4_12b/dispatch_complete.json
    if [[ -f amend/AMENDMENT_13_relay_direction.md ]]; then
        next_stage=results/train_a13/gemma4_12b/dispatch_complete.json
    fi
    while [[ ! -f "$next_stage" ]]; do
        sleep 5
    done
fi
if [[ "$phase" == finalize ]]; then
    "$root/code/.venv/bin/python" -B -m swarm.pilot_report
    bash "$root/queue/varcomp.sh" 1 dispatch
    exit 0
fi

repo=$("$root/code/.venv/bin/python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
remaining=$("$root/code/.venv/bin/python" -B -c '
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds
used = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in gpu_holds(ROOT / "logs", "pilot_*.log"))
print(max(0, 40 * 3600 - used - 16))
')
limit=7180
(( remaining > 0 )) || exit 1
if (( remaining < limit )); then
    limit=$remaining
fi

launch_next() {
    local name=$1
    shift
    if [[ ! -f "$root/queue/$name.exit" && ! -f "$root/queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/pilot_independent.sh" "$@" >/dev/null 2>&1 </dev/null &
    fi
}

next_model=
case "$model" in
    qwen35_9b) next_model=gemma4_12b ;;
    gemma4_12b) next_model=gemma4_26b ;;
    gemma4_26b) next_model=qwen38 ;;
    qwen38) next_model=gemma4_31b ;;
esac

next_seed() {
    if [[ -n "$next_model" ]]; then
        launch_next "pilot_seed_$next_model" "$next_model" seed
    fi
}

finish_model() {
    case "$model" in
        qwen35_9b|gemma4_12b)
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "pilot_training_${model}_dispatch" \
                bash "$root/queue/pilot_training.sh" "$model" dispatch >/dev/null 2>&1 </dev/null &
            ;;
        gemma4_31b) launch_next pilot_finalize "$model" finalize ;;
        *) next_seed ;;
    esac
}

if [[ "$phase" == seed ]]; then
    if [[ "$model" != qwen35_9b && "$model" != gemma4_12b ]] &&
       ! "$root/code/.venv/bin/python" -B -m swarm.smoke_part2 base-ready "$model"; then
        name="smoke_part2_base_$model"
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/smoke_part2.sh" base "$model" >/dev/null 2>&1 </dev/null &
        fi
        exit 0
    fi
    part=${1:-1}
    seed_dir="results/pilot/seed/$model"
    if [[ ! -s "$seed_dir/complete.json" ]]; then
        mkdir -p "$seed_dir"
        count_results() { find "$seed_dir" -type f -name '*.json' ! -path '*_batches/*' -printf '.' | wc -c; }
        count_batches() { find "$seed_dir" -type f -name '*.json' -path '*_batches/*' -printf '.' | wc -c; }
        before=$(count_results)
        batches_before=$(count_batches)
        if bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
            "$root/code/.venv/bin/python" -u -m swarm.pilot_seed "$model"; then
            :
        else
            rc=$?
            if [[ "$rc" == 124 ]] && { [[ $(count_results) -gt "$before" ]] ||
                                      [[ $(count_batches) -gt "$batches_before" ]]; }; then
                next_part=$((part + 1))
                launch_next "pilot_seed_${model}_part${next_part}" "$model" seed "$next_part"
            fi
            exit "$rc"
        fi
    fi
    launch_next "pilot_scale_$model" "$model" scale
    exit 0
fi

if [[ "$phase" == scale ]]; then
    if [[ ! -s "results/pilot/speed/$model/scaling_summary.json" ]]; then
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s"             "$root/code/.venv/bin/python" -u -m swarm.pilot_speed "$model"
    fi
    case "$model" in
        qwen35_9b) launch_next "pilot_t1_turn_caps_$model" "$model" t1-turn-caps ;;
        gemma4_12b|qwen38) launch_next "pilot_ladder_${model}_I2_E0" "$model" ladder I2 E0 ;;
        *) finish_model ;;
    esac
    exit 0
fi

if [[ "$phase" == t1-turn-caps ]]; then
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
        "$root/code/.venv/bin/python" -u -m swarm.pilot_seed "$model" --retry-t1-turn-caps
    launch_next "pilot_ladder_${model}_I2_E0" "$model" ladder I2 E0
    exit 0
fi

[[ "$phase" == ladder ]]
arm=$1
cfg=$2
if [[ ! -s "results/pilot/speed/$model/ladder/${arm}_${cfg}_summary.json" ]]; then
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s"         "$root/code/.venv/bin/python" -u -m swarm.pilot_speed "$model" --structure "$arm" --engine "$cfg"
fi
end=2
[[ "$arm" != I5 ]] || end=4
if (( ${cfg#E} < end )); then
    name="E$(( ${cfg#E} + 1 ))"
    launch_next "pilot_ladder_${model}_${arm}_$name" "$model" ladder "$arm" "$name"
elif [[ "$arm" != I5 ]]; then
    name="I$(( ${arm#I} + 1 ))"
    launch_next "pilot_ladder_${model}_${name}_E0" "$model" ladder "$name" E0
else
    finish_model
fi
