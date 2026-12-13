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
python="$root/code/.venv/bin/python"
module=swarm.pilot_training

launch() {
    local name=$1
    shift
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/$1" "${@:2}" >/dev/null 2>&1 </dev/null &
    fi
}

dispatch() {
    if [[ "$model" == qwen35_9b && ! -s plan/pilot/learning_rate.json ]]; then
        local rate
        for rate in 1e-05 2e-05 5e-05; do
            if [[ ! -s "results/pilot/training/P4/$model/T1/$rate/summary.json" ]]; then
                launch "pilot_rate_${model}_$rate" pilot_training.sh "$model" rate "$rate"
                return
            fi
        done
        "$python" -m "$module" select-rate
    fi
    local next task arm
    next=$("$python" -m "$module" next-cost-cell --model "$model")
    if [[ -n "$next" ]]; then
        read -r task arm <<< "$next"
        if ! "$python" -B -m swarm.smoke_part2 arm-ready "$arm"; then
            launch "smoke_part2_train_qwen35_9b_$arm" smoke_part2.sh arm "$arm"
            return
        fi
        launch "pilot_cost_${model}_${task}_$arm" pilot_training.sh "$model" cost "$task" "$arm"
    elif [[ "$model" == qwen35_9b ]]; then
        launch pilot_seed_gemma4_12b pilot_independent.sh gemma4_12b seed
    else
        launch pilot_seed_gemma4_26b pilot_independent.sh gemma4_26b seed
    fi
}

if [[ "$phase" == dispatch ]]; then
    dispatch
    exit 0
fi

repo=$("$python" -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
limit=$("$python" -c '
import sys
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds

def remaining(hours, pattern):
    used = sum(int((stop - start).total_seconds()) + 1
               for _, start, stop in gpu_holds(ROOT / "logs", pattern))
    return max(0, hours * 3600 - used - 16)

limits = [7180, remaining(40, "pilot_*.log")]
if sys.argv[1:] == ["qwen35_9b", "cost", "T1"]:
    limits.append(remaining(4, "pilot_cost_qwen35_9b_T1_*.log"))
print(min(limits))
' "$model" "$phase" "$1")
if (( limit == 0 )); then
    echo "Pilot GPU allowance exhausted before $model $phase $*" >&2
    exit 1
fi

if [[ "$phase" == rate ]]; then
    args=(P4 --model "$model" --learning-rate "$1")
else
    [[ "$phase" == cost ]]
    args=(P5 --model "$model" --task "$1" --arm "$2")
fi
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
    "$python" -u -m "$module" "${args[@]}"
dispatch
