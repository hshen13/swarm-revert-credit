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
python="$root/code/.venv/bin/python"

dispatch() {
    local link=$1 next phase model task seed dataset arm name
    while true; do
        next=$("$python" -B -m swarm.baseline_dispatch next) || return
        [[ -n "$next" ]] || return 0
        read -r phase model task seed dataset arm <<< "$next"
        if [[ "$phase" == freeze ]]; then
            "$python" -B -m swarm.baseline_eval freeze "$model" "$task" "$dataset"
            continue
        fi
        name="baseline_link_s${seed}_$link"
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/baseline.sh" "$link" "$phase" "$model" "$task" "$seed" "$dataset" "$arm" \
                >/dev/null 2>&1 </dev/null &
        fi
        return
    done
}

link=$1
if [[ ${2:-dispatch} == dispatch ]]; then
    dispatch "$link"
    exit 0
fi

phase=$2 model=$3 task=$4 seed=$5 dataset=$6 arm=$7
limit=$("$python" -B -m swarm.baseline_dispatch remaining --seed "$seed")
if (( limit == 0 )); then
    echo "Stage 2B seed 0 exhausted its 60-hour GPU allowance"
    "$python" -B -m swarm.baseline_report
    exit 0
fi
slice=$((limit - 580))
(( slice >= 1 )) || slice=1
repo=$("$python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
if [[ "$phase" == untrained ]]; then
    args=(swarm.baseline_eval untrained "$model" "$task" "$dataset" --arm "$arm")
else
    [[ "$phase" == train ]]
    args=(swarm.baseline_train "$model" "$task" "$dataset" --seed "$seed")
fi
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
    "$python" -u -m "${args[@]}" --time-slice "$slice"
if [[ "$phase" == train && -s "results/baselines/$model/$task/seed_$seed/$dataset/summary.json" ]]; then
    "$python" -B -m swarm.baseline_report
fi
dispatch "$((link + 1))"
