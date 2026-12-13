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
phase=$1
cell=$2
model=$cell
if [[ "$phase" == arm ]]; then
    model=qwen35_9b
fi
remaining=$("$python" -B -m swarm.smoke_part2 remaining)
repo=$("$python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
launch() {
    local name=$1
    shift
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/$1" "${@:2}" >/dev/null 2>&1 </dev/null &
    fi
}

if [[ "$phase" == arm ]]; then
    limit=$("$python" -B -m swarm.smoke_part2 arm-duration "$cell")
    dataset=$("$python" -B -m swarm.smoke_part2 dataset)
    rc=0
    if (( limit <= remaining && limit <= 7180 )); then
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
            "$python" -u -m swarm.train_smoke "$model" "$dataset" "$cell" --part2 || rc=$?
    else
        echo "A21 cannot schedule $cell for ${limit}s with ${remaining}s available" >&2
        if (( limit > remaining )); then
            printf '{"cell":"%s","remaining_seconds":%s,"required_seconds":%s}\n' "$cell" "$remaining" "$limit" \
                > plan/smoke_part2/cap_reached.json
        fi
        rc=125
    fi
    printf '%s\n' "$rc" > "plan/smoke_part2/$cell.exit"
    "$python" -B -m swarm.smoke_report
    launch "pilot_training_${model}_after_smoke_${cell}" pilot_training.sh "$model" dispatch
    exit "$rc"
fi

if [[ "$phase" == width ]]; then
    if (( remaining >= 1080 )); then
        bash "$root/queue/width.sh" "$model" || rc=$?
    else
        echo "A21 has only ${remaining}s remaining for $model width" >&2
    fi
    launch "pilot_seed_${model}_qualified" pilot_independent.sh "$model" seed
    exit "${rc:-0}"
fi

[[ "$phase" == base ]]
limit=$((remaining - 1096))
(( limit <= 4500 )) || limit=4500
if (( limit <= 0 )) || [[ -f plan/smoke_part2/cap_reached.json ]]; then
    echo "A21 allowance exhausted before $model smoke"
    if [[ ! -f plan/smoke_part2/cap_reached.json ]]; then
        mkdir -p plan/smoke_part2
        printf '{"cell":"%s","remaining_seconds":%s}\n' "$model" "$remaining" \
            > plan/smoke_part2/cap_reached.json
    fi
    "$python" -B -m swarm.smoke_report
    launch pilot_finalize pilot_independent.sh "$model" finalize
    exit 125
fi
rc=0
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
    "$python" -u -m swarm.smoke_part2 base "$model" || rc=$?
"$python" -B -m swarm.smoke_report
if (( rc == 0 )) && "$python" -B -m swarm.smoke_part2 base-ready "$model"; then
    launch "width_large_$model" smoke_part2.sh width "$model"
else
    case "$model" in
        gemma4_26b) launch pilot_seed_qwen38 pilot_independent.sh qwen38 seed ;;
        qwen38) launch pilot_seed_gemma4_31b pilot_independent.sh gemma4_31b seed ;;
        gemma4_31b) launch pilot_finalize pilot_independent.sh "$model" finalize ;;
    esac
fi
exit "$rc"
