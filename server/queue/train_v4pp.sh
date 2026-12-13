#!/usr/bin/env bash
set -euo pipefail
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
action=$1
base=$2

if [[ "$action" == work ]]; then
    arm=$3 step=$4 evaluate=$5
    "$python" -u -m swarm.ours_v4_train collect "$base" "$arm" "$step"
    "$python" -u -m swarm.ours_v4_train update "$base" "$arm" "$step"
    if [[ "$evaluate" == yes ]]; then
        "$python" -u -m swarm.ours_v4_train evaluate "$base" "$arm" "$step"
    fi
    exit 0
fi

if [[ "$action" == link ]]; then
    repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
    remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_train remaining "$base")
    if (( remaining <= 0 )); then
        exit 125
    fi
    (( remaining <= 7180 )) || remaining=7180
    HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
        timeout -k 15s "${remaining}s" bash "$root/queue/train_v4pp.sh" work "$base" "${@:3}"
    exit 0
fi

[[ "$action" == dispatch ]]
prior=replay_v4pp_dispatch
if [[ "$base" == gemma4_12b ]]; then
    prior=smoke_v4pp_a6_dispatch
fi
while [[ -s "queue/$prior.running" ]] && kill -0 "$(cat "queue/$prior.running")" 2>/dev/null; do
    sleep 5
done
test -f "queue/$prior.exit"

publish() {
    CUDA_VISIBLE_DEVICES='' "$python" -B - "$base" "$1" <<'PY'
import sys

from swarm.ours_v3 import read, source
from swarm.ours_v4_stage_a import VALUE_OUT
from swarm.ours_v4_train import OUT
from swarm.runtime import ROOT, write_json

base, status = sys.argv[1:]
summary = VALUE_OUT / "summary.json"
result = {"base": base, "status": status, "protocol": "A38",
          "stage_a": source(summary), "stage_c_parse_gate": read(summary)["bases"][base]["stage_c_parse_gate"]}
schedule = OUT / base / "schedule.json"
if schedule.is_file():
    result["schedule"] = source(schedule)
write_json(OUT / base / "dispatch_complete.json", result)
if base == "qwen35_9b":
    write_json(ROOT / "results/train_v4" / base / "dispatch_complete.json", result)
PY
}

gate=$(CUDA_VISIBLE_DEVICES='' "$python" -B - "$base" <<'PY'
import sys

from swarm.matharena_score import checker_question
from swarm.ours_v3 import read
from swarm.ours_v4_stage_a import VALUE_OUT

base = sys.argv[1]
row = read(VALUE_OUT / "summary.json")["bases"][base]["stage_c_parse_gate"]
if row is None:
    print("incomplete")
elif row["passed"]:
    print("passed")
else:
    checker_question(f"Amendment 11b Stage C parse gate for {base}",
                     f"A1″ K=16 parsed {row['count']}/{row['total']} reader outputs "
                     f"({row['share']:.2%}) against the registered 90% gate. "
                     "I would keep the gate and skip Stage C on this base. "
                     "Should this base remain held for a later amendment?")
    print("failed")
PY
)
case "$gate" in
    failed) publish skipped_parse_gate; exit 0 ;;
    incomplete) echo "Stage C requires a complete A1″ K=16 cell"; exit 1 ;;
    passed) ;;
    *) exit 1 ;;
esac

link() {
    local arm=$1 step=$2 evaluate=$3 name
    name="train_v4pp_${base}_${arm}_${step}"
    if [[ "$evaluate" == yes && -f "queue/$name.exit" && ! -f "results/train_v4pp/$base/$arm/evaluation_$step/ungated/summary.json" ]]; then
        name="${name}_evaluation"
    fi
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/train_v4pp.sh" link "$base" "$arm" "$step" "$evaluate" >/dev/null 2>&1 </dev/null &
    fi
    until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
        sleep 5
    done
    rc=$(cat "queue/$name.exit")
    echo "$name exited $rc"
    return "$rc"
}

link O 1 no
updates=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_train forecast "$base")
arms=(O GT SF 1A)
if [[ "$base" == qwen35_9b ]]; then
    arms=(O GT MX MC SF 1A)
fi
for arm in "${arms[@]}"; do
    for ((step=1; step<=updates; step++)); do
        evaluate=no
        if (( step == 8 || step == updates )); then
            evaluate=yes
        fi
        link "$arm" "$step" "$evaluate"
    done
done
publish completed
