#!/usr/bin/env bash
set -euo pipefail
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
python="$root/code/.venv/bin/python"
base=$1
run=${SWARM_A12_RUN:-train_a12}

launch() {
    local name=$1
    shift
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" "$@" >/dev/null 2>&1 </dev/null &
    fi
    until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
        sleep 5
    done
    local rc
    rc=$(cat "queue/$name.exit")
    echo "$name exited $rc"
    return "$rc"
}

run_python() {
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a12 "$@"
}

if [[ "$base" == after-qwen ]]; then
    unset SWARM_A12_RUN
    while [[ ! -f queue/pilot_seed_qwen35_9b_part20.exit || -f queue/pilot_seed_qwen35_9b_part20.running ]]; do
        sleep 5
    done
    launch smoke_v4pp_a6_dispatch bash "$root/queue/smoke_v4pp.sh" dispatch-a6
    [[ ! -f amend/AMENDMENT_13_relay_direction.md ]] || exit 0
    launch adapter_a42_gemma4_12b bash "$root/queue/adapter_a42.sh" gemma4_12b
    launch train_a12_gemma4_12b_padding bash "$root/queue/train_a12.sh" padding gemma4_12b
    exit 0
fi

if [[ "$base" == gemma4_12b && -f amend/AMENDMENT_13_relay_direction.md ]]; then
    exit 0
fi

rg -q -F "Amendment 12 $base padding passed" STATE.md
if [[ "$run" == train_a12_restart ]]; then
    rg -q -F "Amendment 12 $base restart padding passed" STATE.md
fi
[[ -s "results/$run/$base/padding.json" ]]
arms=(O GT 1A SF)
if [[ "$base" == qwen35_9b ]]; then
    arms+=(MC MX)
fi

for arm in O GT; do
    if ! run_python completed "$base" "$arm" 1; then
        launch "${run}_${base}_${arm}_profile" bash "$root/queue/train_a12.sh" cell "$base" "$arm" 1
    fi
done
updates=$(run_python schedule "$base")
if (( updates < 2 )); then
    echo 'Registered equal even schedule does not fit the projected remaining budget.'
    exit 125
fi

saved_updates() {
    find "results/$run/$base/$1" -mindepth 2 -maxdepth 2 -name summary.json -printf . 2>/dev/null | wc -c
}

for arm in "${arms[@]}"; do
    link=0
    until run_python completed "$base" "$arm" "$updates"; do
        link=$((link + 1))
        before=$(saved_updates "$arm" || true)
        name="${run}_${base}_${arm}_link$link"
        if [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            continue
        fi
        rc=0
        launch "$name" bash "$root/queue/train_a12.sh" cell "$base" "$arm" "$updates" || rc=$?
        if (( rc != 0 && rc != 124 )); then
            exit "$rc"
        fi
        if ! run_python completed "$base" "$arm" "$updates" && [[ $(saved_updates "$arm" || true) == "$before" ]]; then
            echo "$name made no completed-update progress"
            exit 1
        fi
    done
done

CUDA_VISIBLE_DEVICES='' "$python" -B - "$base" <<'PY'
import sys
from swarm.ours_a12 import OUT
from swarm.ours_v3 import read, source
from swarm.runtime import ROOT, write_json

base = sys.argv[1]
schedule = OUT / base / "schedule.json"
payload = {"base": base, "protocol": "A41", "status": "completed",
           "updates": read(schedule)["updates"], "schedule": source(schedule)}
write_json(OUT / base / "dispatch_complete.json", payload)
if base == "qwen35_9b":
    write_json(ROOT / "results/train_v4" / base / "dispatch_complete.json", payload)
PY
if [[ "$base" == qwen35_9b && ! -f queue/train_a12_after_qwen.running && ! -f queue/train_a12_after_qwen.exit ]]; then
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" train_a12_after_qwen \
        bash "$root/queue/train_a12_dispatch.sh" after-qwen >/dev/null 2>&1 </dev/null &
fi
