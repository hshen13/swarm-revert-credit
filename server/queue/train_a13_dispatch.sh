#!/usr/bin/env bash
set -euo pipefail
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export SWARM_A12_RUN=train_a13
python="$root/code/.venv/bin/python"
base=$1

launch_once() {
    local name=$1
    shift
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" "$@" >/dev/null 2>&1 </dev/null &
    fi
}

run_link() {
    local name=$1
    launch_once "$@"
    until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
        sleep 5
    done
    local rc
    rc=$(cat "queue/$name.exit")
    echo "$name exited $rc"
    return "$rc"
}

if [[ "$base" == qwen-d0 ]]; then
    run_link train_a13_qwen35_9b_d0 bash "$root/queue/train_a13.sh" d0 qwen35_9b
    exit 0
fi

if [[ "$base" == prep-gemma || "$base" == prep-gemma-retry ]]; then
    gemma=gemma4_12b
    [[ -s results/train_a13/qwen35_9b/dispatch_complete.json ]]
    adapter_job=train_a13_adapter_a42_gemma4_12b
    if [[ "$base" == prep-gemma-retry ]]; then
        adapter_job+=_retry
    fi
    run_link "$adapter_job" bash "$root/queue/adapter_a42.sh" "$gemma"
    run_link train_a13_gemma4_12b_padding bash "$root/queue/train_a13.sh" padding "$gemma"
    launch_once train_a13_gemma4_12b_d0 bash "$root/queue/train_a13.sh" d0 "$gemma"
    exit 0
fi

rg -q -F "Amendment 13 $base D0 recorded" STATE.md
rg -q -F "Amendment 13 $base padding passed" STATE.md
arms=(O GT SF)
if [[ "$base" == qwen35_9b ]]; then
    arms=(O OA GT MC MX SF)
fi
completed() {
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a12 completed "$base" "$1" 4
}
saved_updates() {
    find "results/train_a13/$base/$1" -mindepth 2 -maxdepth 2 -name summary.json -printf . 2>/dev/null | wc -c
}
for arm in "${arms[@]}"; do
    link=0
    while ! completed "$arm"; do
        link=$((link + 1))
        name="train_a13_${base}_${arm}_link$link"
        if [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            [[ $(cat "queue/$name.exit") != 125 ]] || break 2
            continue
        fi
        before=$(saved_updates "$arm" || true)
        rc=0
        run_link "$name" bash "$root/queue/train_a13.sh" cell "$base" "$arm" 4 || rc=$?
        (( rc != 125 )) || break 2
        (( rc == 0 || rc == 124 )) || exit "$rc"
        if ! completed "$arm" && [[ $(saved_updates "$arm" || true) == "$before" ]]; then
            remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_a13 remaining "$base")
            (( remaining > 0 )) || break 2
            echo "$name made no completed-update progress with $remaining lock seconds remaining"
            exit 1
        fi
    done
done

CUDA_VISIBLE_DEVICES='' "$python" -B - "$base" <<'PY'
import sys

from swarm.ours_a12 import completed
from swarm.ours_a13 import ARMS, BUDGET, OUT, used_seconds
from swarm.runtime import write_json

base = sys.argv[1]
finished = [arm for arm in ARMS[base] if completed(base, arm, 4)]
write_json(OUT / base / "dispatch_complete.json", {
    "base": base, "completed_arms": finished, "registered_arms": ARMS[base],
    "budget_seconds": BUDGET[base], "used_seconds": used_seconds(base),
})
PY
if [[ "$base" == qwen35_9b ]]; then
    launch_once smoke_v4pp_a45_dispatch bash "$root/queue/smoke_v4pp.sh" dispatch-a45
fi
