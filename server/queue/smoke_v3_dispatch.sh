#!/usr/bin/env bash
# A29 order uses one pending GPU ticket and the existing per-job lock budget.
set -euo pipefail
ulimit -c 0
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python="$root/code/.venv/bin/python"

run_link() {
    local name=$1
    shift
    if [[ ! -e queue/$name.exit && ! -e queue/$name.running ]]; then
        env -u CUDA_VISIBLE_DEVICES setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/smoke_v2.sh" "$@" >/dev/null 2>&1 </dev/null &
    fi
    until [[ -e queue/$name.exit && ! -e queue/$name.running ]]; do
        sleep 5
    done
    echo "$name exited $(cat "queue/$name.exit")"
}

test -s plan/smoke_v3.json
run_link smoke_v2_replay_qwen35_9b qwen35_9b ours_v2_replay all
for base in qwen35_9b gemma4_12b; do
    run_link "smoke_v3_$base" "$base" ours_v3
    "$python" -B -m swarm.ours_v3_report || echo 'Amendment 09 report refresh failed'
done
bash "$root/queue/smoke_v2_a28.sh" matched || echo 'Amendment 07c dispatch or report exited with an error'
pilot=pilot_seed_qwen35_9b_part11
if [[ ! -e queue/$pilot.running ]] && ! grep -qE '\[gpu_run .*\] start:' "logs/$pilot.log"; then
    env -u CUDA_VISIBLE_DEVICES setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$pilot" \
        bash "$root/queue/pilot_independent.sh" qwen35_9b seed 11 >/dev/null 2>&1 </dev/null &
fi
