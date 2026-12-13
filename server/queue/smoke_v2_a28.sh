#!/usr/bin/env bash
# Detached A28 chain. Launch each registered cell under its own GPU hold.
set -euo pipefail
ulimit -c 0
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1

run_link() {
    local name=$1
    shift
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        env -u CUDA_VISIBLE_DEVICES setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/smoke_v2.sh" "$@" >/dev/null 2>&1 </dev/null &
    fi
    until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
        sleep 5
    done
}

case "$1" in
    replay)
        run_link smoke_v2_replay_qwen35_9b qwen35_9b ours_v2_replay all
        ;;
    matched|matched-resume)
        # A32 holds Amendment 09a. Its implementation remains available.
        suffix=
        if [[ "$1" == matched-resume ]]; then
            # The first jobs saved saturated.json before failing to print its path.
            suffix=_resume
        fi
        for cell in qwen35_9b:musique qwen35_9b:AIME26 gemma4_12b:musique; do
            base=${cell%:*}
            task=${cell#*:}
            run_link "matched_07c_${base}_${task}${suffix}" "$base" ours_v2_matched "$task"
        done
        ;;
esac
CUDA_VISIBLE_DEVICES="" "$root/code/.venv/bin/python" -B -m swarm.ours_v2_report
