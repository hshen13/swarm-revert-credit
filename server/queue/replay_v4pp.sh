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

if [[ "$1" == dispatch ]]; then
    prior=queue/smoke_v4pp_dispatch.running
    while [[ -s "$prior" ]] && kill -0 "$(cat "$prior")" 2>/dev/null; do
        sleep 5
    done
    test -f queue/smoke_v4pp_dispatch.exit
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_report --value-only
    for phase in B1 B2_rollouts B2; do
        name="replay_v4pp_qwen35_9b_$phase"
        if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                bash "$root/queue/replay_v4pp.sh" "$phase" >/dev/null 2>&1 </dev/null &
        fi
        until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
            sleep 5
        done
        echo "$name exited $(cat "queue/$name.exit")"
    done
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_replay activation-support --value-only
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_replay report --value-only
    exit 0
fi

phase=$1
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B - "$phase" <<'PY'
import sys

from swarm.ours_v4_replay import prime_inputs
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds

phase = sys.argv[1]
used = sum(int((stop - start).total_seconds()) + 1
           for _, start, stop in gpu_holds(ROOT / "logs", "replay_v4*_qwen35_9b*.log"))
remaining = max(0, 3600 - used - 16)
if phase != "B2_rollouts" and not all(
    path.is_file() for path in prime_inputs(value_only=True, replicated=phase == "B2")
):
    remaining = 0
# B1 and rollout generation leave time for the remaining registered replay.
if phase == "B1":
    remaining = min(remaining, 1750)
elif phase == "B2_rollouts":
    remaining = min(remaining, 850)
print(remaining)
PY
)
if (( remaining <= 0 )); then
    echo "The replay allowance or input batch is incomplete"
    exit 125
fi
if [[ "$phase" == B2_rollouts ]]; then
    workload=(-m swarm.ours_v4_stage_a B2 qwen35_9b --value-only)
else
    workload=(-m swarm.ours_v4_replay replay --value-only)
    [[ "$phase" != B2 ]] || workload+=(--replicated)
fi
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u "${workload[@]}"
