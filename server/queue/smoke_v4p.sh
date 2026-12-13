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

if [[ "$1" == dispatch || "$1" == dispatch-a6 ]]; then
    test -s plan/smoke_v4p.json
    cells=(A1 A3 A2 A5 A4)
    bases=(qwen35_9b gemma4_12b)
    if [[ "$1" == dispatch-a6 ]]; then
        CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a prepare-a6 --prime
        cells=(A6)
        bases=(gemma4_26b qwen38 gemma4_31b)
    fi
    for cell in "${cells[@]}"; do
        for base in "${bases[@]}"; do
            name="smoke_v4p_${cell}_$base"
            if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
                setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
                    bash "$root/queue/smoke_v4p.sh" "$cell" "$base" >/dev/null 2>&1 </dev/null &
            fi
            until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
                sleep 5
            done
            echo "$name exited $(cat "queue/$name.exit")"
        done
    done
    if [[ "$1" == dispatch-a6 ]]; then
        CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_report --prime
    fi
    exit 0
fi

cell=$1
base=$2
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec "$base" --prime)
[[ -n "$repo" ]] || exit 0
remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B - "$cell" <<'PY'
import sys

from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds

pattern = "smoke_v4p_A6_*.log" if sys.argv[1] == "A6" else "smoke_v4p_A[1-5]_*.log"
used = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in gpu_holds(ROOT / "logs", pattern))
print(max(0, 5400 - used - 16))
PY
)
if (( remaining == 0 )); then
    echo "The Amendment 11a generation allowance is exhausted"
    exit 125
fi
HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_v4_stage_a "$cell" "$base" --prime
