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

if [[ "$1" == locked ]]; then
    shift
    slice=$1
    shift
    for model in "$@"; do
        for engine in E1 E4; do
            rc=0
            timeout -k 5s "${slice}s" "$python" -u -m swarm.width_decode "$model" "$engine" \
                --seconds "$((slice - 12))" || rc=$?
            if (( rc != 0 )); then
                echo "Width $model $engine exited $rc" >&2
            fi
        done
    done
    exit 0
fi

if [[ "$1" == small ]]; then
    models=(qwen35_9b gemma4_12b)
    limit=1780
    slice=437
else
    models=("$1")
    limit=1060
    slice=520
fi
repos=$("$python" -B -c '
import sys
from swarm.runtime import MODELS
print(" ".join(MODELS[m]["repo"] + "@" + MODELS[m]["revision"] for m in sys.argv[1:]))
' "${models[@]}")
rc=0
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repos" timeout -k 10s "${limit}s" \
    bash "$root/queue/width.sh" locked "$slice" "${models[@]}" || rc=$?
if [[ -f code/swarm/width_report.py ]]; then
    "$python" -B -m swarm.width_report
fi
exit "$rc"
