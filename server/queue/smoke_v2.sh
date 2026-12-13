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

model=$1
module=$2
shift 2
if [[ "$module" == browsecomp_smoke || ( "$module" == ours_v2_train && "$1" == T5 ) ]]; then
    echo 'T5 GPU dispatch closed by Amendment 09'
    exit 0
fi
if [[ "$model $module ${1:-} ${2:-}" == 'qwen35_9b ours_v2 musique 8' ]]; then
    # Finish the timed-out headline cell before the next width takes a ticket.
    retry=queue/smoke_v2_qwen35_9b_musique_b16_resume.running
    while [[ -s "$retry" ]] && kill -0 "$(cat "$retry")" 2>/dev/null; do
        sleep 5
    done
fi
if [[ "$model $module ${1:-}" == 'qwen35_9b ours_v2_attention timing' &&
      -s queue/smoke_v2_qwen35_9b_T2_train_1.exit &&
      ! -s results/smoke_v2/training/T2/evaluation_16.json ]]; then
    # The active dispatch has already passed the failed T2 link. Recover it
    # here before taking the next ticket, then recompute the remaining budget.
    CUDA_VISIBLE_DEVICES="" bash "$root/queue/smoke_v2_chain.sh" retry-t2
fi
repo=$("$python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
pattern='smoke_v2_*.log'
budget=11
if [[ "$module" == ours_v2_matched ]]; then
    pattern='matched_07c_*.log'
    budget=1.5
fi
if [[ "$module" == ours_v3 ]]; then
    pattern='smoke_v3_*.log'
    budget=3
fi
if [[ "$module" == ours_v3_grid ]]; then
    pattern='grid_09a_*.log'
    budget=4
fi
budget_left() {
    "$python" -B -c '
import sys
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds
used = sum(int((end - start).total_seconds()) + 1 for _, start, end in gpu_holds(ROOT / "logs", sys.argv[1]))
print(max(0, int(float(sys.argv[2]) * 3600) - used - 20))
' "$pattern" "$budget"
}
remaining=$(budget_left)
limit=7180
if [[ "$module" == ours_v2 && "$1" == musique && "$model" == qwen35_9b ]]; then
    limit=1700
fi
if (( remaining < limit )); then
    limit=$remaining
fi
(( limit > 0 )) || exit 1
test -s "results/preflight/$model.json"
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 10s "${limit}s" \
    "$python" -u -m "swarm.$module" "$model" "$@"
