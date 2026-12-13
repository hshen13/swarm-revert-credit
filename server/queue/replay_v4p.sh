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

prior=queue/smoke_v4p_dispatch.running
while [[ -s "$prior" ]] && kill -0 "$(cat "$prior")" 2>/dev/null; do
    sleep 5
done
test -f queue/smoke_v4p_dispatch.exit
CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_report --prime

base=qwen35_9b
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_stage_a cached-model-spec "$base" --prime)
remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B - <<'PY'
from swarm.ours_v4_replay import prime_inputs
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds

used = sum(int((stop - start).total_seconds()) + 1
           for _, start, stop in gpu_holds(ROOT / "logs", "replay_v4*_qwen35_9b*.log"))
print(max(0, 3600 - used - 16) if all(path.is_file() for path in prime_inputs()) else 0)
PY
)
rc=0
if (( remaining > 0 )) && [[ ! -s results/replay_v4p/tree.json ]]; then
    HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
        timeout -k 15s "${remaining}s" "$python" -u -m swarm.ours_v4_replay replay --prime || rc=$?
fi
CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_replay activation-support --prime
CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v4_replay report --prime
exit "$rc"
