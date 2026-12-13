#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
model=$1
exec 9>"$root/queue/cpu_preflight_$model.lock"
flock 9
if [[ ! -s "$root/results/preflight/$model.json" ]]; then
    timeout -k 15s 35m "$root/code/.venv/bin/python" -u -m swarm.preflight "$model"
fi
