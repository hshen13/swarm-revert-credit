#!/usr/bin/env bash
# Detached controller. Each child obtains and releases its own GPU ticket.
set -euo pipefail
ulimit -c 0
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python="$root/code/.venv/bin/python"
first=smoke_v2_qwen35_9b_musique_n1
until [[ -f "queue/$first.exit" && ! -f "queue/$first.running" ]]; do
    sleep 5
done
exec bash "$root/queue/smoke_v2_chain.sh"
