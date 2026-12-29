#!/bin/bash
set -eo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm/rounds/clean_qa_20261221
cd "$root"
umask 077
export PYTHONPATH="$root/code:$root/code/tests"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_BATCH_INVARIANT=0
export VLLM_TUNED_CONFIG_FOLDER="$root/profile04"
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp"
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
repo="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
