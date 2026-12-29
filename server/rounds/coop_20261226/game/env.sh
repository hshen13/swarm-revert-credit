#!/bin/bash
set -eo pipefail
umask 077
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
base=/workspace/arr_swarm/rounds/clean_qa_20261221
export PYTHONPATH="$base/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HOME=/workspace/.hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_BATCH_INVARIANT=0
export VLLM_TUNED_CONFIG_FOLDER="$base/profile04"
export XDG_CACHE_HOME="$base/code/.cache" VLLM_CACHE_ROOT="$base/code/.cache/vllm"
export TRITON_CACHE_DIR="$base/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$base/code/.cache/inductor"
export TMPDIR="$base/code/.cache/tmp"
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 MAX_TRIES=1
py="$base/code/.venv/bin/python"
repo="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
guard() {
 test -z "$(find . -maxdepth 1 -name STOP)"
 (cd "$base" && sha256sum --quiet -c "$OLDPWD/deps.sha256")
 test "$(df --output=avail -B1 / | tail -1)" -gt 43000000000
}
