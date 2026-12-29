#!/bin/bash
set -eo pipefail
ulimit -c 0
umask 077
source /workspace/arr_sd_shared/env.sh
root=$(pwd -P)
case "$root" in
  /dev/shm/coop_20261226/qa|/workspace/arr_swarm/rounds/coop_20261226/qa) ;;
  *) echo "Use a dedicated QA directory" >&2; exit 2;;
esac
export PYTHONPATH="$root/code:$root/code/tests"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_BATCH_INVARIANT=0
export VLLM_TUNED_CONFIG_FOLDER="$root/profile04"
export XDG_CACHE_HOME="/workspace/arr_swarm/rounds/clean_qa_20261221/code/.cache"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export TMPDIR="$root/tmp" NUMPY_MADVISE_HUGEPAGE=0 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 MAX_TRIES=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"
