#!/bin/bash
# Entry point from /workspace/arr_swarm/rounds/extend46. No background launches.
set -euo pipefail
umask 077
test "$#" = 1
J=$(pwd -P)
test "$J" = /workspace/arr_swarm/rounds/extend46
D=$J/relay58
R=/dev/shm/arr_swarm_extend46
RAM=$R/pilot58
W=$R/fit50/wiki
case "$1" in
    prepare|check|run|review) ;;
    *) exit 2 ;;
esac
sha256sum -c --quiet relay58/inputs.sha256
source ../clean_qa_20261221/environment.sh
test "$repo" = 'Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a'
export PYTHONPATH="$W/code:$root/code:$root/code/tests"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TMPDIR="$R/tmp" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false MKL_NUM_THREADS=1
cd "$W"
cpu(){ CUDA_VISIBLE_DEVICES='' "$python" -Bu "$D/pilot.py" "$@"; }
case "$1" in
    prepare) cpu prepare commit; exit ;;
    check) cpu prepare; exit ;;
    review) cpu review; exit ;;
esac
# No wait and no ticket if any predecessor has yet to complete successfully.
cd "$J"
test ! -e STOP
test ! -e "$D/trial" && test ! -e "$RAM" || exit 3
for task in wiki50 cal50 rest50;do
    test ! -e "queue/$task.running"
    test -f "queue/$task.exit"
    test "$(cat "queue/$task.exit")" = 0
done
test -z "$(compgen -A variable GPU_RUN_ || true)"
sha256sum -c --quiet fit50/wiki.done cal47/dev47.done fit50/rest.done relay58/ready.sha256
exec 8>>"$J/owner.lock"
flock -n 8
test ! -e STOP
cd "$W"
cpu prepare
mkdir "$RAM"
mkdir "$D/trial"
close_trial(){
    code=$?
    trap - EXIT
    set +e
    cpu seal "$code"
    verdict=$?
    if test "$code" != 0; then exit "$code";fi
    exit "$verdict"
}
trap close_trial EXIT
cpu start
# Isolated compilation caches, all detailed logs and scratch exports reside in private RAM.
export VLLM_CACHE_ROOT="$RAM/vllm" TRITON_CACHE_DIR="$RAM/triton" TORCHINDUCTOR_CACHE_DIR="$RAM/inductor"
export XDG_CACHE_HOME="$RAM/xdg"
test ! -e "$J/STOP"
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 30s 3300s "$python" -Bu "$D/pilot.py" ticket </dev/null >"$RAM/ticket.log" 2>&1
