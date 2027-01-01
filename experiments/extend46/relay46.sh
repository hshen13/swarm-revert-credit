#!/bin/bash
set -eo pipefail
umask 077
J=$(pwd -P)
test "$J" = /workspace/arr_swarm/rounds/extend46
while test ! -e queue/replay46.exit;do test ! -e STOP;sleep 45;done
exec 8>"$J/owner.lock"
flock -n 8
test ! -e STOP
sha256sum -c --quiet relay46.sha256
source ../acl_interventions_20261224/relay/environment.sh
export TMPDIR=/dev/shm/arr_swarm_extend46/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
out="$J/allocation/out/held"
script="$J/allocation/runner.py"
test ! -e "$out/receipt.json"
test "$(df -B1 --output=avail .|tail -1)" -gt 40400000000
test "$(df -B1 --output=avail "$out"|tail -1)" -gt 4294967296
echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256'|sha256sum -c --quiet
sha256sum -c --quiet freeze.sha256
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$script" check "$out"
test ! -e "$J/STOP"
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 3500s "$python" -Bu "$J/work46.py" allocation gpu "$out"
(cd "$J";sha256sum -c --quiet relay46.sha256)
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$script" seal "$out"
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$script" score "$out"
cd "$J"
sha256sum relay46.sha256 allocation/out/held/{generated,sealed,summary,receipt}.json > relay46.done
sha256sum -c --quiet relay46.done
