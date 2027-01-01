#!/bin/bash
set -eo pipefail
cd /workspace/arr_swarm/rounds/extend46
umask 077
J=$(pwd -P)
source ../clean_qa_20261221/environment.sh
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=/dev/shm/arr_swarm_extend46
export TMPDIR="$R/tmp"
export CUDA_VISIBLE_DEVICES=''
cd "$J"
sha256sum -c --quiet mini50/staging.sha256
test ! -e mini50/real.sha256
test ! -e mini50/real_c.sha256
test "$(cat queue/minicpu50b.exit)" = 124
test ! -e queue/minicpu50b.running
test ! -e "$R/mini50/mini/checks/preflight_real_b.json"
sha256sum -c --quiet mini50/retry_c.sha256
test ! -e STOP
sha256sum -c --quiet mini50/retry.sha256
test "$(df -B1 --output=avail .|tail -1)" -gt 40400000000
test ! -e "$R/mini50/mini/checks/preflight_real_c.json"
test "$(( $(cat /sys/fs/cgroup/memory.max) - $(cat /sys/fs/cgroup/memory.current) ))" -gt 32000000000
w="$R/mini50/mini";cd "$w";export PYTHONPATH="$PWD/code:$root/code:$root/code/tests"
sha256sum -c --quiet runtime.sha256
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date -u +%FT%TZ) CPU only, two threads, unchanged 42-layer synthetic preflight"
nice -n 12 timeout -k 8s 6600s "$python" -B cal47/preflight.py --project "$PWD" --output checks/preflight_real_c.json --threads 2 --real 2>&1 |tr '\r' '\n' |tail -4 |cut -c1-835
"$python" -B - <<'PY'
import json
from pathlib import Path
p=json.load(open("checks/preflight_real_c.json"))
ref=json.load(open("plan/preflight47.json"))
assert all(p[k]==ref[k] for k in ref if k!='tests')
assert p['tests'][0]==ref['tests'][0] and p['tests'][1]['real_weights'] and p['tests'][1]['tensors']==588
print(p['tests'][1])
PY
cd "$J"
sha256sum -c --quiet mini50/staging.sha256
(set -C;sha256sum mini50/staging.sha256 mini50/retry.sha256 mini50/retry_c.sha256 "$w/checks/preflight_real_c.json" >mini50/real_c.sha256)
sha256sum mini50/real_c.sha256;date -u
