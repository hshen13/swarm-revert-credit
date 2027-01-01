#!/bin/bash
set -eo pipefail
umask 077
test "$PWD" = /workspace/arr_swarm/rounds/extend46
until test -s checks/mini_cpu.json;do
    test ! -e STOP
    ps -p 1968490 -o args= | grep -Fq 'second/preflight.py --threads 2 --real --output checks/mini_cpu.json'
    sleep 30
done
test ! -e STOP
sleep 2
cd /workspace/arr_swarm/rounds/extend46
umask 077
J=$(pwd -P)
source ../clean_qa_20261221/environment.sh
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=/dev/shm/arr_swarm_extend46
export TMPDIR="$R/tmp"
export CUDA_VISIBLE_DEVICES=''
cd "$J"
test -f checks/mini_cpu.json
test ! -e mini.ready 
sha256sum -c --quiet dev46.sha256
(
w="$R/fit/mini"
test ! -e "$w"
"$python" -Bu learning/install.py musique "$root" "$w" --full-arms
"$python" -Bu second/adapt.py "$w" --source "$root" --preflight "$J/checks/mini_cpu.json"
cd "$w";sha256sum -c --quiet runtime.sha256
export PYTHONPATH="$w/code:$root/code:$root/code/tests"
"$python" -Bu "$J/second/dev46.py" --dev --model mini --dataset musique --out "$R/dev/mini-musique" --check
)
sha256sum checks/mini_cpu.json "$R/fit/mini/runtime.sha256" second/{adapt,qualify,preflight,dev46}.py >mini.ready
sha256sum -c --quiet mini.ready;sha256sum mini.ready
