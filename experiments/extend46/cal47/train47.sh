#!/bin/bash
set -eo pipefail
umask 077
J=$(pwd -P)
test "$J" = /workspace/arr_swarm/rounds/extend46
R=/dev/shm/arr_swarm_extend46
while test ! -e queue/cal47.exit;do test ! -e STOP;sleep 45;done
test "$(cat queue/cal47.exit)" = 0
exec 8>"$J/owner.lock"
flock -n 8
source ../clean_qa_20261221/environment.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TMPDIR="$R/tmp" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
legacy=$root
guard(){
    (cd "$J";test ! -f STOP;sha256sum -c --quiet train46.sha256 dev46.done cal47/locked.sha256 cal47/dev47.done)
    test "$(df -B1 --output=avail "$J"|tail -1)" -gt 40400000000
    test "$(df -B1 --output=avail "$R"|tail -1)" -gt 6442450944
}
cpu(){ CUDA_VISIBLE_DEVICES='' "$python" -Bu "$@"; }
guard
cd "$J"
cpu -c 'import json;from pathlib import Path as P;j=json.load(open("fit_plan.json"))["jobs"]; assert len(j)==len(set(map(tuple,j)))==76 and "".join("%s %s %s\n"%tuple(r) for r in j)==P("jobs.txt").read_text()'
run_job(){
    local ds=$1 arm=$2 seed=$3
    local head="$arm-s$seed"
    local w="$R/fit47/$ds"
    cd "$w"
    export PYTHONPATH="$w/code:$legacy/code:$legacy/code/tests"
    guard
    sha256sum -c --quiet runtime.sha256
    cpu "$J/cal47/tune_fit.py" --verify "$w"
    cpu -m swarm.clean_train check "$arm" "$seed"
    if [[ -s "$J/cal47/verified/$ds/$head.json" ]];then
        cpu "$J/cal47/receipt47.py" "$ds" "$head"
        return
    fi
    local dest="$w/results/clean_train/$head"
    for part in {1..8};do
        if [[ -s "$dest/update_8/summary.json" ]];then break;fi
        local done_before=0
        for i in {1..8};do if [[ -s "$dest/update_$i/summary.json" ]];then done_before=$i;fi;done
        echo "$(date -u +%FT%TZ) train $ds $head phase $part after $done_before"
        guard
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu "$J/cal47/work47.py" train "$arm" "$seed" --seconds 5400 </dev/null
        test -s "$dest/update_$((done_before+1))/summary.json"
        cpu -m swarm.clean_train check "$arm" "$seed"
    done
    test -s "$dest/update_8/summary.json"
    local rc=0
    cpu train/verify_train.py --out "$w/checks/$head.json" || rc=$?
    test "$rc" = 0 || test "$rc" = 2 || exit "$rc"
    cpu "$J/cal47/receipt47.py" "$ds" "$head"
}
count=0
while read -r ds arm seed <&9;do
    if [[ ! -e "$J/cal47/dev/qwen-$ds.status" ]];then
        test "$(cat "$J/dev/qwen-$ds.status")" = pass
        test -s "$J/verified/$ds/$arm-s$seed.json"
        continue
    fi
    test "$(cat "$J/dev/qwen-$ds.status")" = ineligible
    if [[ "$(cat "$J/cal47/dev/qwen-$ds.status")" = pass ]];then
        run_job "$ds" "$arm" "$seed"
        count=$((count+1))
    else
        test "$(cat "$J/cal47/dev/qwen-$ds.status")" = ineligible
        echo "ineligible at dev $ds $arm $seed"
    fi
done 9<"$J/jobs.txt"
guard
cd "$J"
if [[ "$count" = 0 ]];then
    echo "no qualified Qwen reruns"
    exit 0
fi
test "$count" = "$(find cal47/verified -name '*.json' |wc -l)"
sha256sum cal47/locked.sha256 cal47/dev47.done cal47/verified/*/*.json >cal47/training.done
sha256sum -c --quiet cal47/training.done
echo "$(date -u +%FT%TZ) complete verified $count calibrated training runs"
