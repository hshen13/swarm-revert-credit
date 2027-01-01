#!/bin/bash
set -eo pipefail
umask 077
J=$(pwd -P)
test "$J" = /workspace/arr_swarm/rounds/extend46
R=/dev/shm/arr_swarm_extend46
test "$#" = 1
stage=$1
case "$stage" in
    wiki)
        for task in train46 cal47 train47;do
            test "$(cat "$J/queue/$task.exit")" = 1
        done
        ;;
    rest)
        while test ! -s "$J/queue/cal48.exit";do test ! -e "$J/STOP";sleep 45;done
        test "$(cat "$J/queue/cal48.exit")" = 0
        ;;
    *) echo "usage: bash fit48/train48.sh wiki|rest" >&2;exit 1;;
esac
exec 8>"$J/owner.lock"
flock -n 8
source ../clean_qa_20261221/environment.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TMPDIR="$R/tmp" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
legacy=$root
receipt="$J/fit48/receipt48.py"
guard(){
    (
        cd "$J"
        test ! -e STOP
        sha256sum -c --quiet fit48/locked.sha256 train46.sha256 dev46.done cal47/locked.sha256
        if [[ "$stage" = rest ]];then
            sha256sum -c --quiet fit48/wiki.done cal47/dev47.done
        fi
    )
    test "$(df -B1 --output=avail "$J"|tail -1)" -gt 40400000000
    test "$(df -B1 --output=avail "$R"|tail -1)" -gt 6442450944
}
cpu(){ CUDA_VISIBLE_DEVICES='' "$python" -Bu "$@"; }
guard
cd "$J"
cpu "$receipt" --plan "$stage"
run_job(){
    local ds=$1 arm=$2 seed=$3
    local head="$arm-s$seed"
    local w="$R/fit48/$ds"
    cd "$w"
    export PYTHONPATH="$w/code:$legacy/code:$legacy/code/tests"
    guard
    sha256sum -c --quiet runtime.sha256
    cpu -m swarm.clean_train check "$arm" "$seed"
    if [[ -s "$J/fit48/verified/$ds/$head.json" ]];then
        cpu "$receipt" "$ds" "$head"
        return
    fi
    test ! -e "$J/fit48/$stage.done"
    local part i
    local dest="$w/results/clean_train/$head"
    for part in {1..8};do
        if [[ -s "$dest/update_8/summary.json" ]];then break;fi
        local done_before=0
        for i in {1..8};do if [[ -s "$dest/update_$i/summary.json" ]];then done_before=$i;fi;done
        echo "$(date -u +%FT%TZ) train $ds $head phase $part after $done_before"
        guard
        sha256sum -c --quiet runtime.sha256
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu "$J/work46.py" train "$arm" "$seed" --seconds 5400 </dev/null
        test -s "$dest/update_$((done_before+1))/summary.json"
        cpu -m swarm.clean_train check "$arm" "$seed"
    done
    test -s "$dest/update_8/summary.json"
    guard
    sha256sum -c --quiet runtime.sha256
    local rc=0
    cpu train/verify_train.py --out "$w/checks/$head.json" || rc=$?
    test "$rc" = 0 || test "$rc" = 2 || exit "$rc"
    cpu "$receipt" "$ds" "$head"
}
count=0
while read -r ds arm seed <&9;do
    case "$stage/$ds" in
        wiki/wiki|rest/musique|rest/hotpot) ;;
        *) continue;;
    esac
    decision=$(cpu "$receipt" --decision "$ds")
    if [[ "$decision" = pass ]];then
        run_job "$ds" "$arm" "$seed"
        count=$((count+1))
    else
        test "$decision" = ineligible
        echo "ineligible at dev $ds $arm $seed"
    fi
done 9<"$J/jobs.txt"
guard
cd "$J"
cpu "$receipt" --seal "$stage" "$count"
sha256sum -c --quiet "fit48/$stage.done"
echo "$(date -u +%FT%TZ) complete fit48 $stage verified $count training runs"
