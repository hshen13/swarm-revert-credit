#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 7>"$job/domain.lock"
flock -n 7
verify() {
    test ! -e "$job/STOP" && test ! -e "$job/../STOP" || exit 70
    (cd "$job";sha256sum --check --quiet train.sha256)
    (cd "$job/..";sha256sum --check --quiet freeze.sha256 follow.sha256 team.sha256)
    test "$(df -B1 --output=avail "$job" | tail -1)" -gt 40400000000
    test "$(df -B1 --output=avail "$ram" | tail -1)" -gt 5500000000
}
verify
if [[ "$1" == queue ]]; then
   echo "Holding until frozen QA and allocation inference have released the accelerator"
   while [[ ! -e "$job/../out/solo.json" || ! -e "$job/../out/read.json" || ! -e "$job/../allocation/out/allocation.json" ]]; do
       test ! -e "$job/STOP" && test ! -e "$job/../STOP" || exit 70
       sleep 60
   done
fi
run_one() {
    local ds=$1 arm=$2 seed=$3
    local h="$arm-s$seed"
    verify
    choose "$ds"
    local out="$job/$ds"
    mkdir -p "$out/reports"
    echo "$(date -u +%FT%TZ) checking $ds $h"
    CUDA_VISIBLE_DEVICES='' "$python" -Bu -m swarm.clean_train check "$arm" "$seed"
    if [[ -s "$out/verified/$h.json" ]];then
        CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/snapshot.py" "$ds" "$h"
        return
    fi
    local log="$work/results/clean_train/$h"
    for ticket in {1..8};do
        if [[ -e "$log/update_8/summary.json" ]];then break;fi
        local before=0
        for i in {1..8};do if [[ -s "$log/update_$i/summary.json" ]];then before=$i;fi;done
        verify
        echo "$(date -u +%FT%TZ) train $ds $h after $before"
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu -m swarm.clean_train train "$arm" "$seed" --seconds 5800
        test -s "$log/update_$((before+1))/summary.json"
        CUDA_VISIBLE_DEVICES='' "$python" -Bu -m swarm.clean_train check "$arm" "$seed"
    done
    test -s "$log/update_8/summary.json"
    local status=0
    CUDA_VISIBLE_DEVICES='' "$python" -Bu train/verify_train.py --out "$out/reports/$h.json" || status=$?
    if [[ "$status" != 0 && "$status" != 2 ]];then echo "Verification returned $status";exit "$status";fi
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/snapshot.py" "$ds" "$h"
    date -u
}
for seed in 1 2 3; do
  for ds in hotpot wiki; do
    case "$seed" in
      1) methods='S F-CS F-GS';;
      2) methods='F-CS F-GS S';;
      3) methods='F-GS S F-CS';;
    esac
    for arm in $methods;do run_one "$ds" "$arm" "$seed";done
  done
done
for ds in hotpot wiki;do
   choose "$ds"
   CUDA_VISIBLE_DEVICES='' "$python" -Bu train/verify_train.py --out "$job/$ds/reports/final.json"
done
verify
echo "$(date -u +%FT%TZ) 18 trajectories verified"
cd "$job"
sha256sum {hotpot,wiki}/verified/*.json {hotpot,wiki}/reports/final.json > completed.sha256
