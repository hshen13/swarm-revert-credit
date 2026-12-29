#!/bin/bash
set -eo pipefail
umask 077
job=$(cd "$(dirname "$0")" && pwd -P)
exec 8>"$job/target.lock"
flock -n 8
if [[ "$1" == queue ]]; then
    echo "Waiting for all 18 verified checkpoints."
    while [[ ! -s "$job/completed.sha256" ]];do
        test ! -e "$job/STOP";test ! -e "$job/../STOP";sleep 90
    done
fi
source "$job/../../acl_interventions_20261224/relay/environment.sh"
export TMPDIR=/dev/shm/arr_swarm_cross35/fit36/tmp
mkdir -p "$TMPDIR"
verify() {
   test ! -e "$job/STOP";test ! -e "$job/../STOP"
   (cd "$job"; sha256sum -c --quiet train.sha256 evaluation.sha256)
   (cd "$job/..";sha256sum --check --quiet freeze.sha256 follow.sha256)
   echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256' | sha256sum --check --quiet
   sha256sum -c --quiet freeze.sha256
}
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/targets.py" "$1" "$2"; }
verify
for ds in hotpot wiki;do cpu check "$ds";done
if [[ "$1" == check ]];then exit 0;fi
(cd "$job";sha256sum --check --quiet completed.sha256)
for ds in hotpot wiki;do cpu bind "$ds";done
for phase in live read;do
    for ds in hotpot wiki;do
        verify
        if [[ ! -s "$job/$ds/target/$phase.json" ]];then
            date -u
            bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu "$job/targets.py" "$phase" "$ds"
        fi
    done
done
for ds in hotpot wiki;do verify;cpu seal "$ds";done
for ds in hotpot wiki;do verify;cpu grade "$ds";done
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
"$python" -Bu ../analyze.py hotpot/target/metrics.json wiki/target/metrics.json summary.json
"$python" -Bu ../verify.py summary.json
"$python" -Bu compare.py ../out/hotpot.json hotpot/target/metrics.json ../out/wiki.json wiki/target/metrics.json comparison.json
"$python" -Bu compare.py --verify comparison.json
sha256sum summary.json comparison.json {hotpot,wiki}/target/receipt.json > finished.sha256
date -u
