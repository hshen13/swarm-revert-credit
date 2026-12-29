#!/bin/bash
set -eo pipefail
umask 077
job=$(pwd -P)
source ../acl_interventions_20261224/relay/environment.sh
export TMPDIR=/dev/shm/arr_swarm_cross35
mkdir -p "$TMPDIR"
exec 9>"$job/owner.lock"
flock -n 9
verify() {
    (cd "$job"; sha256sum -c --quiet freeze.sha256 follow.sha256)
    echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256' | sha256sum -c --quiet
    sha256sum -c --quiet freeze.sha256
    test ! -e "$job/STOP"
}
date -u
verify
cpu() { verify; CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/follow.py" "$1"; }
cpu check
for mode in read solo; do
    if [[ ! -e "$job/out/$mode.json" ]]; then
        verify
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu "$job/follow.py" "$mode"
    fi
    date -u
done
cpu seal
cpu grade
verify
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/analyze.py" "$job/out/hotpot.json" "$job/out/wiki.json" "$job/out/summary.json"
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/verify.py" "$job/out/summary.json"
( cd "$job/out"; sha256sum receipt.json summary.json )
date -u
