#!/bin/bash
set -eo pipefail
if [[ "$1" == chain ]]; then
    while [[ -f queue/qa35.running || -f queue/read35.running ]]; do
        test ! -e STOP
        if [[ -f out/solo.json && -f out/read.json ]]; then break; fi
        sleep 25
    done
fi
umask 077
job=$(pwd -P)
source ../acl_interventions_20261224/relay/environment.sh
export TMPDIR=/dev/shm/arr_swarm_cross35
mkdir -p "$TMPDIR"
exec 9>"$job/allocation.lock"
flock -n 9
verify() {
    (cd "$job"; sha256sum -c --quiet freeze.sha256)
    echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256' | sha256sum -c --quiet
    sha256sum -c --quiet freeze.sha256
    test ! -e "$job/STOP"
}
date -u
verify
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/allocation.py" check
if [[ "$1" != check ]]; then
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu "$job/allocation.py" gpu
    verify
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/allocation.py" seal
fi
date -u
