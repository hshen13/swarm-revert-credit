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
    (cd "$job"; sha256sum -c --quiet freeze.sha256)
    echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256' | sha256sum -c --quiet
    sha256sum -c --quiet freeze.sha256
    test ! -e "$job/STOP"
}
date -u
verify
CUDA_VISIBLE_DEVICES='' "$python" -Bu "$job/run.py" check
if [[ "$1" == live ]]; then
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 6750s "$python" -Bu "$job/run.py" live
fi
date -u
