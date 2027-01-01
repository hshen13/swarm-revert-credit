#!/bin/bash
set -eo pipefail
umask 077
job=$(pwd -P)
test "$job" = /workspace/arr_swarm/rounds/extend46
exec 8>"$job/owner.lock"
flock -n 8
test "$(cat "$job/queue/preflight46b.exit")" = 0
source ../acl_interventions_20261224/relay/environment.sh
export TMPDIR=/dev/shm/arr_swarm_extend46/tmp
export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
qmodel="$repo"
gmodel='google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475'
verify() {
    test ! -f "$job/STOP"
    (cd "$job"; sha256sum -c --quiet locked.sha256)
    echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256' |sha256sum --check --quiet
    sha256sum -c --quiet freeze.sha256
    test "$(df -B1 --output=avail "$job" |tail -1)" -gt 40400000000
    test "$(df -B1 --output=avail "$TMPDIR" |tail -1)" -gt 4294967296
}
cpu() { verify; CUDA_VISIBLE_DEVICES='' "$python" -Bu "$@"; }
generate() {
    d=$1; m=$2; f=$3
    if [ ! -f "$job/$d/out/sealed.json" ]; then
        if [ ! -f "$job/$d/out/generated.json" ]; then
            verify
            echo "$(date -u +%FT%TZ) stage $d"
            bash /workspace/arr_sd_shared/fetch_then_run.sh "$m" timeout -k 20s 6750s "$python" -Bu "$job/serve.py" "$d"
        fi
        cpu "$job/$d/$f" seal
    fi
    test -s "$job/$d/out/sealed.json"
    echo "$(date -u +%FT%TZ) sealed $d"
}
verify
generate replay "$qmodel" replay.py
generate extra "$gmodel" gemma46.py
if [ ! -s "$job/seals.sha256" ];then
    (cd "$job";sha256sum {replay,extra}/out/{generated,stack,plan,sealed}.json >seals.sha256)
fi
(cd "$job"; sha256sum -c --quiet seals.sha256)
if [ ! -f "$job/replay/out/receipt.json" ]; then cpu "$job/replay/replay.py" score; fi
if [ ! -f "$job/extra/out/receipt.json" ]; then cpu "$job/extra/gemma46.py" score; fi
cpu "$job/stats/analyze.py" "$job/replay/out/metrics.json" "$job/stats/both.json" --extra "$job/extra/out/metrics.json"
cpu "$job/stats/verify.py" "$job/stats/both.json"
verify
cd "$job"
sha256sum -c --quiet seals.sha256
sha256sum locked.sha256 seals.sha256 {replay,extra}/out/{metrics,receipt}.json stats/both.json > finished.sha256
sha256sum -c --quiet finished.sha256
date -u
