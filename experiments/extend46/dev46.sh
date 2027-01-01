#!/bin/bash
set -eo pipefail
umask 077
J=$(pwd -P)
test "$J" = /workspace/arr_swarm/rounds/extend46
R=/dev/shm/arr_swarm_extend46
while test ! -e queue/relay46.exit;do test ! -e STOP;sleep 45;done
exec 8>"$J/owner.lock"
flock -n 8
mkdir -p "$J/dev"
check(){
    (cd "$J";test ! -e STOP;sha256sum -c --quiet dev46.sha256)
    test "$(df -B1 --output=avail "$J"|tail -1)" -gt 40400000000
    test "$(df -B1 --output=avail "$R"|tail -1)" -gt 4294967296
}
run(){
    local model=$1 ds=$2 base=$1-$2
    local out="$R/dev/$base"
    local opts=(--dev --dataset "$ds" --model "$model" --out "$out")
    export TMPDIR="$R/tmp" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
    check
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$J/second/dev46.py" "${opts[@]}" --check
    if [[ ! -e "$out/blind.json" ]];then
        echo "$(date -u +%FT%TZ) generate dev $base"
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 2400s "$python" -Bu "$J/work46.py" dev "${opts[@]}" </dev/null
    fi
    check
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$J/second/dev46.py" "${opts[@]}" --verify
    local rc=0
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$J/learning/devscore46.py" --dataset "$ds" --model "$model" --predictions "$out" --out "$J/dev/$base.json" || rc=$?
    [[ $rc == 0 || $rc == 2 ]] || exit "$rc"
    CUDA_VISIBLE_DEVICES='' "$python" -B - "$J/dev/$base" "$rc" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
r=json.loads(p.with_suffix('.json').read_bytes())
expected=(.2<=r['em']<=.8 and all(r['truncation'][k]['cut_rate']<.05 for k in ('all','final')))
assert expected==r['passed']==(sys.argv[2]=='0')
line='pass\n' if expected else 'ineligible\n'
flag=p.with_suffix('.status')
if flag.exists():assert flag.read_text()==line
else:flag.write_text(line)
print('dev',p.name,line.strip(),r['em'],flush=True)
PY
}
(
    source ../acl_interventions_20261224/relay/environment.sh
    echo '880b6d40a42d1861655a7ac14c09cbbc587400a48abcd9892f8b9449933cfc18  freeze.sha256'|sha256sum -c --quiet
    sha256sum -c --quiet freeze.sha256
    for ds in musique hotpot wiki;do run qwen "$ds";done
)
if [[ -f "$J/mini.ready" ]];then
    (
        source ../clean_qa_20261221/environment.sh
        cd "$J";sha256sum -c --quiet mini.ready
        w="$R/fit/mini"
        cd "$w"
        sha256sum -c --quiet runtime.sha256
        export PYTHONPATH="$w/code:$root/code:$root/code/tests"
        repo=openbmb/MiniCPM5-2B@42433e90dad95123ab87729fd7011e7110629556
        run mini musique
    )
fi
check
cd "$J"
sha256sum dev46.sha256 dev/*.json dev/*.status >dev46.done
sha256sum -c --quiet dev46.done
