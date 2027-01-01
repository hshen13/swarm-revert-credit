#!/bin/bash
set -eo pipefail
umask 077
J=$(pwd -P)
test "$J" = /workspace/arr_swarm/rounds/extend46
R=/dev/shm/arr_swarm_extend46
while test ! -s queue/wiki50.exit;do test ! -e STOP;sleep 50;done
test "$(cat queue/dev46.exit)" = 0
test "$(cat queue/wiki50.exit)" = 0
sha256sum -c --quiet fit50/wiki.done fit50/locked.sha256
exec 8>"$J/owner.lock"
flock -n 8
test ! -e STOP
sha256sum -c --quiet train46.sha256 dev46.done cal47/locked.sha256
mkdir -p "$J/cal47/dev"
check(){
    (cd "$J";test ! -e STOP;sha256sum -c --quiet dev46.sha256 train46.sha256 dev46.done cal47/locked.sha256 fit50/locked.sha256 fit50/wiki.done)
    test "$(df -B1 --output=avail "$J"|tail -1)" -gt 40400000000
    test "$(df -B1 --output=avail "$R"|tail -1)" -gt 4294967296
}
run(){
    local model=$1 ds=$2 base=$1-$2
    check
    local target
    target=$(CUDA_VISIBLE_DEVICES='' "$python" -B - "$J/dev/$base" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads(p.with_suffix(".json").read_bytes())
assert a["model"]+"-"+a["dataset"]==p.name and a["n"]==50
assert p.with_suffix(".status").read_text().strip()==("pass" if a["passed"] else "ineligible")
cut=any(20*a["truncation"][k]["cut"]>=a["truncation"][k]["n"] for k in ("final","all"))
assert a["passed"]==(10<=a["correct"]<=40 and not cut)
print(int(cut))
PY
    )
    if [[ $target = 0 ]];then
        echo "skip $base already within original limits"
        return
    fi
    test "$target" = 1
    local out="$R/dev47/$base"
    local opts=(--dev --dataset "$ds" --model "$model" --out "$out")
    export TMPDIR="$R/tmp" PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export RAYON_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
    check
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$J/cal47/dev47.py" "${opts[@]}" --check
    if [[ ! -e "$out/blind.json" ]];then
        test ! -e "$out/receipt.json"
        test ! -e "$J/cal47/dev/$base.json"
        test ! -e "$J/cal47/dev/$base.status"
        test ! -e "$J/cal47/dev47.done"
        echo "$(date -u +%FT%TZ) generate dev $base"
        bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 20s 2400s "$python" -Bu "$J/cal47/work47.py" dev "${opts[@]}" </dev/null
    fi
    check
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$J/cal47/dev47.py" "${opts[@]}" --verify
    local rc=0
    CUDA_VISIBLE_DEVICES='' "$python" -Bu "$J/cal47/devscore47.py" --dataset "$ds" --model "$model" --predictions "$out" --out "$J/cal47/dev/$base.json" || rc=$?
    [[ $rc == 0 || $rc == 2 ]] || exit "$rc"
    CUDA_VISIBLE_DEVICES='' "$python" -B - "$J/cal47/dev/$base" "$rc" <<'PY'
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
    (cd "$J";CUDA_VISIBLE_DEVICES='' "$python" -B fit50/receipt50.py --review wiki)
    if [[ -e "$J/cal47/dev47.done" ]];then
        (cd "$J";sha256sum -c --quiet cal47/dev47.done)
    fi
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
seal=$(sha256sum fit50/locked.sha256 fit50/wiki.done cal47/locked.sha256 dev46.done cal47/dev/*.json cal47/dev/*.status)
if [[ -e cal47/dev47.done ]];then
    test "$(cat cal47/dev47.done)" = "$seal"
else
    (set -C;printf '%s\n' "$seal" >cal47/dev47.done)
fi
sha256sum -c --quiet cal47/dev47.done
