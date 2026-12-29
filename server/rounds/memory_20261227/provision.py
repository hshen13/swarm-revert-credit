"""Isolate a fixed evaluation-only tree. Only visible held inputs are copied."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

SOURCE = Path("/workspace/arr_swarm/rounds/clean_qa_20261221")
HUB = Path("/workspace/.hf_home/hub/models--Qwen--Qwen3.5-9B/snapshots")
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SPLIT = "plan/clean/split.json"
RAW = "data/raw/musique_train.jsonl"
QUAL = "results/adapter_a42/qwen35_9b/summary.json"
PINS = {
    "frozen.sha256":"68673045c6fe3495a4df1a1fc872a2727878b6e028fdbfca8790bf40336ed63f",
    "analysis.sha256":"b033038ffd4b83458e74c948bcb3fb0d94a0528577d064cbaa5af83ca569104d",
}
EXTRA = {
    "plan/rubrics/derived.json":"c3f0805d6f82d2a01f8d1d9da1ae0d73597bac7fa139476d1a4699aa9e017cc8",
    "plan/rubrics/draft.json":"a5dc187cdfc31e7143d7ca92ec7f86a64cfd4284c039bf29d4bfe76369bd0d37",
    "plan/models.json":"77f03f89baa3219f8cd8ffcd25c1c1a41970b42f5cff442c3289f7cc9dd1d517",
    "plan/a27_models.json":"b2361afe4f8b0fb0993ad026697e5aa37c1fe35a4d2335cae54b80c3ffc7cbae",
    "plan/smoke_v3.json":"e3cec8ea417edbea9b71a8cb493d6472f6aeea35e7f2610318006070064c2e46",
    "plan/train_v4pp.json":"4d5de904bd7a2480cf630da3e484212625d9543da826ad67d1479fce9d802a69",
    "plan/smoke_v4pp.json":"ccc6376e02435678c1cdd2db25a905357a63f07a04d7f7a26cd76efd381a651f",
    QUAL:"c0a603992f4bd0935df39e5eeff12dc9ee2eb919733971018d81cf377884da6e",
}
def require(test, message):
    if not test:
        raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def install(name, expected):
    """Only materialize the files explicitly needed at this phase."""
    dst = Path(name)
    require(not dst.is_symlink() and dst.resolve()==Path.cwd()/dst, f"unexpected path {dst}")
    if dst.exists():
        require(sha(dst)==expected,f"changed file {dst}")
        return
    data=(SOURCE/dst).read_bytes()
    require(hashlib.sha256(data).hexdigest()==expected,f"unrecognized source {dst}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix(dst.suffix+".install")
    tmp.write_bytes(data)
    tmp.replace(dst)
ROOT=SOURCE.parent/"memory_20261227"
TMP=Path("/dev/shm/memory_20261227")
IN_SHA="5a98c1f8697471b27c44aafe99401bdaedcbef484997fa4ea7636b8cd00877ff"
ORDER="598dccfb16ce25b43fba3db57c9ffe87b08530683bb2bf73e3a21ec05cc67005"
ANS_SHA="153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2"
SPLIT_SHA="e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
FREEZE=Path("freeze.sha256")
POLICIES=['base','S-s1','F-CS-s1','S-s2','F-CS-s2','S-s3','F-CS-s3']
def adapter(a):
    return SOURCE/'adapters/clean_train'/a/'update_8'

def guard():
    require(__debug__ and Path.cwd()==ROOT==Path(__file__).resolve().parent and (ROOT.stat().st_mode&0o077)==0,'runtime')
    require(not Path('STOP').exists() and shutil.disk_usage('/').free>40*2**30+72_000_000,'space floor or stop')
    require(TMP.resolve()==TMP and TMP.is_dir() and (TMP.stat().st_mode&0o077)==0 and TMP.stat().st_dev!=ROOT.stat().st_dev and shutil.disk_usage(TMP).free>3*2**30,'scratch unavailable')
    require(not list(Path('plan').rglob('*.labels*')),'label file in runtime')
def verify():
    guard()
    sp.run(['sha256sum','--quiet','-c',str(FREEZE)],check=True)
    require(sha(SPLIT)==SPLIT_SHA and sha('plan/clean/held.inputs.jsonl')==IN_SHA,'input integrity')
    require((HUB/REV/'tokenizer.json').is_file(),'missing revision')

def stage():
    guard()
    require(not FREEZE.exists() and not Path('results').exists(),'already staged')
    pins={k:v for k,v in EXTRA.items() if k.startswith("plan/") and 'rubric' not in k}
    needs={SPLIT,'plan/clean/held.inputs.jsonl','eval/run_eval.py','eval/clean_io.py'}
    for file,h in PINS.items():
        require(sha(SOURCE/file)==h,'legacy manifest')
        for line in (SOURCE/file).read_text().splitlines():
            dig,n=line.split('  ',1)
            if n in needs or n.startswith(('code/swarm/','code/fcg_runner/','profile04/')):
                pins[n]=dig
    require(needs<=pins.keys() and sum(s.startswith('code/swarm/') for s in pins)==147,'legacy files')
    for n,h in pins.items():
        install(n,h)
    link=Path('code/.venv')
    if not link.exists():link.symlink_to(SOURCE/'code/.venv')
    require(link.resolve()==(SOURCE/'code/.venv').resolve(),'interpreter mismatch')
    Path('profile04').mkdir(exist_ok=True)
    weights=read('weights.json')
    pinned={}
    for name in POLICIES[1:]:
        old=SOURCE/'results/eval'/name/'plan.json'
        require(sha(old)==weights[name][0],'plan mismatch '+name)
        want=read(old)['adapter']
        require(set(want)=={'adapter_config.json','adapter_model.safetensors'},'unexpected files')
        require(all(sha(adapter(name)/k)==v for k,v in want.items()),'checkpoint '+name)
        pinned[name]=want
    Path('checkpoints.json').write_bytes(json.dumps(pinned,sort_keys=True).encode())
    files=[Path(k) for k in pins]+[p for p in Path('.').iterdir() if p.is_file()]
    with FREEZE.open('x') as f:
        for p in sorted(files):
            require(not p.is_symlink() and p.is_file(),'bad pin')
            f.write(f'{sha(p)}  {p}\n')
    verify()
    for n in ('results','logs','queue'):Path(n).mkdir(exist_ok=True)
    print("frozen",len(files),sha(FREEZE),"checkpoints",len(pinned))

if __name__=='__main__':stage()
