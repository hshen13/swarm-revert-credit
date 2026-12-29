"""Optional disk-bounded QA transport. Do not mix with the separate tmpfs launcher.

At a fresh private persistent QA root, python3 -B ram_plan.py prepare.
Launch bash ram_start.sh through the existing shared launcher.
No patch to the immutable sources. CPU-side persistence is the only difference.
An interrupted seed has no durable Adam state and MUST restart from update one
in a fresh run directory after preserving the previous attempt.
"""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from prepare import read, require, sha

ROOT = Path("/workspace/arr_swarm/rounds/coop_20261226/qa")
FLOOR = 40 * 2**30
LIMIT = 700_000_000
WEIGHTS = "adapter_model.safetensors"


def usage():
    # Ignore source links and account for our own transient hardlinks only once.
    seen=set()
    total=0
    for d,_,files in os.walk("."):
        for name in files:
            try:
                p=Path(d)/name
                if p.is_symlink(): continue
                st=p.stat()
            except FileNotFoundError:
                continue
            identity=(st.st_dev,st.st_ino)
            if identity not in seen:
                total+=getattr(st,"st_blocks",(st.st_size+511)//512)*512
                seen.add(identity)
    return total


def reserve(extra):
    require(Path.cwd()==ROOT and not Path("STOP").exists(),"wrong runtime or STOP")
    free=shutil.disk_usage("/").free
    used=usage()
    require(free >= FLOOR + extra + 32_000_000 and used + extra < LIMIT,
            f"disk reserve: available {free}, QA {used}, forecast {extra}")


def compress(folder, files):
    for name,signature in files.items():
        p=folder/name
        require(p.parent==folder and p.resolve()==p and p.suffix==".json" and
                sha(p)==signature,"unverified training trace")
        if p.stat().st_size<32000: continue
        out=p.with_suffix(".json.gz")
        require(not out.exists(),"refuse to replace archived trace")
        tmp=out.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(p.read_bytes(),compresslevel=5,mtime=0))
        require(hashlib.sha256(gzip.decompress(tmp.read_bytes())).hexdigest()==signature,
                "compression readback failed")
        tmp.replace(out)
        require(sha(p)==signature,"changed trace before compaction")
        p.unlink()


def linked_copy(src,dst):
    # The original evaluator asks for exactly these two staging files.
    src,dst=Path(src),Path(dst)
    require(src.resolve().parent.parent.parent==ROOT/"adapters/clean_train" and
            src.parent.name=="update_8" and src.name==dst.name and not src.is_symlink()
            and ROOT/"results/eval" in dst.resolve().parents,"unexpected staging copy")
    if src.name=="adapter_config.json":
        return shutil.copyfile(src,dst)
    require(src.name==WEIGHTS and not dst.exists(),"unexpected staging artifact")
    os.link(src,dst)
    require(os.path.samefile(src,dst),"hardlink mismatch")
    return dst


def configure_storage(m):
    # Exercise the original PEFT writer, torch serializer, Adam readback, step checks
    # and all original tensor hashes. The optimizer's serialized bytes live in RAM.
    import torch
    from safetensors import safe_open
    import verify_exports
    from run_qa import save

    state={}
    original_export=m.a19.qwen_serving_adapter
    original_update=m.update

    def store(trainer,target,step):
        reserve(130_000_000)
        m.ensure_scope(target).mkdir(parents=True,exist_ok=True)
        trainer[0].save_pretrained(target,safe_serialization=True)
        files={}
        if step<m.N_UPDATES:
            buf=io.BytesIO()
            torch.save(trainer[1].state_dict(),buf)
            buf.seek(0)
            check=torch.load(buf,map_location="cpu",weights_only=True)
            require(check["state"] and
                    all(float(s["step"])==step*m.N_STEPS for s in check["state"].values()),
                    "Adam serialization did not retain expected steps")
            state[step]=buf
            files["optimizer.pt"]=hashlib.sha256(buf.getbuffer()).hexdigest()
        cfg=read(target/"adapter_config.json")
        require(cfg["r"]==16 and cfg["lora_alpha"]==32 and cfg["lora_dropout"]==0,"LoRA changed")
        with safe_open(target/WEIGHTS,framework="pt") as f:
            require(len(f.keys())==256 and all(torch.isfinite(f.get_tensor(k)).all().item() for k in f.keys()),
                    "invalid adapter")
        for name in ("adapter_config.json",WEIGHTS):
            files[name]=sha(target/name)
        return files

    def verify(checkpoints,summary):
        step=summary["step"]
        dst=m.ensure_scope(checkpoints/f"update_{step}")
        actual={n:(hashlib.sha256(state[step].getbuffer()).hexdigest() if n=="optimizer.pt" else sha(dst/n))
                for n in m.checkpoint_files(step)}
        require(summary["checkpoint"]==actual,"checkpoint bytes changed")

    def export(target):
        reserve(130_000_000)
        out=original_export(target)
        report=verify_exports.verify(Path("."),target.relative_to(ROOT))
        save(Path("results/exports")/f"{target.parent.name}_{target.name}.json",report)
        # The running policy and Adam do not reload the training checkpoint.
        require(out==target/"vllm" and sha(target/WEIGHTS)==report["checkpoint_sha256"],"export drift")
        m.ensure_scope(target/WEIGHTS).unlink()
        return out

    def update(trainer,config,items,step,dest,checkpoints,previous,smoke):
        reserve(260_000_000 if step>1 else 210_000_000)
        require(not smoke and step in range(1,9),"only uninterrupted full training")
        if previous:
            verify(checkpoints,previous)
        summary=original_update(trainer,config,items,step,dest,checkpoints,previous,smoke)
        folder=dest/f"update_{step}"
        require(read(folder/"summary.json")==summary or
                read(folder/"summary.json")==json.loads(json.dumps(summary)),"uncommitted step")
        compress(folder,summary["files"])
        state.pop(step-1,None)
        print(json.dumps(dict(persistence="ram",step=step,bytes_before_prune=usage())),flush=True)
        return summary

    m.save_checkpoint=store
    m.verify_checkpoint=verify
    m.update=update
    m.a19.qwen_serving_adapter=export


def train():
    from swarm import clean_train as m
    seed=sys.argv[3]
    dst=Path("results/clean_train")/("F-RP-s"+seed)
    require(not dst.exists(), "interrupted RAM seed must be archived and retrained from scratch")
    def execute():
        configure_storage(m)
        m.main()
    m.guarded(execute)


def evaluate():
    reserve(150_000_000)
    sys.path.insert(0,str(Path("eval").resolve()))
    import run_eval
    from swarm.runtime import guarded
    run_eval.shutil=SimpleNamespace(copyfile=linked_copy)
    guarded(run_eval.main)

def driver(base):
    def replace(source,old,new):
        require(source.count(old)==1,"unexpected QA driver source: "+old)
        return source.replace(old,new)
    d=replace(base,'from prepare import CONFIG','from ram_plan import reserve\nfrom prepare import CONFIG')
    d=replace(d,'require(disk > (41.5 if same else 40.15) and shutil.disk_usage(".").free>4*GB, "preserve disk floor")',
              'reserve(0)')
    d=replace(d,'cmd=[*PY,"-m","swarm.clean_train","train","F-RP"', 'cmd=[*PY,"ram_plan.py","train","train","F-RP"')
    d=replace(d,'[*PY,"eval/run_eval.py"', '[*PY,"ram_plan.py","evaluate"')
    d=replace(d,'if training: audit_exports(run)', '# This variant verifies serving tensors synchronously.')
    d=replace(d,'        start=progress()', '''        start=progress()
        if training:
            require(start==0 and not (T/run).exists(),"interrupted seed requires manual archival and full rerun")
            reserve(390_000_000)
        else:
            reserve(150_000_000)''')
    d=replace(d,'        end=progress()', '''        end=progress()
        if training and not marker.exists():
            record("incomplete_ram_seed",tag=tag,rc=rc,progress=end)
            raise RuntimeError("RAM checkpoint expired, preserve this attempt before retraining the entire seed")''')
    compile(d,"ram_driver.py","exec")
    return d


def check():
    import torch
    from safetensors.torch import save_file
    import verify_exports
    from swarm import clean_train as m
    # Verify the transport itself on a tiny CPU model and one real Adam state.
    reserve(5_000_000)
    with tempfile.TemporaryDirectory(dir=ROOT/"adapters/clean_train") as tag:
        folder=Path(tag)
        original=m.save_checkpoint
        original_export=m.a19.qwen_serving_adapter
        configure_storage(m)
        param=torch.nn.Parameter(torch.ones(4))
        opt=torch.optim.AdamW([param],lr=2e-5)
        for _ in range(8):
            param.grad=torch.ones_like(param)
            opt.step()
        class Tiny:
            def save_pretrained(self,path,safe_serialization):
                require(safe_serialization,"unsafe test")
                (path/"adapter_config.json").write_text('{"r":16,"lora_alpha":32,"lora_dropout":0}')
                save_file({f"base_model.model.model.layers.{i}":torch.ones(4)*i for i in range(256)},path/WEIGHTS)
        model=(Tiny(),opt)
        conventional=original(model,folder/"test",1)
        checkpoint=m.save_checkpoint(model,folder/"update_1",1)
        m.verify_checkpoint(folder,dict(step=1,checkpoint=checkpoint))
        require(not (folder/"update_1/optimizer.pt").exists() and checkpoint[WEIGHTS]==conventional[WEIGHTS],
                "CPU storage mismatch")
        export=original_export(folder/"update_1")
        require((export/WEIGHTS).is_file(),"serving adapter missing")
        altered=dict(checkpoint)
        altered["optimizer.pt"]="0"*64
        try:
            m.verify_checkpoint(folder,dict(step=1,checkpoint=altered))
        except RuntimeError:
            pass
        else:
            raise RuntimeError("forged checkpoint accepted")
        final=m.save_checkpoint(model,folder/"update_8",8)
        require("optimizer.pt" not in final,"optimizer in final model")
        with tempfile.TemporaryDirectory(dir=ROOT/"results/eval") as staging:
            for n in final:
                linked_copy(folder/"update_8"/n,Path(staging)/n)
            original_export(Path(staging))
            require(sha(Path(staging)/WEIGHTS)==final[WEIGHTS],"staging modified weights")
        require(sha(folder/"update_8"/WEIGHTS)==final[WEIGHTS],"staging failed to preserve checkpoint")
        trace=folder/"x.json"
        trace.write_bytes(b"0"*50000)
        compress(folder,{"x.json":sha(trace)})
        require(not trace.exists() and gzip.decompress((folder/"x.json.gz").read_bytes())==b"0"*50000,
                "trace round trip")
    print("PASS CPU adapter, Adam, trace and staging tests")


def prepare():
    require(not Path("freeze.sha256").exists(),"already frozen")
    for name,text in {
        "ram_driver.py":driver(Path("run_qa.py").read_text()),
        "ram_start.sh":'''#!/bin/bash
set -eo pipefail
sha256sum --quiet -c freeze.sha256
source ./environment.sh
exec "$python" -Bu ram_driver.py
'''}.items():
        path=Path(name)
        if not path.exists():
            path.write_text(text)
        require(path.read_text()==text,"existing file changed: "+name)
    subprocess.run(["bash","-c",'''set -eo pipefail
source ./environment.sh
export CUDA_VISIBLE_DEVICES=''
test -s PLAN.md
python3 -B prepare.py stage
mkdir -p adapters/clean_train
"$python" -B repair/patch.py --apply
"$python" -B repair/test_repair.py
"$python" -B ram_plan.py check
"$python" -B prepare.py freeze
"$python" -Bu ram_driver.py --check
sha256sum freeze.sha256
'''],check=True)


if __name__=="__main__":
    require(__debug__ and Path.cwd()==ROOT and Path(__file__).resolve()==ROOT/"ram_plan.py","wrong RAM runtime")
    mode=sys.argv.pop(1)
    {"prepare":prepare,"check":check,"train":train,"evaluate":evaluate}[mode]()
