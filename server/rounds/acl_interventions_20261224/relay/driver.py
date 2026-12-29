"""Orchestrate a bounded sequence of leases. Never expose scored held results to the GPU loop."""
import fcntl
import hashlib
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from datetime import datetime, timezone

ROOT = Path.cwd()
T = Path("results/clean_train")
A = Path("adapters/clean_train")
E = Path("results/eval")
SPLIT = "plan/clean/split.json"
REPO = "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ARMS = ["S","F-CS","F-GS","BL-SHARP","BL-CCPO","BL-LEAD-8"]
TRAINED = [arm+"-s"+str(i) for i in (1,2,3) for arm in ARMS]
SINGLES = [mode+"-"+str(cap) for mode in ("direct","default","thinking")
           for cap in (512 if mode=="direct" else 1024,4096,8192)]
ALL = TRAINED+["base"]+SINGLES
PY = [sys.executable,"-Bu"]
GIB = 1024**3
def require(b,msg):
    if not b: raise RuntimeError(msg)
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
def record(event,**fields):
    text=json.dumps(dict(event=event,utc=now(),free_GiB=round(shutil.disk_usage(".").free/GIB,3),**fields))
    with open("logs/ledger.jsonl","a") as f:
        print(text,file=f,flush=True)
    print(text,flush=True)
def read(p):
    return json.loads(p.read_bytes())
def guards(training=False):
    require(not Path("STOP").exists(),"STOP requested")
    require(shutil.disk_usage(".").free/GIB > (41.15 if training else 40.4),"disk reserve")
    sp.run(["sha256sum","--quiet","-c","frozen.sha256","analysis.sha256"],check=True)
    require(Path("results/probe/synthetic.json").is_file() and Path("queue/probe.exit").read_text().strip()=="0","probe failed")
def compact(run):
    """Only compress completed trajectories after checking original AND decompressed digests."""
    root=T/run
    cfg=read(root/"config.json")
    digest=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
    for i in range(1,9):
        folder=root/f"update_{i}"
        summary=read(folder/"summary.json")
        require(summary["config_digest"]==digest and summary["step"]==i and len(summary["optimizer_steps"])==8,"bad update")
        if i==8:
            for filename,h in summary["checkpoint"].items():
                require(hashlib.sha256((A/run/"update_8"/filename).read_bytes()).hexdigest()==h,"bad adapter")
        for filename,h in summary["files"].items():
            path=folder/filename
            require(path.resolve()==ROOT/path and (ROOT/folder) in path.resolve().parents and path.suffix==".json","untrusted path")
            dest=path.with_suffix(".json.gz")
            if path.exists():
                data=path.read_bytes()
                require(hashlib.sha256(data).hexdigest()==h,"raw trace mismatch")
                if len(data)<32000: continue
                if not dest.exists():
                    tmp=dest.with_suffix(".partial")
                    tmp.write_bytes(gzip.compress(data,compresslevel=5,mtime=0))
                    tmp.replace(dest)
            require(hashlib.sha256(gzip.decompress(dest.read_bytes())).hexdigest()==h,"compression mismatch")
            if path.exists(): path.unlink()
    record("training_verified",run=run)
def evaluation(run):
    cmd=[*PY,"eval/run_eval.py","--arm",run,"--out",str(E/run),"--split",SPLIT,"--batch-size","8"]
    if run in TRAINED: cmd+=["--checkpoint",str(A/run/"update_8")]
    return cmd
def job(run,training):
    tag=("train_" if training else "eval_")+run
    if training:
        marker=T/run/"update_8/summary.json"
        arm,seed=run.rsplit("-s",1)
        cmd=[*PY,"-m","swarm.clean_train","train",arm,seed,"--seconds","6200","--split",SPLIT]
        def progress(): return len(list((T/run).glob("update_*/summary.json")))
    else:
        marker=E/run/"generated.json"
        cmd=evaluation(run)
        def progress(): return len(list((E/run/"batches").glob("*.json")))
    stalled=0
    for _ in range(12):
        if marker.is_file():
            if training: compact(run)
            else: require(read(marker)["n"]==300,"incomplete")
            return
        guards(training)
        start=progress()
        log=Path("logs")/(tag+f"_{time.time_ns()}.log")
        actual=["bash","/workspace/arr_sd_shared/fetch_then_run.sh",REPO,"timeout","-k","20s","7040s",*cmd]
        record("lease_requested",tag=tag,log=str(log),progress=start,cmd=actual)
        with log.open("x") as output:
            env={**os.environ,"MAX_TRIES":"1"}
            if training: env.update(PYTHONHASHSEED="0",CUBLAS_WORKSPACE_CONFIG=":4096:8")
            rc=sp.run(actual,stdout=output,stderr=sp.STDOUT,env=env).returncode
        end=progress()
        record("lease_returned",tag=tag,rc=rc,progress=end)
        if Path("STOP").exists(): raise SystemExit("STOP")
        if rc not in (0,124,137) and not marker.exists():
            raise RuntimeError(f"{tag} exit {rc}, inspect {log}")
        stalled=stalled+1 if end==start else 0
        require(stalled<2 or marker.exists(),"no progress in two leases")
    raise RuntimeError("lease count exceeded: "+tag)
def cpu(*cmd):
    sp.run([*cmd],env={**os.environ,"CUDA_VISIBLE_DEVICES":""},check=True)
def finish():
    guards()
    require({p.parent.name for p in E.glob("*/generated.json")}==set(ALL),"unexpected runs")
    for run in ALL:
        require(read(E/run/"generated.json")["n"]==300,"partial evaluation")
    receipt = Path("results/blind_receipt.json")
    inventory = sp.check_output([*PY,"blind_audit.py","--complete","--batch-invariant","0"],
                                env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    summary = json.loads(inventory)
    require(summary["complete_arms"]==28 and summary["verified_rows"]==8400,"blind audit failed")
    if receipt.exists(): require(receipt.read_bytes()==inventory,"pre-score receipt changed")
    else:
        with receipt.open("xb") as f:
            f.write(inventory)
            f.flush()
            os.fsync(f.fileno())
    record("generation_complete",runs=len(ALL),receipt_sha256=hashlib.sha256(inventory).hexdigest())
    cpu(*PY,"train/verify_train.py","--out","results/verify_training.json")
    for run in ALL: cpu(*evaluation(run),"--score-only")
    for series in (SINGLES[:3],SINGLES[3:6],SINGLES[6:]):
        cpu(*PY,"eval/compare_caps.py","--runs",*[str(E/x) for x in series],"--out",
             "results/paired_"+series[0].split("-")[0]+".json")
    cpu(*PY,"eval/verify_runs.py","--runs",str(E),"--split",SPLIT,"--out","results/verify.json")
    cpu(*PY,"analysis.py")
    record("complete")
def main():
    require(ROOT.name=="clean_qa_20261221","wrong root")
    with open("queue/study.lock","a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record("start",script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        while Path("queue/first.running").exists():
            os.kill(int(Path("queue/first.running").read_text()),0)
            time.sleep(8)
        guards()
        failures=[]
        seen=set()
        for run in [TRAINED[0],"base",*SINGLES[:6],*TRAINED[1:6],*SINGLES[6:],*TRAINED[6:]]:
            try:
                if run in TRAINED:
                    arm=run.rsplit("-s",1)[0]
                    if arm in seen: continue
                    job(run,True)
                job(run,False)
            except RuntimeError as ex:
                if Path("STOP").exists() or "disk reserve" in str(ex): raise
                record("incomplete",run=run,error=str(ex))
                failures.append(run)
                if run in TRAINED: seen.add(arm)
                if len(failures)>=3: raise
        require(not failures,"incomplete arms "+repr(failures))
        finish()
if __name__=="__main__":main()
