"""Read only job progress. Never reads scores or raw model outputs."""
from pathlib import Path
from datetime import datetime,timezone
import json,shutil
import subprocess
import sys
def summary():
    q=Path("queue")
    ledger=Path("logs/ledger.jsonl")
    entries=[json.loads(s) for s in ledger.read_text().splitlines() if s.endswith("}")] if ledger.exists() else []
    proc={}
    for key in ("probe","first","study"):
        pid=q/(key+".running")
        code=q/(key+".exit")
        proc[key]=("running" if Path("/proc/"+pid.read_text().strip()).is_dir() else "stale") if pid.exists() else ("exit "+code.read_text().strip() if code.exists() else "unstarted")
    log=Path(entries[-1]["log"]) if entries and entries[-1]["event"]=="lease_requested" else Path("logs/first.log" if proc["first"]=="running" else "logs/study.log")
    events=[(x["utc"],x["event"],x.get("run",""),x.get("error","")) for x in entries if x["event"] in ("incomplete","complete","generation_complete")]
    tr=Path("results/clean_train")
    ev=Path("results/eval")
    n=len(list(tr.glob("*/update_*/summary.json")))
    held={p.parent.name:len(list((p.parent/"batches").glob("*.json"))) for p in ev.glob("*/plan.json")}
    active=[str(p.parent) for p in tr.glob("*/update_*/rollout.json") if not (p.parent/"summary.json").exists() and not (p.parent/"summary.json.gz").exists()]
    result={"utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),"queue":proc,
            "gpu":subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader"),
            "free_gib":round(shutil.disk_usage('.').free/2**30,3),"updates":n,"train_steps":8*n,
            "rollouts_in_committed_updates":64*n,"adapters":len(list(tr.glob("*/update_8/summary.json"))),
            "eval_arms":len(list(ev.glob("*/generated.json"))),"eval_batches":held,"scored":len(list(ev.glob("*/scores.json"))),
            "uncommitted":active,"alerts":events[-6:],"current_log":str(log)}
    if log.exists():
        result["log_age_s"]=round(datetime.now(timezone.utc).timestamp()-log.stat().st_mtime)
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-4096))
            result["tail"]=[x[:190] for x in f.read().decode(errors="replace").splitlines()[-3:] if x]
    return result
if __name__=="__main__": print(json.dumps(summary(),ensure_ascii=False))
