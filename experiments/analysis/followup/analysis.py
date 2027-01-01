"""Assemble numerical replication data only after both audits."""
from pathlib import Path
import gzip
import json
import hashlib
import re
from datetime import datetime
import numpy as np
from summarize import RUNS, REF, TRAIN, analyze, require, GRID

ROOT=Path("results")
def read(p):
    p=Path(p)
    return json.loads(p.read_bytes() if p.is_file() else gzip.decompress(Path(str(p)+".gz").read_bytes()))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,obj):
    b=(json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2)+"\n").encode()
    if path.is_file():
        require(path.read_bytes()==b,"refusing to overwrite "+str(path))
    else:
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(b)
        tmp.replace(path)
def audited():
    qa=read(ROOT/"verify.json")
    tr=read(ROOT/"verify_training.json")
    require(qa["passed"] and qa["full_held_inventory"] and qa["n_held_arms"]==28
            and qa["all_held_generation_mtimes_before_scoring"],"inference audit")
    require(tr["status"]=="pass" and tr["complete_runs"]==18 and tr["verified_rollouts"]==9216
            and tr["verified_optimizer_steps"]==1152 and tr["retokenized_factual_prompts"]>0,"training audit")
    masks=read(ROOT/"masks.json")
    cl=read(ROOT/"clusters.json")
    require(sha(ROOT/"masks.json")=="9e8264c3ce7824d2a1887aef71bfb9feb54d7508009cbe8e3233c0c96acda19d" and
            sha(ROOT/"clusters.json")=="40b635b5473086c3d632dae9abd5006366bb9880f99b29e377a98b89b7d1e020","grouping drift")
    ids=read("plan/clean/split.json")["held"]
    require(cl["ids"]==masks["ids"]==ids,"mask order")
    digests={x["arm"]:x["scores_sha256"] for x in qa["runs"] if x["role"]=="held"}
    obs={"runs":{},"hops":[int(k.split(":")[1][0]) for k in ids],"clusters":cl["clusters"],"masks":masks["masks"]}
    for run in RUNS:
        p=ROOT/"eval"/run/"scores.json"
        require(sha(p)==digests[run],"score changed")
        r=read(p)
        require([x["problem"] for x in r["rows"]]==ids and r["arm"]==run and r["role"]=="held","score order")
        fields=GRID+(("unclosed_reasoning",) if run in REF else
                     ("accepted_cards","reader_calls","exact_first_wave","hop_first_wave"))
        obs["runs"][run]=[{k:x[k] for k in fields} for x in r["rows"]]
    return obs

def check_history(records):
    for name,expected in [("v2_fault",1039),("bwd_fault",5856),("sampling_fault",None)]:
        rows=[r for r in records if r["log"].startswith("archive/"+name+"/logs/")]
        require(rows and (expected is None or expected==sum(r["seconds"] for r in rows)), "incomplete "+name)
    ordered=sorted((datetime.fromisoformat(r["started"]).timestamp(),r["seconds"]) for r in records)
    require(all(t>=0 for _,t in ordered) and all(a+dt<=b for (a,dt),(b,_) in zip(ordered,ordered[1:])),
            "negative or duplicate/overlapping leases")

def gpu_holds():
    records=[]
    roots=[Path("logs"), *(Path("archive")/s/"logs" for s in ("v2_fault","bwd_fault","sampling_fault"))]
    for p in sorted(f for root in roots for f in root.glob("*.log")):
        if not p.name.startswith(("probe.","first.","train_","eval_")): continue
        start=None
        for line in p.read_text(errors="replace").splitlines():
            m=re.match(r"\[gpu_run (\S+)\] (start:|done rc=(-?\d+):)",line)
            if not m: continue
            stamp=datetime.fromisoformat(m[1].replace("Z","+00:00"))
            if m[2]=="start:":
                require(start is None,"unpaired lease start")
                start=stamp
            else:
                require(start is not None,"unpaired lease end")
                records.append(dict(log=str(p),historical=p.parent!=Path("logs"),started=start.isoformat(),seconds=(stamp-start).total_seconds(),rc=int(m[3])))
                start=None
        require(start is None,"open or truncated GPU lease log "+str(p))
    current=[r for r in records if not r["historical"]]
    require(len(current)>=47,"missing GPU logs")
    check_history(records)
    return records
def costs():
    records=gpu_holds()
    out={}
    for arm in TRAIN:
        details=[]
        for step in range(1,9):
            d=ROOT/"clean_train"/arm/f"update_{step}"
            s=read(d/"summary.json")
            cr=s["credit"] if arm.startswith("BL-") else read(d/"scores.json")["scoring"]
            keys=("prompt_tokens","completion_tokens","cached_prompt_tokens","gpu_seconds")
            details.append({"factual":{k:s["rollout_cost"][k] for k in keys},
                            "credit":{k:cr[k] for k in keys},
                            "scorer":sorted(set(cr.get("score_paths",[]))),
                            "optimizer_steps":len(s["optimizer_steps"]),
                            "zero_gradient_steps":sum(x["gradient_norm"]==0 for x in s["optimizer_steps"])})
        out[arm]=details
    return {"training":out,"leases":records,
            "archived_gpu_hours":sum(r["seconds"] for r in records if r["historical"])/3600,
            "current_gpu_hours":sum(r["seconds"] for r in records if not r["historical"])/3600,
            "reserved_gpu_hours":sum(r["seconds"] for r in records)/3600,
            "caveat":"Lease wall time includes archived attempts, synthetic probes, initialization and failed attempts. Credit token accounting uses the scoring engine's convention, including teacher forcing."}

if __name__=="__main__":
    obs=audited()
    stats=analyze(obs)
    budget=costs()
    for name,obj in [("observations",obs),("costs",budget),("statistics",stats)]:
        dump(ROOT/(name+".json"),obj)
    print(json.dumps({"validated_runs":len(RUNS),"gpu_hours":budget["reserved_gpu_hours"],
                      "numpy":np.__version__,"statistics":sha(ROOT/"statistics.json")}))
