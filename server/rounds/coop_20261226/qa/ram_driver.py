"""Three paired replacement runs, scoring only after the full blind inventory is sealed."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

from ram_plan import reserve
from prepare import CONFIG, HUB, LATER, REV, SOURCE, SPLIT, install, read, require, sha
from verify_exports import verify as verify_export

T = Path("results/clean_train")
A = Path("adapters/clean_train")
E = Path("results/eval")
OUT = Path("results")
EXPORT = OUT/"exports"
READY = OUT/"training_receipt.json"
SEALED = OUT/"blind_receipt.json"
FINAL = OUT/"final_receipt.json"
RUNS = [f"F-RP-s{i}" for i in (1, 2, 3)]
PY = [sys.executable,"-Bu"]
FETCH = "/workspace/arr_sd_shared/fetch_then_run.sh"
GB = 1024**3
FREEZE = Path("freeze.sha256")
CPU = {**os.environ, "CUDA_VISIBLE_DEVICES":""}


def commit(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"changed receipt {path}")
        return
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save(path, doc):
    commit(path,(json.dumps(doc,sort_keys=True,allow_nan=False)+"\n").encode())


def record(event, **fields):
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    line=json.dumps(dict(utc=now,event=event,work_free_bytes=shutil.disk_usage(".").free,
                         disk_free_bytes=shutil.disk_usage("/").free,**fields))
    with open("logs/ledger.jsonl","a") as f:
        print(line,file=f,flush=True)
    print(line,flush=True)


def guards():
    require(__debug__ and not Path("STOP").exists(), "STOP requested or optimizer flag set")
    require(Path.cwd()==Path(__file__).resolve().parent and Path.cwd().name=="qa", "bad workspace")
    disk=shutil.disk_usage("/").free/GB
    same=Path(".").stat().st_dev == Path("/").stat().st_dev
    reserve(0)
    require((HUB/REV/"tokenizer.json").is_file(),"Qwen snapshot unavailable")
    sp.run(["sha256sum","--quiet","-c",str(FREEZE)],check=True)
    guard_stages()


def guard_stages():
    """Restart safely after preemption. Refuse evaluation files without their prior receipt."""
    seeded = all((T/r/"update_8/summary.json").is_file() for r in RUNS)
    predicted = all((E/r/"generated.json").is_file() for r in RUNS)
    if not seeded or not READY.exists():
        require(not READY.exists() and not SEALED.exists() and not Path(LATER[0]).exists()
                and not any(E.iterdir()), "evaluation started before training seal")
    if not predicted or not SEALED.exists():
        require(not SEALED.exists() and not any(E.glob("*/scores.json*"))
                and not any(Path(n).exists() for n in LATER[1:]) and not FINAL.exists(),
                "scores or labels before prediction seal")
    pins=read(CONFIG)["files"]
    for name in LATER:
        if Path(name).exists():
            require(sha(name)==pins[name],f"changed evaluation data {name}")


def preflight():
    guards()
    sp.run([*PY,"repair/patch.py"],check=True,env=CPU)
    sp.run([*PY,"repair/test_repair.py"],check=True,env=CPU)
    if not any(T.iterdir()):
        sp.run([*PY,"-m","swarm.clean_train","check","F-RP","1","--split",SPLIT],check=True,env=CPU)
    require(read("repair/manifest.json")["runs"]==RUNS,"arm mismatch")
    record("checked",freeze_sha256=sha(FREEZE),plan_sha256=sha("PLAN.md"))


def evaluation(run):
    return [*PY,"ram_plan.py","evaluate","--arm",run,"--out",str(E/run),
            "--split",SPLIT,"--batch-size","8","--checkpoint",str(A/run/"update_8")]


def audit_exports(run):
    """Fingerprint the exact serving tensors before the trainer prunes each superseded export."""
    for p in sorted((A/run).glob("update_*/vllm/adapter_model.safetensors")):
        folder=p.parent.parent
        path=EXPORT/f"{run}_{folder.name}.json"
        if not path.exists():
            save(path,verify_export(Path("."),folder))


def job(run,training):
    tag=("train_" if training else "eval_")+run
    if training:
        marker=T/run/"update_8/summary.json"
        cmd=[*PY,"ram_plan.py","train","train","F-RP",run[-1],"--seconds","6200","--split",SPLIT]
        def progress(): return len(list((T/run).glob("update_*/summary.json")))
    else:
        marker=E/run/"generated.json"
        cmd=evaluation(run)
        def progress(): return len(list((E/run/"batches").glob("*.json")))
    stalled=0
    for _ in range(12):
        if marker.is_file():
            require(progress()==(8 if training else 300),"invalid completion count")
            return
        guards()
        start=progress()
        if training:
            require(start==0 and not (T/run).exists(),"interrupted seed requires manual archival and full rerun")
            reserve(390_000_000)
        else:
            reserve(150_000_000)
        output=Path("logs")/(tag+f"_{time.time_ns()}.log")
        actual=["bash",FETCH,"Qwen/Qwen3.5-9B@"+REV,"timeout","-k","20s","7040s",*cmd]
        record("lease_requested",tag=tag,log=str(output),progress=start,cmd=actual)
        with output.open("x") as f:
            with sp.Popen(actual,stdout=f,stderr=sp.STDOUT) as proc:
                while proc.poll() is None:
                    # This variant verifies serving tensors synchronously.
                    time.sleep(5)
                rc=proc.returncode
        end=progress()
        if training and not marker.exists():
            record("incomplete_ram_seed",tag=tag,rc=rc,progress=end)
            raise RuntimeError("RAM checkpoint expired, preserve this attempt before retraining the entire seed")
        record("lease_returned",tag=tag,rc=rc,progress=end)
        require(rc in (0,124,137),f"{tag} returned {rc}. Check {output}")
        stalled=stalled+1 if end==start else 0
        require(stalled<2 or marker.exists(),f"{tag} stalled twice")
        require(not Path("STOP").exists(),"STOP requested")
    raise RuntimeError("Lease limit exceeded "+tag)


def paired_first_update(run):
    sys.path.insert(0,str(Path("train").resolve()))
    from verify_train import read as trace, factual_calls, row_signature
    def initial(root, key):
        d=root/T/key/"update_1"
        summary=read(d/"summary.json")
        rows=trace(d/"rollout.json",summary["files"]["rollout.json"])["rows"]
        require(len(rows)==64,"initial rollout records missing")
        return summary["before"],[row_signature(r,factual_calls(r)) for r in rows]
    a=initial(Path("."),run)
    for arm in ("S","F-CS","F-GS"):
        require(a==initial(SOURCE,arm+run[-3:]),f"initial trajectory mismatch {run} vs {arm}")
    return dict(rows=64,calls=sum(len(x["calls"]) for x in a[1]),weights=a[0]["weights"],
                initial_sha256=hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest())


def training_seal():
    guards()
    summary=OUT/"verify_training.json"
    if not READY.exists():
        sp.run([*PY,"train/verify_train.py","--tokenizer",str(HUB/REV),"--out",str(summary)],
               check=True,env=CPU)
    t=read(summary)
    require(t["status"]=="pass" and t["split_sha256"]==sha(SPLIT)
            and t["verifier_sha256"]==sha("train/verify_train.py"),"training replay failed")
    require((t["complete_runs"],t["verified_updates"],t["verified_optimizer_steps"],
             t["verified_rollouts"])==(3,24,192,1536),"unexpected training schedule")
    calls=0
    evidence={}
    for run in RUNS:
        counts=Counter()
        updates=t["runs"][run]["updates"]
        require([u["step"] for u in updates]==list(range(1,9)),"bad update order")
        exports={}
        for u in updates:
            i=u["step"]
            sm=T/run/f"update_{i}"/"summary.json"
            require(sha(sm)==u["summary_sha256"], "changed update summary")
            calls+=u["calls"]
            counts.update(u["credit"]["repair_counts"])
            if i<8:
                path=EXPORT/f"{run}_update_{i}.json"
                x=read(path)
                require(x["tensor_count"]==256 and x["adapter"]==f"{run}/update_{i}"
                        and x["checkpoint_sha256"]==read(sm)["checkpoint"]["adapter_model.safetensors"],
                        "training export mismatch")
                exports[i]=sha(path)
            else:
                for file,h in read(sm)["checkpoint"].items():
                    require(sha(A/run/"update_8"/file)==h,"final adapter mismatch")
        evidence[run]=dict(repair_counts=dict(counts),exports=exports,first=paired_first_update(run))
    require(calls==t["retokenized_factual_prompts"]>0,"missing CPU replay")
    save(READY,dict(freeze=sha(FREEZE),verification=sha(summary),runs=evidence))
    record("training_complete",receipt=sha(READY),updates=24,steps=192)

def seal_predictions():
    raw=sp.check_output([*PY,"blind_audit.py","--complete","--batch-invariant","0"],env=CPU)
    check=json.loads(raw)
    require(check["verified_rows"]==900 and check["complete_arms"]==3
            and set(check["runs"])==set(RUNS) and check["held_labels_opened"] is False
            and check["script_sha256"]==sha("blind_audit.py"),"blind audit mismatch")
    commit(SEALED,raw)
    return check


def finish():
    guards()
    inventory=seal_predictions()
    record("predictions_sealed",receipt=sha(SEALED),rows=inventory["verified_rows"])
    # No label copy, score script or held metrics until every prediction is sealed.
    for name in LATER[1:]:
        install(name,read(CONFIG)["files"][name])
    for run in RUNS:
        sp.run([*evaluation(run),"--score-only"],check=True,env=CPU)
    verification=OUT/"verify.json"
    sp.run([*PY,"eval/verify_runs.py","--runs",str(E),"--split",SPLIT,"--out",str(verification)],
           check=True,env=CPU)
    v=read(verification)
    require(v["passed"] and v["full_held_inventory"] and v["n_questions"]==900 and
            v["all_held_generation_mtimes_before_scoring"] and v["split_sha256"]==sha(SPLIT) and
            len(v["runs"])==3 and {r["arm"] for r in v["runs"]}==set(RUNS),"evaluation replay failed")
    require(sha("eval/verify_runs.py")==v["verifier_sha256"],"verifier changed")
    seal_predictions()
    metrics={}
    for row in v["runs"]:
        run=row["arm"]
        raw=E/run/"scores.json"
        require(row["scores_sha256"]==sha(raw) and row["n"]==300 and
                row["generated_sha256"]==inventory["runs"][run]["manifest_sha256"],"manifest drift")
        scores=read(raw)["rows"]
        require([r["problem"] for r in scores]==read(SPLIT)["held"], "row order drift")
        metrics[run]=[{k:x[k] for k in ("em","f1","cut","cut_calls","parsable","calls",
                     "prompt_tokens","completion_tokens","cached_prompt_tokens","wall_seconds_per_item",
                     "exact_first_wave","reader_calls","hop_first_wave","accepted_cards")} for x in scores]
    save(OUT/"observations.json",metrics)
    save(FINAL,dict(training=sha(READY),blind=sha(SEALED),verification=sha(verification),
                    observations=sha(OUT/"observations.json"),warnings=v["warnings"],
                    freeze=sha(FREEZE),protocol=sha("PLAN.md"),n=900))
    record("complete",receipt=sha(FINAL))


def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    with open("queue/study.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        if args.check: return
        for run in RUNS:
            job(run,True)
            paired_first_update(run)
        training_seal()
        install(LATER[0],read(CONFIG)["files"][LATER[0]])
        for run in RUNS:
            job(run,False)
        finish()


if __name__=="__main__":
    main()
