"""All-evidence inference with the final direct-RLOO adapter. Seal before grading."""
import argparse
from dataclasses import asdict, replace
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
from train_solo import (ROOT,SEEDS,SPLIT,SPLIT_SHA,ev,t,paths,lock,safe,sanitize_tree,
                        check,commit,digest,read,sha,checkpoint_digest)
from clean_io import predictions, lines
from swarm.ours_v3 import compact

DEST=ROOT/"results/solo_eval"
ALLOWED=("direct-512","default-1024","default-8192","thinking-1024","thinking-8192","default-4096","thinking-4096")
INPUT_SHA="5a98c1f8697471b27c44aafe99401bdaedcbef484997fa4ea7636b8cd00877ff"
LABEL_SHA="153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2"

def modes():
    requested=os.environ.get("SOLO_MODES",",".join(ALLOWED[:3])).split(",")
    check(requested[0]=="direct-512" and len(requested)==len(set(requested))
          and set(requested)<=set(ALLOWED),"invalid or duplicate SOLO_MODES")
    return requested

def run_name(seed,mode):
    check(seed in SEEDS and mode in ALLOWED,"invalid control")
    return f"RLOO-s{seed}-{mode}"

def schedule():
    check(__debug__ and ROOT==t.ROOT and sha(SPLIT)==SPLIT_SHA,"incorrect study root or split")
    selected=modes()
    jobs=[(s,m) for s in SEEDS for m in selected]
    payload=dict(seeds=list(SEEDS),modes=selected,arms=[run_name(*j) for j in jobs],
                 train_sha256=sha(Path(__file__).with_name("train_solo.py")),eval_sha256=sha(__file__),
                 sources={p.name:sha(p) for p in (ROOT/"eval").glob("*.py")},
                 split=SPLIT_SHA,inputs=INPUT_SHA,labels=LABEL_SHA)
    commit(safe(DEST/"schedule.json"),payload)
    return jobs

def prepare(seed,mode):
    folder,ck=paths(seed)
    adapter=safe(ck/"update_8")
    audit=read(safe(folder/"audit.json"))
    cfg=read(folder/"config.json")
    check(cfg["seed_index"]==seed and cfg["arm"]=="RLOO" and cfg["base_revision"]==t.REVISION
          and cfg["split_sha256"]==SPLIT_SHA and cfg["train_sha256"]==sha(Path(__file__).with_name("train_solo.py"))
          and cfg["cap"]==512 and not cfg["thinking"] and cfg["mode"]=="direct"
          and digest(cfg)==audit["config"] and audit["retokenized"] and audit["steps"]==64 and
          audit["rollouts"]==512 and audit["checkpoint"]==checkpoint_digest(adapter)
          and audit["summaries"]==[sha(folder/f"update_{i}"/"summary.json") for i in range(1,9)],
          "incomplete or changed training")
    arm=run_name(seed,mode)
    args=SimpleNamespace(arm=mode,split=SPLIT,dev=False,limit=None,batch_size=8,
                         checkpoint=None,out=safe(DEST/"runs"/arm))
    role,source,items=ev.load_inputs(args)
    check(role=="held" and len(items)==300 and sha(source)==INPUT_SHA,"held inputs")
    plan=ev.plan_for(args,role,source,items)
    args.arm,args.checkpoint=arm,adapter
    plan.update(arm=arm,adapter=audit["checkpoint"],training_audit=digest(audit),
                serving_export=audit["export"],schedule_sha256=sha(DEST/"schedule.json"))
    return args,plan,source,items

def single_batch(engine,items,mode,cap):
    # Mirror run_eval.single_batch. Require the direct-trained adapter for every request.
    requests=[ev.reference(q,mode,cap) for q in items]
    start=monotonic()
    calls=engine.generate(requests)
    elapsed=monotonic()-start
    rows=[]
    for q,req,c in zip(items,requests,calls,strict=True):
        check(c["problem"]==q.id and c["seed"]==req.seed and c["cap"]==cap and
              c["action"]==req.action and c["thinking"]==req.thinking and c["adapter"] and
              req.adapter and c["temperature"]==0.7,"incorrect adapted single call")
        tail=engine.tokenizer.decode(c["prompt_ids"][-24:],skip_special_tokens=False)
        check((tail.rfind("<think>")>tail.rfind("</think>"))==req.thinking,"incorrect template")
        record=compact(c)|ev.serial_metadata(c)
        record.update(request_without_cap_sha256=digest(asdict(replace(req,cap=0))),
                      completion_ids=c["completion_ids"])
        answer=ev.parse_single(c)
        rows.append(dict(problem=q.id,call=record,answer=answer,parsable=answer is not None,
                         seconds=record["sequence_end"]-record["start"],
                         unclosed_reasoning=req.thinking and "</think>" not in c["text"],
                         **ev.summarize([c],elapsed/len(items))))
    return rows

def generate(seed,mode):
    check(not (DEST/"receipt.json").exists() and not list((DEST/"runs").glob("*/scores.json")),
          "cannot generate after sealing or scoring")
    args,plan,_,items=prepare(seed,mode)
    # Only the in-process callback changes. Generation, batches and export staging are original.
    with patch.object(ev,"single_batch",single_batch):
        ev.generate(args,plan,items)

def validate_set(jobs):
    import verify_runs as vr
    from compare_caps import compare
    reqs=vr.Requests(*vr.tokenizer_setup())
    required={run_name(*j) for j in jobs}
    check({x.name for x in (DEST/"runs").iterdir()}==required,"wrong arm inventory")
    stacks=set()
    receipts={}
    for seed,mode in jobs:
        args,expected,_,items=prepare(seed,mode)
        p,rows=predictions(args.out)
        check(p==expected,"plan drift")
        stack=read(args.out/"stack.json")
        h=sha(args.out/"stack.json")
        stacks.add(h)
        check(stack["template"]==reqs.template and h==read(args.out/"generated.json")["stack_sha256"],
              "inference template or stack")
        sessions={read(f)["session"] for f in (args.out/"batches").glob("*.json")}
        check(sessions and all(read(args.out/"sessions"/(s+".json"))["export"]==p["serving_export"]
                               for s in sessions),"serving export mismatch")
        for item,row in zip(items,rows,strict=True):
            c=row["call"]
            q=ev.reference(item,p["mode"],p["cap"])
            reqs.call(q,c,c,trained=True,single=True)
            check(row["calls"]==1 and row["cut"]==(c["finish"]=="length") and
                  row["cut_calls"]==int(row["cut"]) and row["problem"]==item.id and
                  all(row[k]==c[k] for k in ("prompt_tokens","completion_tokens","cached_prompt_tokens"))
                  and c["request_without_cap_sha256"]==digest(asdict(replace(q,cap=0))) and
                  row["answer"]==ev.parse_single(c)==vr.parse(c["text"],thinking=q.thinking)
                  and row["parsable"]==(row["answer"] is not None) and
                  row["unclosed_reasoning"]==(q.thinking and "</think>" not in c["text"]),
                  "unscored replay mismatch")
        receipts[args.arm]=dict(plan=digest(p),manifest=sha(args.out/"generated.json"),n=len(rows))
    check(len(stacks)==1,"mixed engine settings")
    for seed in SEEDS:
        for kind in ("default","thinking"):
            dirs=[DEST/"runs"/run_name(s,m) for s,m in jobs if seed==s and m.startswith(kind+"-")]
            if len(dirs)>1:
                commit(safe(DEST/f"paired-s{seed}-{kind}.json"),compare(dirs))
    return dict(runs=receipts,rows=len(jobs)*300,stack=stacks.pop(),schedule=sha(DEST/"schedule.json"))

def seal(jobs):
    check(not list((DEST/"runs").glob("*/scores.json")),"scores precede receipt")
    receipt=validate_set(jobs)
    commit(safe(DEST/"receipt.json"),receipt)
    print("Sealed",receipt["rows"],"predictions",flush=True)

def score(jobs):
    receipt=read(safe(DEST/"receipt.json"))
    check(receipt==validate_set(jobs),"generation changed after seal")
    import verify_runs as vr
    from score_eval import score_saved
    labels=SPLIT.parent/"held.labels.jsonl"
    check(sha(labels)==LABEL_SHA,"labels changed")
    reference=list(lines(labels))
    summary={}
    for seed,mode in jobs:
        args,_,source,items=prepare(seed,mode)
        score_saved(args,"held",source,items)
        _,rows=predictions(args.out)
        result=read(args.out/"scores.json")
        for row,label,actual in zip(rows,reference,result["rows"],strict=True):
            independent=vr.grade(row,label)
            check(actual["em"]==independent["em"] and abs(actual["f1"]-independent["f1"])<1e-12,
                  "independent EM/F1 disagreement")
        summary[args.arm]={k:result[k] for k in ("n","correct","em","f1","cut","unparsable",
            "mean_prompt_tokens","mean_completion_tokens","mean_wall_seconds_per_item")}
    check(sha(labels)==LABEL_SHA,"labels changed during scoring")
    commit(safe(DEST/"summary.json"),dict(receipt=digest(receipt),runs=summary))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("generate","seal","score"))
    parser.add_argument("seed",type=int,nargs="?",choices=SEEDS)
    parser.add_argument("mode",nargs="?",choices=ALLOWED)
    args=parser.parse_args()
    os.umask(0o077)
    sanitize_tree(DEST)
    with lock(DEST):
        jobs=schedule()
        if args.action=="generate":
            check((args.seed,args.mode) in jobs,"outside frozen schedule")
            generate(args.seed,args.mode)
        else:
            check(args.seed is None and args.mode is None,"audit the entire schedule")
            (seal if args.action=="seal" else score)(jobs)

if __name__=="__main__":
    t.guarded(main)
