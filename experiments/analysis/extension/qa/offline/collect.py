"""Reference extraction functions for the original inventory. Use audit_numeric.json for public replay.
The JSON output contains no prompts, answers, reference aliases or task IDs.
"""
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

QA=Path.cwd()
OLD=QA.parent.parent/"followup"
AUX=QA.parent.parent/"work"
R=QA/"results"
FROZEN={
    "observations":"eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac",
    "solo":"eeb46ff6d7c4c198cb4882747f9a2c627a551e488be07d473ca89e0f46d8f042",
    "training":"994cb1e64dc3319d787bc45878ed7ee9fdd1889affd681fa6e8915423c843a62",
    "verify":"576a438f709616aeb8c5c761513a897c2d7396b35890286cb6b3907142b16e89",
    "split":"e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6",
    "labels":"153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2",
}
SEEDS=(1,2,3)
RUNS=[f"F-RP-s{i}" for i in SEEDS]


def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(p):
    return p.read_bytes() if p.is_file() else gzip.decompress(Path(str(p)+".gz").read_bytes())


def file_hash(p):
    """Keep training corpus and adapter validation bounded in memory."""
    h=hashlib.sha256()
    with (p.open("rb") if p.is_file() else gzip.open(str(p)+".gz","rb")) as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def load(p,expected=None):
    b=raw(p)
    if expected is not None:
        require(sha(b)==expected,"changed archive "+str(p))
    return json.loads(b)


def inventory():
    require(QA.name=="qa" and QA.parent.name=="rerun","wrong directory")
    require((QA/"queue/study.exit").read_text().strip()=="0" and not (QA/"queue/study.running").exists(),
            "run has not exited cleanly")
    seal=load(R/"final_receipt.json")
    for path,name in [("PLAN.md","protocol"),("freeze.sha256","freeze")]:
        require(sha(raw(QA/path))==seal[name],"modified protocol or manifest")
    for row in (QA/"freeze.sha256").read_text().splitlines():
        h,n=row.split("  ",1)
        require(file_hash(QA/n)==h,"changed frozen file "+n)
    t=load(R/"training_receipt.json",seal["training"])
    verification=load(R/"verify_training.json",t["verification"])
    require(t["freeze"]==seal["freeze"] and verification["status"]=="pass"
            and verification["verified_optimizer_steps"]==192 and not verification["errors"],
            "failed training audit")
    b=load(R/"blind_receipt.json",seal["blind"])
    require(not b["held_labels_opened"] and b["verified_rows"]==900,"blind receipt")
    v=load(R/"verify.json",seal["verification"])
    require(v["passed"] and v["all_held_generation_mtimes_before_scoring"] and v["n_questions"]==900,
            "evaluation audit")
    obs=load(R/"observations.json",seal["observations"])
    require(set(obs)==set(RUNS) and set(t["runs"])==set(RUNS) and set(b["runs"])==set(RUNS),"arm mismatch")
    return seal,t,verification,b,dict((x["arm"],x) for x in v["runs"]),obs


def paired_metrics(folder, run, ids, reference, hashcode=None):
    p=folder/run
    scores=load(p/"scores.json",hashcode)
    require(scores["n"]==300 and scores["role"]=="held" and scores["arm"]==run and
            scores["labels_sha256"]==FROZEN["labels"] and
            [x["problem"] for x in scores["rows"]]==ids,"wrong held sample or labels")
    for x,y in zip(scores["rows"],reference,strict=True):
        require(all(x[k]==y[k] for k in y),"sealed numeric records differ")
    return scores


def signatures(root,run,digest):
    folder=root/"results/eval"/run
    g=load(folder/"generated.json",digest)
    require(len(g["batch_sha256"])==300,"evaluation inventory")
    routes,answers=[],[]
    for i,h in enumerate(g["batch_sha256"],1):
        row,=load(folder/f"batches/{i:04}.json",h)["rows"]
        answers.append(row["answer"])
        routes.append([(x["action"],x["seed"],x["prompt_sha256"],x["completion_sha256"])
                       for x in row["generated_calls"]])
    return routes,answers


def timings():
    leases=[]
    for path in sorted((QA/"logs").glob("*_F-RP-s*.log")):
        start=None
        for line in path.read_text(errors="replace").splitlines():
            m=re.match(r"\[gpu_run (\S+)\] (start:|done rc=(-?\d+):)",line)
            if not m: continue
            dt=datetime.fromisoformat(m[1].replace("Z","+00:00"))
            if m[2]=="start:":
                require(start is None,"duplicate lease start")
                start=dt
            else:
                require(start is not None and dt>=start,"ambiguous lease timing")
                leases.append({"kind":path.name.split("_")[0],"seed":int(path.name.split("_")[1][-1]),
                               "seconds":(dt-start).total_seconds(),"rc":int(m[3])})
                start=None
        require(start is None,"open lease")
    for arm in ("train","eval"):
        require({x["seed"] for x in leases if x["kind"]==arm}==set(SEEDS),"missing lease accounting")
    return leases


def initial_alignment(new,previous,actions,old_actions):
    """Compare candidate and S before policy divergence, without any held data."""
    edits={}
    changed_baselines=0
    def key(x):
        return x["episode"],x["wave"],x["reader"]
    for x,y in zip(new["edits"],previous["edits"],strict=True):
        k=key(x)
        require(k==key(y) and k not in edits,"unpaired or duplicate edit")
        edits[k]=x
        changed_baselines+=(x["baseline_scores"] or x["scores"])!=y["scores"]
    changed=Counter()
    seen=set()
    for x,y in zip(actions,old_actions,strict=True):
        require({**x,"advantage":0}=={**y,"advantage":0},"unpaired first-step action")
        a,b=x["advantage"],y["advantage"]
        if x["reader"] is None:
            changed["answerer"]+=a!=b
            continue
        k=key(x)
        if k not in edits:
            require(a==b==0,"credit for an unposted action")
            continue
        require(k not in seen,"duplicate reader")
        seen.add(k)
        edit=edits[k]
        direct=new["factual"][k[0]][1]
        expected=direct-edit["scores"][1]
        no_repair=direct-(edit["baseline_scores"] or edit["scores"])[1]
        require(expected==a,"incorrect reader advantage")
        changed["directly_affected"]+=a!=no_repair
        changed["unrelated_reader"]+=b!=no_repair
        changed["any_reader"]+=a!=b
    require(seen==set(edits) and set(new["factual"])==set(previous["factual"]),"incomplete first-step pair")
    design="independent" if "repair_scoring" in new else "combined"
    current=new["scoring"]["log_scores"]
    original=previous["scoring"]["log_scores"]
    if design=="combined":
        # The first attempt replaced boards in situ and appended baseline diagnostics.
        # Some alias differences here reflect changed content as well as changed batches.
        current=current[:len(original)]
    diffs=[abs(a-b) for l,r in zip(current,original,strict=True)
           for a,b in zip(l,r,strict=True)]
    changed["answerer"]+=0
    changed["unrelated_total"]=changed["answerer"]+changed["unrelated_reader"]
    return dict(batch_design=design,paired_actions=len(actions),aliases=len(diffs),changed_alias_logps=sum(d>0 for d in diffs),
                max_abs_alias_delta=max(diffs),different_baseline_edits=changed_baselines,
                changed_factual_scores=sum(v!=previous["factual"][k] for k,v in new["factual"].items()),
                advantages=dict(changed))


def compare_initial(seed,archived):
    run=f"F-RP-s{seed}"
    old=f"S-s{seed}"
    new_dir=R/"clean_train"/run/"update_1"
    old_dir=OLD/"results/clean_train"/old/"update_1"
    sm=load(new_dir/"summary.json")
    prior=load(old_dir/"summary.json",archived["runs"][old]["updates"][0]["summary_sha256"])
    require(sm["before"]==prior["before"] and sm["questions"]==prior["questions"] and
            sm["step"]==prior["step"]==1 and sm["seed_index"]==prior["seed_index"]==seed,"nonidentical start")
    def record(d,m,k):
        return load(d/k,m["files"][k])
    report=initial_alignment(record(new_dir,sm,"scores.json"),record(old_dir,prior,"scores.json"),
                  record(new_dir,sm,"advantages.json")["outputs"],record(old_dir,prior,"advantages.json")["outputs"])
    report.update(repair_counts=sm["credit"]["repair_counts"],same_weights=sm["after"]["weights"]==prior["after"]["weights"],
                  same_moments=sm["after"]["moments"]==prior["after"]["moments"])
    return report


def initial_only():
    archived=load(OLD/"results/verify_training.json",FROZEN["training"])
    return {run:compare_initial(seed,archived) for run,seed in zip(RUNS,SEEDS)
            if (R/"clean_train"/run/"update_1/summary.json").is_file()}


def token_cost(scoring):
    return scoring["prompt_tokens"]+scoring["completion_tokens"]


def scoring_cost(credit,boards,n_repaired):
    scoring=credit["scoring"]
    if "repair_scoring" in credit:
        second=credit["repair_scoring"]
        require((second is not None)==bool(n_repaired),"missing or spurious independent batch")
        require(len(scoring["log_scores"])==boards,"wrong S board count")
        batches=[scoring]
        if second is not None:
            require(len(second["log_scores"])==n_repaired,"wrong repair board count")
            require(second["scorer_stack"]==scoring["scorer_stack"],"inconsistent scorer configuration")
            batches.append(second)
        extra=token_cost(second) if second is not None else 0
        mode="independent"
    else:
        # Retained solely to audit the discontinued first attempt.
        require(len(scoring["log_scores"])==boards+n_repaired,"wrong original board count")
        batches=[scoring]
        extra=None
        if all(path=="eager_vllm" for path in scoring["score_paths"]):
            extra=sum(token_cost(x) for board in scoring["eager_vllm_calls"][boards:] for x in board)
        mode="combined"
    paths={path for batch in batches for path in batch["score_paths"]}
    require(len(paths)==1,"mixed score paths")
    for batch in batches:
        require(len(batch["score_paths"])==len(batch["log_scores"]),"incomplete query accounting")
        if paths=={"eager_vllm"}:
            calls=batch["eager_vllm_calls"]
            require(len(calls)==len(batch["log_scores"]) and
                    sum(token_cost(x) for group in calls for x in group)==token_cost(batch),"wrong token ledger")
    return dict(batch_design=mode,extra_board_tokens=extra,score_path=paths.pop(),
                scoring_seconds=sum(x["gpu_seconds"] for x in batches),
                separate_repair_seconds=batches[1]["gpu_seconds"] if len(batches)>1 else 0.,
                credit_tokens=sum(token_cost(x) for x in batches),
                scoring_retries=sum(x["eager_vllm_retry_batch"] is not None for x in batches))


def direct_effects(credit,actions):
    """Reconstruct the no-replacement advantage on each actual F-RP trajectory."""
    entries={(x["episode"],x["wave"],x["reader"]):x["advantage"] for x in actions if x["reader"] is not None}
    require(len(entries)==sum(x["reader"] is not None for x in actions),"duplicate reader advantage")
    out=Counter()
    for e in credit["edits"]:
        key=e["episode"],e["wave"],e["reader"]
        fact=credit["factual"][key[0]][1]
        edited=e["scores"][1]
        baseline=(e["baseline_scores"] or e["scores"])[1]
        after=entries.pop(key)
        before=fact-baseline
        require(after==fact-edited,"reader subtraction does not replay")
        out["absolute_advantage_change"]+=abs(after-before)
        out["changed_advantages"]+=after!=before
        out["credit_increases"]+=after>before
        out["credit_decreases"]+=after<before
        out["nonzero_to_zero"]+=before!=0 and after==0
        out["zero_to_nonzero"]+=before==0 and after!=0
        out["sign_reversals"]+=(before<0<after or after<0<before)
        out["changed_scores_but_equal_advantage"]+=baseline!=edited and after==before
        if e["baseline_scores"] is not None:
            out["repaired_both_scores_zero"]+=baseline==edited==0
            out["repaired_positive_from_zero"]+=baseline==0 and edited>0
    require(not any(entries.values()),"nonzero unposted reader")
    require(out["changed_advantages"]+out["changed_scores_but_equal_advantage"]==
            credit["repair_counts"]["changed_scores"],"unreconciled reader effects")
    return dict(out)


def matched_update(folder,other,sm,prior,credit,actions):
    """Replay on paired trajectories until weights or sampled calls diverge."""
    if sm["before"]["weights"]!=prior["before"]["weights"]:
        return dict(status="prior_weights_differ")
    # Imported only after validating the frozen code in inventory().
    from verify_train import factual_calls, row_signature
    def signatures_at(path,record):
        rows=load(path/"rollout.json",record["files"]["rollout.json"])["rows"]
        require(len(rows)==64,"rollout count mismatch")
        return [(r["episode"],row_signature(r,factual_calls(r))) for r in rows]
    if signatures_at(folder,sm)!=signatures_at(other,prior):
        return dict(status="rollouts_differ")
    previous=load(other/"scores.json",prior["files"]["scores.json"])
    old_actions=load(other/"advantages.json",prior["files"]["advantages.json"])["outputs"]
    report=initial_alignment(credit,previous,actions,old_actions)
    return dict(status="matched",**report)


def training(seed, receipt, new_training, archived):
    run=f"F-RP-s{seed}"
    updates=[]
    for i in range(1,9):
        folder=R/"clean_train"/run/f"update_{i}"
        record=new_training["runs"][run]["updates"][i-1]
        sm=load(folder/"summary.json",record["summary_sha256"])
        require((sm["step"],sm["seed_index"],sm["arm"])==(i,seed,"F-RP"),"run mismatch")
        if i==8:
            for name,h in sm["checkpoint"].items():
                require(file_hash(QA/"adapters/clean_train"/run/"update_8"/name)==h,"adapter mismatch")
        else:
            export=load(R/"exports"/f"{run}_update_{i}.json",receipt["exports"][str(i)])
            require(export["checkpoint_sha256"]==sm["checkpoint"]["adapter_model.safetensors"] and
                    export["tensor_count"]==256,"serving adapter mismatch")
        for name,h in sm["files"].items():
            require(file_hash(folder/name)==h,"modified training trace")
        credit=load(folder/"scores.json",sm["files"]["scores.json"])
        c=credit["repair_counts"]
        require(c==record["credit"]["repair_counts"]==sm["credit"]["repair_counts"],"counts")
        edits=credit["edits"]
        differences=[x["baseline_scores"][1]-x["scores"][1] for x in edits if x["baseline_scores"] is not None]
        require(len(edits)==c["edits"] and len(differences)==c["repaired_edits"]==c["diagnostic_boards"]
                and sum(x!=0 for x in differences)==c["changed_scores"]
                and sum(abs(x)>1e-6 for x in differences)==c["changed_gt_1em6"]
                and sum(abs(x)>1e-3 for x in differences)==c["changed_gt_1em3"],"score-change mismatch")
        require(all((x["baseline_scores"] is not None)==bool(x["repair"]["inserted"]) for x in edits),
                "diagnostic leakage")
        costs=scoring_cost(credit,64+c["edits"],len(differences))
        require(costs["scoring_seconds"]==sm["credit"]["gpu_seconds"],"incomplete GPU accounting")
        if costs["batch_design"]=="independent":
            require(all(x["delta_sync"]==(x["scores"][1]-x["baseline_scores"][1]
                        if x["baseline_scores"] is not None else 0.) for x in edits),"incorrect signed change")
        actions=load(folder/"advantages.json",sm["files"]["advantages.json"])["outputs"]
        summary=dict(step=i,repair_counts=c,**costs,rollout_tokens=token_cost(sm["rollout_cost"]),
                     absolute_score_change=sum(abs(d) for d in differences),
                     direct_effects=direct_effects(credit,actions),
                     zero_gradient_steps=sum(s["gradient_norm"]==0 for s in sm["optimizer_steps"]))
        for arm in ("S","F-CS","F-GS","RLOO"):
            name=f"{arm}-s{seed}"
            if arm=="RLOO":
                a=load(AUX/"solo/results/solo_train"/name/f"update_{i}/summary.json")
            else:
                oldrow=archived["runs"][name]["updates"][i-1]
                a=load(OLD/"results/clean_train"/name/f"update_{i}/summary.json",oldrow["summary_sha256"])
            require(a["seed_index"]==seed and a["questions"]==sm["questions"] and a["step"]==i
                    and len(a["optimizer_steps"])==8,"different training order")
            if i==1:
                require(a["before"]["weights"]==sm["before"]["weights"],"different initialization")
            summary[arm]=dict(same_weights=sm["after"]["weights"]==a["after"]["weights"],
                same_moments=sm["after"]["moments"]==a["after"]["moments"],
                equal_grad_norms=sum(x["gradient_norm"]==y["gradient_norm"]
                                    for x,y in zip(sm["optimizer_steps"],a["optimizer_steps"],strict=True)))
            if arm=="S":
                other=OLD/"results/clean_train"/name/f"update_{i}"
                summary["vs_revert"]=matched_update(folder,other,sm,a,credit,actions)
        updates.append(summary)
    totals=Counter()
    for u in updates: totals.update(u["repair_counts"])
    require(dict(totals)==receipt["repair_counts"],"training receipt count mismatch")
    alignment=compare_initial(seed,archived)
    require(updates[0]["vs_revert"]==dict(status="matched",
            **{k:x for k,x in alignment.items() if k not in ("repair_counts","same_weights","same_moments")}),
            "inconsistent initial comparison")
    return dict(initial=receipt["first"],alignment=alignment,totals=dict(totals),updates=updates)

def collect():
    seal,t,v,b,records,obs=inventory()
    sys.path.insert(0,str(QA/"train"))
    ids=load(QA/"plan/clean/split.json",FROZEN["split"])["held"]
    controls=load(OLD/"results/observations.json",FROZEN["observations"])["runs"]
    solo=load(AUX/"derived/solo_observations.json",FROZEN["solo"])
    archived=load(OLD/"results/verify_training.json",FROZEN["training"])
    old_eval={x["arm"]:x for x in load(OLD/"results/verify.json",FROZEN["verify"])["runs"]}
    report=dict(control_sha256=FROZEN,seals=seal,observations=obs,training={},evaluation={},leases=timings())
    for seed in SEEDS:
        name=f"F-RP-s{seed}"
        report["training"][name]=training(seed,t["runs"][name],v,archived)
        metric=paired_metrics(R/"eval",name,ids,obs[name],records[name]["scores_sha256"])
        generated=metric["predictions_sha256"]
        require(generated==b["runs"][name]["manifest_sha256"]==records[name]["generated_sha256"],"unsealed")
        calls,answers=signatures(QA,name,generated)
        compared={}
        for arm in ("S","F-CS","F-GS"):
            run=f"{arm}-s{seed}"
            r=old_eval[run]
            old=paired_metrics(OLD/"results/eval",run,ids,controls[run],r["scores_sha256"])
            prior,text=signatures(OLD,run,r["generated_sha256"])
            require(all(len(a)>=16 and [x[:3] for x in a[:16]]==[x[:3] for x in b0[:16]]
                        for a,b0 in zip(calls,prior,strict=True)),"first-wave prompt or seed mismatch")
            compared[arm]={"same_complete_traces":sum(a==b0 for a,b0 in zip(calls,prior)),
                           "same_answer_strings":sum(a==b0 for a,b0 in zip(answers,text)),
                           "same_em":sum(a["em"]==b0["em"] for a,b0 in zip(metric["rows"],old["rows"]))}
        for mode in ("default","thinking"):
            run=f"RLOO-s{seed}-{mode}-8192"
            paired_metrics(AUX/"solo/results/solo_eval/runs",run,ids,solo[run])
        report["evaluation"][name]=compared
    return report


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--initial"]),"unknown mode")
    print(json.dumps(initial_only() if sys.argv[1:] else collect(),allow_nan=False,sort_keys=True,separators=(",",":")))
