"""Six-arm first-step pairing and separate group-credit checks on committed TRAINING data.
Run in a completed fit50 worker, on CPU. Outputs contain no text, labels or question IDs.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import importlib.util,json,math,os,sys
D=Path(__file__).resolve().parent
J=D.parent
ARMS=("F-CS","S","R0","RD","F-GS","F-GP")

def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def module(name,path):
    sp=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

def analyze(rows,outputs,scores,arm,ver,binary):
    grouped=defaultdict(list)
    for r in rows:grouped[r["problem"]].append(r)
    assert len(grouped)==16 and set(map(len,grouped.values()))=={4}
    counts=Counter(questions=16)
    credits={}
    for problem,rr in grouped.items():
        # Count observable distinct outputs before computing any group statistics.
        answers={ver.norm(r["answer"] or "") for r in rr}
        boards={tuple((m["wave"],m["reader"],m["key"],m["value"],m["sentence"]) for m in r["waves"][-1]["board"])
                for r in rr}
        counts[f"distinct_final_{len(answers)}"]+=1
        counts[f"distinct_boards_{len(boards)}"]+=1
        pos=0 if problem in binary else 1
        levels={r["episode"]:scores["factual"][r["episode"]][pos] for r in rr}
        assert len(levels)==4 and all(math.isfinite(p) for p in levels.values())
        counts["constant_score"]+=int(len(set(levels.values()))==1)
        counts["all_zero_score"]+=int(not any(levels.values()))
        for key,x in levels.items():
            credits[key]=x-math.fsum(y for k,y in levels.items() if k!=key)/3
    actions={}
    for r in rows:
        ep=r["episode"]
        for w in r["waves"]:
            for item in w["readers"]:
                key=ep,item["call"]["action"]
                assert key not in actions
                actions[key]="posted" if item["posted"] else "unposted"
    ctx={}
    for m in outputs:
        key=m["episode"],m["action"]
        assert key not in ctx and math.isfinite(m["advantage"])
        role=actions.pop(key,"answerer")
        assert (m["reader"] is None)==(role=="answerer")
        val=m["advantage"]
        ctx[key]=(role,val)
        counts[role]+=1
        counts[role+"_nonzero"]+=int(val!=0)
        counts[role+"_negative"]+=int(val<0)
        if role=="answerer":continue
        if arm in ("F-GS","F-GP"):
            expected=credits[key[0]] if arm=="F-GS" or role=="posted" else 0.
            assert val==expected
        elif role=="unposted":assert val==0
    assert not actions
    if arm in ("F-GS","F-GP"):assert not scores["edits"]
    return counts,ctx

def main(ds,seed):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert ds in ("wiki","musique","hotpot") and seed in list("12345")
    root=Path.cwd()
    assert root==Path("/dev/shm/arr_swarm_extend46/fit50")/ds
    ver=module("v",root/"train/verify_train.py")
    cost=module("cost",J/"audit50/cost.py")
    # Only completed trajectories and training labels used by the original credit rule.
    proofs={}
    for arm in ARMS:
        name=arm+"-s"+seed
        proof=J/f"fit50/verified/{ds}/{name}.json"
        ref=read(proof)
        assert not ref["review"] and ref["rollouts"]==512 and ref["optimizer_steps"]==64
        assert (ref["dataset"],ref["run"],ref["backend"])==(ds,name,"trainer_union50")
        assert ref["runtime"]==sha(root/"runtime.sha256")
        assert all(sha(root/k)==v for k,v in ref["files"].items())
        proofs[arm]=ref
    assert len({(r["initial"],r["union_sha256"],r["dev"],tuple(r["caps"])) for r in proofs.values()})==1
    tasks,_=ver.sources()
    binary={p for p,(_,ans) in tasks.items() if ver.BINARY46 and len(ans)==1 and ver.norm(ans[0]) in ("yes","no")}
    out=dict(scope="Descriptive training statistics, no held-out evaluation. Empty parsed answer counts as a separate value.",
             script=sha(Path(__file__)),dataset=ds,seed=int(seed),runtime=sha(root/"runtime.sha256"),
             cost=sha(J/"audit50/cost.py"),verifier=sha(root/"train/verify_train.py"),arms={})
    controls={}
    base=None
    schedule=None
    for arm in ARMS:
        name=arm+"-s"+seed
        home=root/"results/clean_train"/name
        config=read(home/"config.json")
        totals,charges=Counter(),Counter()
        plan=[]
        zeros=[]
        steps=[]
        for i in range(1,9):
            work=home/f"update_{i}"
            summary=read(work/"summary.json")
            charge,union=cost.inspect_update(work,config)
            scores=read(work/"scores.json")
            rows=read(work/"rollout.json")["rows"]
            outputs=read(work/"advantages.json")["outputs"]
            plan.append([(r["problem"],r["replicate"]) for r in rows])
            counts,ctx=analyze(rows,outputs,scores,arm,ver,binary)
            assert counts["posted"]==charge["posts"] and len(ctx)==charge["policy_calls"]
            nz=Counter()
            for m in outputs:
                nz[m["problem"]]+=int(m["advantage"]!=0)
            for slot,step in enumerate(summary["optimizer_steps"]):
                batch=step["tasks"]
                assert step["actions"]==sum(nz[p] for p in batch)
                if step["gradient_norm"]==0:
                    relevant=[r for r in rows if r["problem"] in batch]
                    levels=[scores["factual"][r["episode"]][int(r["problem"] not in binary)] for r in relevant]
                    zero=dict(update=i,epoch=step["epoch"],batch=slot%4+1,actions=step["actions"],
                        samples=len(relevant),zero_factual=sum(x==0 for x in levels),
                        em_count=sum(int(r["em"]) for r in relevant),
                        binary_rollouts=sum(r["problem"] in binary for r in relevant),
                        proposed=sum(len(w["readers"]) for r in relevant for w in r["waves"]),
                        posts=sum(len(r["waves"][-1]["board"]) for r in relevant),
                        cut=sum(m["call"]["finish"]=="length" for r in relevant
                                for w in r["waves"] for m in w["readers"]))
                    if not step["actions"]:
                        assert step["loss"]==0 and step["prompt_tokens"]==step["completion_tokens"]==0
                    zeros.append(zero)
            if i==1:
                assert union==proofs[arm]["union_sha256"]
                aligned=([tuple(sorted((k,v) for k,v in m.items() if k!="advantage")) for m in outputs],
                         [r["waves"][-1]["board"] for r in rows],scores["factual"],
                         {k:v for k,v in ctx.items() if v[0]=="answerer"})
                if base is None:base=aligned
                assert aligned==base
                controls[arm]=ctx
            totals.update(counts)
            charges.update(charge)
            steps.append(dict(step=i,summary=sha(work/"summary.json"),counts=dict(counts)))
        if schedule is None:schedule=plan
        assert schedule==plan
        assert charges["optimizer_steps"]==64 and charges["zero_gradient_steps"]==len(zeros)
        assert len({p for batch in plan for p,_ in batch})==totals["questions"]==128
        out["arms"][arm]=dict(steps=steps,counts=dict(totals),cost=dict(charges),zero_gradient_steps=zeros,
                             receipt=sha(J/f"fit50/verified/{ds}/{name}.json"))
        print(name,totals["posted_nonzero"],totals["unposted_nonzero"],zeros)
    pair=Counter()
    g,p=controls["F-GS"],controls["F-GP"]
    for key,(role,x) in g.items():
        other,y=p[key]
        assert other==role
        if role=="unposted":
            assert y==0 and all(data[key][1]==0 for a,data in controls.items() if a!="F-GS")
        else:assert x==y
        pair[role]+=1
        pair[role+"_changed"]+=int(x!=y)
    out.update(step_one=dict(group_all_vs_posted=dict(pair),same_sampled_actions=True,
                            same_answers_credit=True,same_boards=True,same_factual=True,
                            same_union=proofs["F-CS"]["union_sha256"]),same_tasks_and_replicates=True,
               policy_step=sha(root/"code/swarm/ours_a19_train.py"))
    print(pair)
    dest=D/f"groups-{ds}-s{seed}.json"
    b=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if dest.exists():assert dest.read_bytes()==b
    else:
        with dest.open("xb") as stream:stream.write(b)
    print(sha(dest))
if __name__=="__main__":main(*sys.argv[1:])
