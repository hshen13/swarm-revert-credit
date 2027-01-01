"""Confirm the time direction of excluded exact triggers. No use of evaluation labels.
Use the trainer side reconstruction rather than the verifier. Run from a pinned fit50 worker.
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json,os,sys

D=Path(__file__).resolve().parent
J=D.parent
def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def reason(child,links,inserted,edited):
    """Classify only originally lost children when a replacement was inserted."""
    assert inserted
    def supporting(p):
        return p["wave"]==child["wave"]-1 and p["reader"]!=child["reader"] and p["value"] in links
    assert (child in edited)==any(supporting(p) for p in edited)
    assert all(p in edited for p in inserted)
    if any(supporting(p) for p in inserted):return "direct",0
    if child in edited:return "indirect",0
    candidates=[p for p in inserted if p["value"] in links]
    if not candidates:return "no_match",0
    delays=[p["wave"]-child["wave"]+1 for p in candidates]
    if 0 in delays:return "self",0
    if min(delays)>0:return "too_late",min(delays)
    if max(delays)<0:return "too_early",0
    return "mixed_time",0

def verify(batch,ref):
    for k,z in [("roots","roots"),("cascades","hard_cascades"),("descendants","hard_lost"),
                ("joint_lost","descendants_with_insertion"),("self","self_only"),("direct","saved_direct"),
                ("indirect","saved_indirect")]:
        assert batch[k]==ref.get(z,0)
    assert batch["too_late"]+batch["too_early"]+batch["mixed_time"]==ref.get("wrong_wave_only",0)
    assert batch["no_match"]==ref.get("normalized_only",0)+ref.get("other_value",0)
    assert batch["rescued"]==batch["direct"]+batch["indirect"]
    assert batch["joint_lost"]==sum(batch[k] for k in ("too_late","too_early","mixed_time","self","direct","indirect","no_match"))

def measure(ds,seed,arm=None):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=Path.cwd()
    assert root==Path("/dev/shm/arr_swarm_extend46/fit50")/ds and ds in ("hotpot","musique","wiki")
    assert seed in ("1","2","3","4","5")
    from swarm.tasks import TaskInput
    from swarm.ours_v4 import sentences
    from swarm.ours_a21 import cone
    from swarm.learning46 import reconstruct
    assert ds=="musique" and seed in list("12345")
    if arm is None:
        path=J/f"audit53/availability-{ds}-s{seed}.json"
        prior=read(path)
        assert prior["script"]==sha(J/"audit53/availability.py")
        assert set(prior["runs"])=={a+"-s"+seed for a in ("R0","RD","F-CS","S")}
    else:
        assert arm in ("F-CS","RD","R0","S")
        name=arm+"-s"+seed
        path=J/f"audit61/rescue-musique-{name}.json"
        raw=read(path)
        assert raw["head"]==name and not raw["partial"] and raw["script"]==sha(J/"audit61/rescue.py")
        prior=dict(inputs=raw["inputs"],runtime=raw["runtime"],runs={name:dict(receipt=raw["proof"],
            steps=raw["steps"],totals=raw["baseline"])})
    source=root/"plan/clean/train.inputs.jsonl"
    assert sha(source)==prior["inputs"] and sha(root/"runtime.sha256")==prior["runtime"]
    inputs={x["id"]:TaskInput(x["id"],"T1",x["question"],tuple(x["evidence"]),())
            for x in map(json.loads,source.read_bytes().splitlines())}
    result=dict(script=sha(Path(__file__)),availability=sha(path),heads={})
    for name,record in sorted(prior["runs"].items()):
        home=root/"results/clean_train"/name
        proof=J/f"fit50/verified/{ds}/{name}.json"
        assert sha(proof)==record["receipt"]
        refs=read(proof)["files"]
        assert len(record["steps"])==8
        counts=Counter()
        for idx,step in enumerate(record["steps"],1):
            rows=home/f"update_{idx}/rollout.json"
            assert sha(rows)==refs[rows.relative_to(root).as_posix()]
            batch=Counter()
            for row in read(rows)["rows"]:
                q=inputs[row["problem"]]
                numbered=[sentences(q,h) for h in q.policy_evidence_indices(16)]
                b=row["waves"][-1]["board"]
                writes={(w["wave"],u["reader"]):u for w in row["waves"] for u in w["readers"]}
                for i,orig in enumerate(b):
                    batch["roots"]+=1
                    cut,_=cone(b,writes,i)
                    if len(cut)<=1:continue
                    batch["cascades"]+=1
                    edited,tr=reconstruct(q,numbered,row,i,True)
                    inserted=[p for p in edited if [p["wave"],p["reader"]] in tr["inserted"]]
                    assert len(inserted)==len(tr["inserted"])
                    for j in set(cut)-{i}:
                        c=b[j]
                        batch["descendants"]+=1
                        if c in edited:batch["rescued"]+=1
                        if not inserted:continue
                        batch["joint_lost"]+=1
                        links=writes[c["wave"],c["reader"]]["triggers"]
                        kind,delay=reason(c,links,inserted,edited)
                        batch[kind]+=1
                        if delay:batch["delay_"+str(delay)]+=1
            if arm is None:verify(batch,step["counts"])
            counts.update(batch)
        verify(counts,record["totals"])
        result["heads"][name]=dict(counts)
        print(name,counts)
    if arm is not None:
        result["rescue"]=result.pop("availability")
        p=D/f"timing-{ds}-{name}.json"
    else:p=D/f"timing-{ds}-s{seed}.json"
    data=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
    if p.exists():assert p.read_bytes()==data
    else:
        with p.open("xb") as stream:stream.write(data)
    print(sha(p))

if __name__=="__main__":measure(*sys.argv[1:])
