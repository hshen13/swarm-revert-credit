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

def measure(ds,seed):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=Path.cwd()
    assert root==Path("/dev/shm/arr_swarm_extend46/fit50")/ds and ds in ("hotpot","musique","wiki")
    assert seed in ("1","2","3","4","5")
    from swarm.tasks import TaskInput
    from swarm.ours_v4 import sentences
    from swarm.ours_a21 import cone
    from swarm.learning46 import reconstruct
    path=D/f"availability-{ds}-s{seed}.json"
    prior=read(path)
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
                        candidates=[p for p in inserted if p["value"] in links]
                        timely=[p for p in candidates if p["wave"]==c["wave"]-1]
                        if not candidates:kind="no_match"
                        elif any(p["reader"]!=c["reader"] for p in timely):kind="direct"
                        elif timely:kind="self"
                        elif all(p["wave"]>=c["wave"] for p in candidates):kind="too_late"
                        elif all(p["wave"]<c["wave"]-1 for p in candidates):kind="too_early"
                        else:kind="mixed_time"
                        batch[kind]+=1
                        if kind=="too_late":
                            batch["delay_"+str(min(p["wave"]-c["wave"]+1 for p in candidates))]+=1
            ref=step["counts"]
            for k,z in [("roots","roots"),("cascades","hard_cascades"),("descendants","hard_lost"),
                        ("joint_lost","descendants_with_insertion"),("self","self_only"),("direct","saved_direct")]:
                assert batch[k]==ref.get(z,0)
            assert batch["too_late"]+batch["too_early"]+batch["mixed_time"]==ref.get("wrong_wave_only",0)
            counts.update(batch)
        result["heads"][name]=dict(counts)
        print(name,counts)
    p=D/f"timing-{ds}-s{seed}.json"
    data=(json.dumps(result,sort_keys=True,indent=2)+"\n").encode()
    if p.exists():assert p.read_bytes()==data
    else:
        with p.open("xb") as stream:stream.write(data)
    print(sha(p))

if __name__=="__main__":measure(*sys.argv[1:])
