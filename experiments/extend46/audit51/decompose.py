"""Break down shadow.py static training contrasts using the same scoring rules. No model calls."""
from collections import Counter
from pathlib import Path
import os, sys, math, json, importlib.util

def main(head, k):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    w=Path.cwd().resolve()
    assert w.parent==Path("/dev/shm/arr_swarm_extend46/fit50")
    arm,seed=head.split("-s")
    assert arm in ("F-CS","S","R0","RD") and seed in list("12345") and k in list("12345678")
    spec=importlib.util.spec_from_file_location("ver",w/"train/verify_train.py")
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    tasks,_=v.sources()
    folder=w/"results/clean_train"/head/("update_"+k)
    j=Path(__file__).resolve().parents[1]
    receipt=j/f"fit50/verified/{w.name}/{head}.json"
    proof=v.read(receipt)
    assert proof["backend"]=="trainer_union50" and proof["run"]==head
    assert proof["runtime"]==v.file_sha(w/"runtime.sha256") and proof["optimizer_steps"]==64
    info=v.read(folder/"summary.json",proof["files"][f"results/clean_train/{head}/update_{k}/summary.json"])
    archive=j/f"audit50/shadow-{w.name}-{head}-{k}.json"
    st=v.read(archive)
    assert st["source"]==v.file_sha(folder/"summary.json") and st["script"]==v.file_sha(j/"audit50/shadow.py")
    assert (arm,int(seed),int(k))==(info["arm"],info["seed_index"],info["step"])
    for name,h in info["files"].items():
        assert v.file_sha(folder/name)==h
    rows=v.read(folder/"rollout.json")["rows"]
    scores=v.read(folder/"scores.json")
    outputs=v.read(folder/"advantages.json")["outputs"]
    _,report=v.board_credit(arm,rows,tasks,scores,info,prompts)
    assert report["path"]=="trainer_union50" and len(rows)==64
    d=scores["scoring"]
    table=d["union_calls"]
    idx=d["union_index"]
    result=Counter()
    ppos=len(idx["D"])
    n=0
    changes={key:[] for key in ("S_vs_FCS","RD_vs_R0","interaction")}
    posted={(x["episode"],x.get("wave"),x.get("reader")):x["advantage"] for x in outputs}
    for j,r in enumerate(rows):
        q,gold=tasks[r["problem"]]
        groups=prompts.aliases(gold)
        binary=v.BINARY46 and len(gold)==1 and v.norm(gold[0]) in ("yes","no")
        def gate(cards):
            have={v.norm(c["value"]) for c in cards}
            return tuple(binary or any(v.norm(a) in have for a in g) for g in groups)
        def score(cards,g):
            have={v.norm(c["value"]) for c in cards}
            vals=[math.exp(math.fsum(table[i]["tokens"])) for i in g]
            return sum(p for p,names in zip(vals,groups,strict=True)
                       if binary or any(v.norm(a) in have for a in names))
        board=r["waves"][-1]["board"]
        links={(m["wave"],a["reader"]):a["triggers"] for m in r["waves"] for a in m["readers"]}
        assert idx["D"][n]==idx["H"][n]==idx["P"][n]==idx["G"][j]
        base=score(board,idx["D"][n])
        assert base==scores["factual"][r["episode"]][int(not binary)]
        n+=1
        for i,c in enumerate(board):
            direct=board[:i]+board[i+1:]
            hard,_=v.edit(board,links,i,True)
            re,t0=v.replay46(r,q,i,False)
            rd,td=v.replay46(r,q,i,True)
            casc=direct!=hard
            extra=re!=rd
            assert not extra or casc
            saved=len(rd)-len(td["inserted"])-len(hard)
            assert saved>=0
            result.update(roots=1,hard_cascades=int(casc),repaired_cascades=int(extra),
                          inserted=len(td["inserted"]),roots_with_insertion=int(bool(td["inserted"])),
                          saved_original_descendants=saved,roots_with_rescue=int(saved>0))
            a=base-score(direct,idx["D"][n])
            b=base-score(hard,idx["H"][n])
            u=base-score(re,idx["P"][n])
            z=u if not extra else base-score(rd,idx["P"][ppos])
            gate_change=gate(direct)!=gate(re) or gate(hard)!=gate(rd)
            joint=casc and (direct!=re or hard!=rd)
            term=(z-u)-(b-a)
            if not joint:assert term==0
            result.update(joint=int(joint),joint_gate_change=int(joint and gate_change),
                joint_saved=int(joint and saved>0),joint_insertion_asymmetry=int(joint and td["inserted"]!=t0["inserted"]),
                any_gate_change=int(gate_change),direct_score_changed=int(a!=u),recursive_score_changed=int(b!=z))
            if term:
                result.update(binary=int(binary),nonbinary=int(not binary),saved=int(saved>0),
                    gate_changed=int(gate_change),gate_unchanged=int(not gate_change),
                    insertions_differ=int(td["inserted"]!=t0["inserted"]),positive=int(term>0),negative=int(term<0))
            if extra:ppos+=1
            if not casc:assert idx["D"][n]==idx["H"][n] and a==b
            if not extra:assert z==u
            assert posted[r["episode"],c["wave"],c["reader"]]=={"S":b,"F-CS":a,"R0":u,"RD":z}[arm]
            n+=1
            for key,delta in (("S_vs_FCS",b-a),("RD_vs_R0",z-u),("interaction",(z-u)-(b-a))):
                if delta:changes[key].append((delta,r["problem"],r["episode"]))
            result.update(hard_sign_flips=int(a*b<0),repaired_sign_flips=int(u*z<0))
    assert n==len(idx["D"])==len(idx["H"]) and ppos==len(idx["P"]) and len(rows)==len(idx["G"])
    def stats(values):
        return dict(changed=len(values),affected_questions=len({x[1] for x in values}),
                    affected_rollouts=len({x[2] for x in values}),gt_1em3=sum(abs(x[0])>.001 for x in values),
                    sum_abs=math.fsum(abs(x[0]) for x in values),sum_signed=math.fsum(x[0] for x in values))
    rec=dict(dataset=w.name,head=head,step=int(k),training_only=True,
             script=v.file_sha(Path(__file__)),runtime=v.file_sha(w/"runtime.sha256"),
             source=v.file_sha(folder/"summary.json"),union_sha256=d["union_sha256"],physical=len(table),
             scope="Four static rules on one set of measured training logits. No new model responses.",
             counts=dict(result),contrasts={key:stats(a) for key,a in changes.items()})
    assert rec["contrasts"]==st["contrasts"] and all(result[k]==v for k,v in st["counts"].items())
    return result,v.file_sha(archive),v.file_sha(receipt)

def audit(head):
    combined=Counter()
    steps=[]
    for step in range(1,9):
        counts,shadow,source=main(head,str(step))
        combined.update(counts)
        steps.append(dict(step=step,counts=dict(counts),shadow=shadow))
    from hashlib import sha256
    script=Path(__file__).resolve()
    ds=Path.cwd().name
    out=script.parent/f"decomp-{ds}-{head}.json"
    data=dict(script=sha256(script.read_bytes()).hexdigest(),head=head,dataset=ds,receipt=source,
        totals=dict(combined),steps=steps,scope="Paired static training scores. No new model responses.",
        definitions=dict(joint="hard cascade with either board changed by re-admission",
          gate="eligibility flags for reference aliases, always on for binary questions",
          sign="positive or negative interaction between recursion and re-admission in raw credit"))
    raw=(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if out.exists():assert out.read_bytes()==raw
    else:
        with out.open("xb") as f:f.write(raw)
    print(sha256(raw).hexdigest(),dict(combined))

if __name__=="__main__":audit(*sys.argv[1:])
