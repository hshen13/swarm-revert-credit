"""Which insertions could actually keep a descendant? Only completed training records.
No generation, no references, no held split, no export of text, IDs or prompts.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import importlib.util,json,os,sys
D=Path(__file__).resolve().parent
J=D.parent

def sha(p):return sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def analyze(row,q,ver):
    board=row["waves"][-1]["board"]
    hands=ver.hands_for(q)
    docs=q["evidence"]
    edges={(w["wave"],a["reader"]):a["triggers"] for w in row["waves"] for a in w["readers"]}
    def triggers(b,c):return ver.triggers(b,c["wave"],c["reader"],hands[c["reader"]],docs)
    def key(c):return c["wave"],c["reader"]
    claimed={key(c) for c in board}
    for c in board:
        if c["wave"]>1:assert triggers(board,c)==edges[key(c)] and edges[key(c)]
    result=Counter(roots=len(board))
    for i,parent in enumerate(board):
        hard,shared=ver.edit(board,edges,i,True)
        alt,trace=ver.replay46(row,q,i,True)
        inserted=[c for c in alt if key(c) not in claimed]
        assert [list(key(c)) for c in inserted]==trace["inserted"]
        lost=[c for c in board if c!=parent and c not in hard]
        assert all(c in alt for c in hard)
        result.update(hard_cascades=bool(lost),hard_lost=len(lost),shared_roots=bool(shared),
                      inserted=len(inserted),with_insert=bool(inserted),joint=bool(lost and inserted),
                      shared_children=len(shared),rescued_roots=any(c in alt for c in lost))
        for z in inserted:
            result["insert_same_wave" if z["wave"]==parent["wave"] else "insert_later"]+=1
        for child in lost:
            w,r=key(child)
            references=edges[w,r]
            exact=[x for x in inserted if x["value"] in references]
            ontime=[x for x in exact if x["wave"]==w-1]
            direct=any(x["reader"]!=r for x in ontime)
            rescued=child in alt
            # Indirect rescue by a restored intermediate is possible too.
            retained=[x for x in alt if x["wave"]==w-1 and x["reader"]!=r and x["value"] in references]
            assert rescued==bool(retained)
            now=triggers(alt,child)
            if direct:reason="saved_direct"
            elif rescued:reason="saved_indirect"
            elif not inserted:reason="no_insert"
            elif ontime:reason="self_only"
            elif exact:reason="wrong_wave_only"
            elif any(ver.norm(x["value"]) in set(map(ver.norm,references)) for x in inserted):
                reason="normalized_only"
            else:reason="other_value"
            result[reason]+=1
            result["lost_reachable_on_new_route"]+=int(bool(now) and not rescued)
            result["descendants_with_insertion"]+=int(bool(inserted))
        for j in shared:
            child=board[j]
            after=triggers(alt,child)
            before=edges[key(child)]
            assert after and child in alt
            result["shared_set_changed"]+=int(set(after)!=set(before))
        for c in hard:
            if c["wave"]<=parent["wave"]:continue
            result["retained_later"]+=1
            result["retained_trigger_set_changed"]+=int(set(triggers(alt,c))!=set(edges[key(c)]))
    return result

def main(ds,seed):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=Path.cwd()
    assert ds in ("wiki","hotpot","musique") and seed in ("1","2","3","4","5")
    assert root==Path("/dev/shm/arr_swarm_extend46/fit50")/ds
    v=module("ver",root/"train/verify_train.py")
    cost=module("cost",J/"audit50/cost.py")
    src=root/"plan/clean/train.inputs.jsonl"
    assert sha(src)==load(src.parent/"split_audit.json")["files_sha256"][src.name]
    data={q["id"]:q for q in map(json.loads,src.read_bytes().splitlines())}
    assert len(data)==128 and all(set(q)=={"id","question","evidence"} for q in data.values())
    out=dict(scope="Static routing on training rollouts. No regeneration or new labels.",dataset=ds,
             seed=int(seed),runtime=sha(root/"runtime.sha256"),inputs=sha(src),runs={},
             script=sha(Path(__file__)),verifier=sha(root/"train/verify_train.py"),cost=sha(J/"audit50/cost.py"))
    first=None
    for arm in ("F-CS","S","R0","RD"):
        name=arm+"-s"+seed
        receipt=J/f"fit50/verified/{ds}/{name}.json"
        proof=load(receipt)
        assert (proof["run"],proof["dataset"],proof["runtime"],proof["backend"])==(name,ds,out["runtime"],"trainer_union50")
        assert not proof["review"] and all(sha(root/k)==h for k,h in proof["files"].items())
        folder=root/"results/clean_train"/name
        config=load(folder/"config.json")
        budget,total,steps,ids=Counter(),Counter(),[],Counter()
        for i in range(1,9):
            path=folder/f"update_{i}"
            charge,union=cost.inspect_update(path,config)
            rows=load(path/"rollout.json")["rows"]
            batch=Counter()
            for row in rows:
                ids[row["problem"]]+=1
                batch.update(analyze(row,data[row["problem"]],v))
            assert batch["roots"]==charge["posts"]
            if i==1:
                if first is None:first=batch
                assert first==batch and union==proof["union_sha256"]
            budget.update(charge)
            total.update(batch)
            steps.append(dict(step=i,counts=dict(batch),summary=sha(path/"summary.json")))
        assert set(ids)==set(data) and set(ids.values())=={4}
        assert total["hard_lost"]==sum(total[x] for x in ("no_insert","wrong_wave_only","self_only",
                                          "normalized_only","other_value","saved_direct","saved_indirect"))
        assert total["insert_same_wave"]+total["insert_later"]==total["inserted"]
        print(name,total)
        out["runs"][name]=dict(receipt=sha(receipt),totals=dict(total),steps=steps,budget=dict(budget))
    p=D/f"availability-{ds}-s{seed}.json"
    b=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open("xb") as stream:stream.write(b)
    print(p.name,sha(p))

if __name__=="__main__":main(*sys.argv[1:])
