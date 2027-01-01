"""Count distinct training questions without exporting identifiers or any text."""
from availability import sha,load,module,analyze,D,J
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,os

METRICS=("hard_cascades","descendants_with_insertion","wrong_wave_only","self_only","rescued_roots",
         "shared_set_changed","retained_trigger_set_changed","with_insert","insert_same_wave","shared_children")
def main(ds,seed):
    assert __debug__ and ds in ("wiki","hotpot","musique") and seed in ("1","2","3","4","5")
    root=Path.cwd()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and root==Path("/dev/shm/arr_swarm_extend46/fit50")/ds
    p=D/f"availability-{ds}-s{seed}.json"
    info=load(p)
    assert sha(D/"availability.py")==info["script"] and sha(root/"runtime.sha256")==info["runtime"]
    source=root/"plan/clean/train.inputs.jsonl"
    assert sha(source)==info["inputs"]
    inputs={x["id"]:x for x in map(json.loads,source.read_bytes().splitlines())}
    assert len(inputs)==128 and all(set(x)=={"question","id","evidence"} for x in inputs.values())
    v=module("v",root/"train/verify_train.py")
    heads=sorted(info["runs"])
    sets={k:{name:set() for name in heads} for k in METRICS}
    counts={}
    for name in heads:
        a=info["runs"][name]
        ref=J/f"fit50/verified/{ds}/{name}.json"
        assert sha(ref)==a["receipt"]
        hashes=load(ref)["files"]
        used=Counter()
        freq=Counter()
        for step in a["steps"]:
            z=step["step"]
            f=root/f"results/clean_train/{name}/update_{z}/rollout.json"
            assert sha(f)==hashes[f.relative_to(root).as_posix()]
            total=Counter()
            for row in load(f)["rows"]:
                k=row["problem"]
                used[k]+=1
                c=analyze(row,inputs[k],v)
                total.update(c)
                for m in METRICS:
                    if c[m]:
                        sets[m][name].add(k)
                        freq[m]+=1
            assert total==step["counts"]
        assert set(used)==set(inputs) and set(used.values())=={4}
        counts[name]={m:dict(questions=len(sets[m][name]),episodes=freq[m]) for m in METRICS}
    groups={}
    for metric,m in sets.items():
        cover=Counter(sum(k in ids for ids in m.values()) for k in inputs)
        groups[metric]=dict(distinct=128-cover[0],by_number_of_arms=dict(sorted(cover.items())))
    out=dict(availability=sha(p),script=sha(Path(__file__)),training_questions=len(inputs),heads=counts,all_arms=groups)
    dest=D/f"coverage-{ds}-s{seed}.json"
    b=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if dest.exists():assert dest.read_bytes()==b
    else:
        with dest.open("xb") as f:f.write(b)
    print(sha(dest),groups)
if __name__=="__main__":main(*sys.argv[1:])
