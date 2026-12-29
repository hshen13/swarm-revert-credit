"""Paired inference for the 28 locked MuSiQue conditions. CPU only."""
from pathlib import Path
import json
import numpy as np

ARMS = ("S","F-CS","F-GS","BL-SHARP","BL-CCPO","BL-LEAD-8")
SEEDS = (1,2,3)
TRAIN = [f"{m}-s{s}" for m in ARMS for s in SEEDS]
CAPS = {m:[f"{m}-{c}" for c in ((512 if m=="direct" else 1024),4096,8192)]
        for m in ("direct","default","thinking")}
REF = sum(CAPS.values(),[])
RUNS = TRAIN+["base"]+REF
PRIMARY = [("S",b) for b in ARMS[1:]]+[("default-8192","default-1024")]
PAIRS = PRIMARY + [("F-CS","F-GS"),("S","base")]+[("S",x) for x in REF]+[
    (l[j],l[i]) for l in CAPS.values() for i,j in ((0,1),(0,2),(1,2))
    if (l[j],l[i]) not in PRIMARY]+[("thinking-"+str(k),"default-"+str(k)) for k in (1024,4096,8192)]
GRID = ("em","f1","cut","parsable","prompt_tokens","completion_tokens","cached_prompt_tokens",
        "calls","cut_calls","seconds","wall_seconds_per_item")
def require(ok,reason):
    if not ok: raise ValueError(reason)

def ci(d,clusters=None):
    """Report question-weighted effects, resampling either questions or entire clusters."""
    rng=np.random.Generator(np.random.PCG64(20261221))
    y=np.asarray(d,dtype=float)
    if clusters is None: clusters=np.arange(len(y))
    _,index=np.unique(clusters,return_inverse=True)
    mass=np.bincount(index)
    total=np.bincount(index,weights=y)
    draws=rng.integers(len(mass),size=(10000,len(mass)))
    estimates=total[draws].sum(axis=1)/mass[draws].sum(axis=1)
    return [float(v) for v in np.quantile(estimates,[.025,.975])]

def sign_flip(d):
    # EM differences are integer multiples of 1/3. Avoid roundoff at ties.
    vals=np.rint(3*np.asarray(d)).astype(np.int32)
    require(np.allclose(vals,3*np.asarray(d)),"not an EM contrast")
    rng=np.random.Generator(np.random.PCG64(20261222))
    observed=abs(vals.sum())
    exceed=0
    for _ in range(100):
        signs=2*rng.integers(2,size=(1000,len(vals)),dtype=np.int32)-1
        exceed+=int(np.sum(np.abs(signs@vals)>=observed))
    return (exceed+1)/100001

def holm(p):
    vals=np.array(p)
    order=np.argsort(vals,kind="stable")
    a=np.minimum(1,np.maximum.accumulate(vals[order]*np.arange(len(p),0,-1)))
    return a[np.argsort(order)].tolist()
def analyze(data):
    masks=data["masks"]
    hops=np.array(data["hops"])
    clusters=np.array(data["clusters"])
    require(len(clusters)==len(hops)==300 and len(set(clusters))==164,"incorrect clusters")
    require([(hops==h).sum() for h in (2,3,4)]==[156,94,50],"incorrect hop composition")
    require(set(data["runs"])==set(RUNS) and len(data["runs"])==28,"incomplete evaluation")
    require(all(len(m)==300 and set(m)<={False,True} and sum(m) for m in masks.values()),"invalid masks")
    require([sum(masks[m]) for m in ("all","no_train_dev_body85","no_old300_body","no_old300_support")]==[300,291,38,121],"mask drift")
    tables={}
    for run,rows in data["runs"].items():
        require(len(rows)==300,"bad row count")
        metrics=GRID+(("unclosed_reasoning",) if run in REF else ("accepted_cards","reader_calls",))
        row={k:np.asarray([x[k] for x in rows],dtype=float) for k in metrics}
        require(all(np.isfinite(a).all() and a.min()>=0 for a in row.values()),"invalid metrics")
        require(set(row["em"])<={0,1} and np.all(row["em"]<=row["parsable"]) and row["f1"].max()<=1,"invalid score")
        if run not in REF:
            for k in ("exact","hop"):
                w=np.array([x[k+"_first_wave"] for x in rows])
                row[k+"_on_board"]=(w>0).astype(float)
                row[k+"_in_wave1"]=(w==1).astype(float)
                row[k+"_later"]=(w>1).astype(float)
        tables[run]=row
    for arm in ARMS:
        tables[arm]={k:np.mean([tables[f"{arm}-s{s}"][k] for s in SEEDS],axis=0)
                     for k in tables[arm+"-s1"]}
    summary={}
    for name,t in tables.items():
        actual=[tables[name]] if name not in ARMS else [tables[f"{name}-s{s}"] for s in SEEDS]
        summary[name]={"mean":{k:float(v.mean()) for k,v in t.items()},
                       "correct":[int(r["em"].sum()) for r in actual],
                       "median_episode_seconds":float(np.median(np.concatenate([a["seconds"] for a in actual]))),
                       "truncated_items":int(sum(a["cut"].sum() for a in actual)),
                       "unparsable_items":int(sum(300-a["parsable"].sum() for a in actual)),
                       "hop_em":{str(h):float(t["em"][hops==h].mean()) for h in (2,3,4)}}
    tests={}
    for m,n in PAIRS:
        a,b=tables[m],tables[n]
        d=a["em"]-b["em"]
        f=a["f1"]-b["f1"]
        r={"em":float(d.mean()),"ci":ci(d),"cluster_ci":ci(d,clusters),
           "f1":float(f.mean()),"f1_ci":ci(f),"wins":int((d>0).sum()),"losses":int((d<0).sum()),
           "unchanged":int((d==0).sum()),"primary":(m,n) in PRIMARY}
        if (m,n) in PRIMARY:
            r["p"]=sign_flip(d)
            r["subsets"]={}
            for key,mask in masks.items():
                v=d[np.asarray(mask,dtype=bool)]
                r["subsets"][key]={"n":len(v),"em":float(v.mean()),"ci":ci(v)}
        if m in ARMS and n in ARMS:
            r["matched_seed_em"]=[float((tables[f"{m}-s{s}"]["em"]-tables[f"{n}-s{s}"]["em"]).mean()) for s in SEEDS]
        if "exact_on_board" in a and "exact_on_board" in b:
            r["board"]={}
            for k in ("exact_on_board","exact_in_wave1","exact_later","hop_on_board","hop_in_wave1","hop_later"):
                e=a[k]-b[k]
                r["board"][k]={"delta":float(e.mean()),"ci":ci(e)}
        tests[m+" vs "+n]=r
    family=[tests[m+" vs "+n] for m,n in PRIMARY]
    for r,value in zip(family,holm([r["p"] for r in family]),strict=True): r["p_holm"]=value
    return {"runs":summary,"contrasts":tests,"question_count":300,"cluster_count":164,
            "scales":"Differences use fractions. Multiply by 100 for percentage points.",
            "uncertainty":"Paired by question, conditional on these training runs. Cluster sensitivity resamples support components."}

if __name__=="__main__":
    data=json.loads(Path("observations.json").read_bytes())
    print(json.dumps(analyze(data),sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2))
