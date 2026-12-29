"""Reproduce F-RP vs the four specified controls, using anonymous outcomes only."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect import FROZEN, RUNS, require

PACKAGE = "1b7d1938f63921e5799f5187681ed31d565302f9c4979a3092213b899a7381d7"
PRIMARY=("F-CS","S","RLOO-default-8192","RLOO-thinking-8192")
CONTROL=PRIMARY+("F-GS",)
MAIN="F-RP"
SEEDS=(1,2,3)
RANDOM_SEED=20261221
REPS=10000


def controls(path):
    if path.is_dir():
        def restored(name,pin):
            path0=path/name
            require(not path0.is_symlink() and path0.resolve().is_relative_to(path.resolve()),name)
            data=path0.read_bytes()
            require(sha256(data).hexdigest()==pin,"changed reference member "+name)
            return json.loads(data)
        left=restored('followup/observations.json',FROZEN['observations'])
        solo=restored('interventions/derived/solo_observations.json',FROZEN['solo'])
        costs=restored('followup/costs.json','fa5a70c39c8f1f900eafb696c0bcf345f2e5097588e73852f909ff4173693e6c')['training']
        return left,solo,costs
    require(sha256(path.read_bytes()).hexdigest()==PACKAGE,"unexpected reference package")
    with ZipFile(path) as archive:
        def load(name,pin):
            b=archive.read(name)
            require(sha256(b).hexdigest()==FROZEN[pin],"changed archive member "+name)
            return json.loads(b)
        old=load("followup/observations.json","observations")
        solo=load("interventions/derived/solo_observations.json","solo")
        costs=json.loads(archive.read("followup/costs.json"))["training"]
    return old,solo,costs


def boot(y,labels):
    # One cluster contributes its outcomes and its number of questions on every draw.
    _,groups=np.unique(labels,return_inverse=True)
    size=np.bincount(groups)
    total=np.bincount(groups,weights=y)
    rng=np.random.Generator(np.random.PCG64(RANDOM_SEED))
    draws=rng.integers(len(size),size=(REPS,len(size)))
    estimates=total[draws].sum(axis=1)/size[draws].sum(axis=1)
    return (100*np.quantile(estimates,[.025,.975])).tolist()


def exact_test(d,labels):
    """Two-sided cluster sign flips. Integer counts avoid floating point tail ties."""
    require(np.issubdtype(np.asarray(d).dtype, np.integer),"expected paired count differences")
    groups=np.unique(labels,return_inverse=True)[1]
    weights=np.bincount(groups,weights=d).astype(np.int64)
    threshold=abs(int(weights.sum()))
    # Enumerate the distribution by dynamic programming, dropping all-zero clusters.
    mass={0:1}
    k=0
    for weight in map(int,weights):
        if not weight: continue
        updated=Counter()
        for point,n in mass.items():
            updated[point+weight]+=n
            updated[point-weight]+=n
        mass=updated
        k+=1
    tail=sum(n for x,n in mass.items() if abs(x)>=threshold)
    require(sum(mass.values())==2**k,"bad sign distribution")
    return Fraction(tail,2**k), k


def holm(p):
    out={}
    prev=Fraction(0,1)
    for j,k in enumerate(sorted(p,key=p.get)):
        prev=min(Fraction(1,1),max(prev,p[k]*(len(p)-j)))
        out[k]=float(prev)
    return out


def group_rows(name,old,solo,new):
    if name.startswith("RLOO-"):
        rows=[solo[f"RLOO-s{i}-"+name[5:]] for i in SEEDS]
    else:
        source=new if name==MAIN else old["runs"]
        rows=[source[f"{name}-s{i}"] for i in SEEDS]
    require(all(len(x)==300 for x in rows), "paired sample size")
    def field(k):
        return np.asarray([[q[k] for q in seed] for seed in rows])
    out={k:field(k) for k in ("em","f1","cut","parsable","prompt_tokens","completion_tokens",
                               "calls","cached_prompt_tokens","wall_seconds_per_item")}
    for k,x in out.items():
        require(np.isfinite(x).all() and np.min(x)>=0,"invalid "+k)
    require(np.isin(out["em"],[0,1]).all() and (out["em"]<=out["parsable"]).all()
            and out["f1"].max()<=1,"invalid scores")
    out["em"]=out["em"].astype(np.int64)
    if "exact_first_wave" in rows[0][0]:
        for k in ("exact","hop"):
            w=field(k+"_first_wave")
            require(np.isin(w,[0,1,2,3,4]).all(),"invalid wave")
            out[k+"_first"]=w==1
            out[k+"_ever"]=w>0
            out[k+"_added"]=w>1
    return out


def describe(values,hops):
    x=values["em"]
    return dict(correct_by_seed=x.sum(axis=1).tolist(),em_pct_by_seed=(100*x.mean(axis=1)).tolist(),
                em_pct=100*float(x.mean()),f1_pct=100*float(values["f1"].mean()),
                successes=int(x.sum()),n_episodes=x.size,n_questions=x.shape[1],
                cut_episodes=int(values["cut"].sum()),unparsed=int((values["parsable"]==0).sum()),
                hop_em_pct={str(h):100*float(x[:,hops==h].mean()) for h in (2,3,4)},
                episode_means={k:float(v.mean()) for k,v in values.items() if k not in ("em","f1")},
                coverage_counts={k:int(values[k].sum()) for k in values if k.startswith(("exact_","hop_"))})


def contrast(arm,left,right,clusters,masks,hops):
    delta=left["em"]-right["em"]
    d=delta.sum(axis=0)
    avg=d/3
    out=dict(contrast=f"F-RP minus {arm}",unit="percentage points",
             estimate=100*float(avg.mean()),by_seed=(100*delta.mean(axis=1)).tolist(),
             f1_delta=100*float((left["f1"]-right["f1"]).mean()),
             cluster_ci=boot(avg,clusters),question_ci=boot(avg,np.arange(len(d))),
             wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
             discordant_pairs=dict(win=int((delta>0).sum()),loss=int((delta<0).sum())),
             per_question_net_correct_of_three=d.tolist(),
             hop_differences={str(h):100*float(avg[hops==h].mean()) for h in (2,3,4)},
             subsets={})
    for key,mask in masks.items():
        use=np.asarray(mask)
        require(len(use)==300 and use.dtype==bool and use.any(),"invalid mask")
        out["subsets"][key]=dict(n=int(use.sum()),effect=100*float(avg[use].mean()),
                                   cluster_ci=boot(avg[use],clusters[use]))
    if arm not in PRIMARY:
        return out,None
    p,k=exact_test(d,clusters)
    out.update(p_two_sided=float(p),nonzero_clusters=k)
    return out,p


def analyze(bundle,package):
    require(bundle["control_sha256"]==FROZEN and bundle["seals"]["n"]==900,"control or receipt drift")
    new=bundle["observations"]
    require(set(new)==set(RUNS),"missing arm")
    h=sha256((json.dumps(new,sort_keys=True,allow_nan=False)+"\n").encode()).hexdigest()
    require(h==bundle["seals"]["observations"],"modified observations")
    old,solo,costs=controls(package)
    clusters,hops=np.array(old["clusters"]),np.array(old["hops"])
    require(len(clusters)==len(hops)==300 and len(set(clusters))==164,"cluster drift")
    require([(hops==k).sum() for k in (2,3,4)]==[156,94,50],"hop drift")
    arms={k:group_rows(k,old,solo,new) for k in (MAIN,*CONTROL)}
    tables={k:describe(v,hops) for k,v in arms.items()}
    tests={}
    pvals={}
    for arm in CONTROL:
        tests[arm],p=contrast(arm,arms[MAIN],arms[arm],clusters,old["masks"],hops)
        if p is not None:
            pvals[arm]=p
    require(set(pvals)==set(PRIMARY),"wrong correction family")
    for arm,p in holm(pvals).items():
        tests[arm]["p_holm"]=p
    counts=Counter()
    increments=Counter()
    steps=[]
    for run in RUNS:
        t=bundle["training"][run]
        require(t["initial"]["rows"]==64 and len(t["updates"])==8, "unpaired first update")
        counts.update(t["totals"])
        steps.extend(t["updates"])
    require(len(steps)==24 and sum(u["repair_counts"]["edits"] for u in steps)==counts["edits"],
            "wrong edit count")
    require(all(u["batch_design"]=="independent" for u in steps),"combined-batch exploratory attempt excluded")
    effects=Counter()
    for u in steps:
        effects.update(u["direct_effects"])
        increments.update({k:u[k] for k in ["credit_tokens","rollout_tokens","scoring_seconds",
                    "separate_repair_seconds","scoring_retries",
                    "zero_gradient_steps"]})
    extras=sum(u["extra_board_tokens"] for u in steps)
    training=dict(edits=dict(counts),cost_including_repairs=dict(increments),
        same_rollout_advantages=dict(effects),absolute_score_change=sum(u["absolute_score_change"] for u in steps),
        first_update_vs_revert={k:t["alignment"] for k,t in bundle["training"].items()},
        matched_update_audit={k:[u["vs_revert"] for u in t["updates"]] for k,t in bundle["training"].items()},
        score_paths=dict(Counter(u["score_path"] for u in steps)),
        tokens_only_for_repair_queries=extras,baseline_score_tokens=increments["credit_tokens"]-extras,
        control_credit_tokens={k:sum(u["credit"]["prompt_tokens"]+u["credit"]["completion_tokens"]
            for s in SEEDS for u in costs[f"{k}-s{s}"]) for k in ("S","F-CS","F-GS")},
        matching_by_seed={arm:{name:dict(
            equal_weight_updates=sum(u[arm]["same_weights"] for u in t["updates"]),
            equal_moment_updates=sum(u[arm]["same_moments"] for u in t["updates"]),
            same_final_weights=t["updates"][-1][arm]["same_weights"],
            equal_gradient_norm_steps=sum(u[arm]["equal_grad_norms"] for u in t["updates"]))
            for name,t in bundle["training"].items()} for arm in ("S","F-CS","F-GS","RLOO")},
        lease_seconds={k:sum(x["seconds"] for x in bundle["leases"] if x["kind"]==k)
                       for k in ("train","eval")})
    return dict(seals=bundle["seals"],numpy=np.__version__,reference_zip_sha256=PACKAGE,
                inference=dict(question_count=300,clusters=164,bootstrap_reps=REPS,seed=RANDOM_SEED,
                    test="Exact two-sided sign flips of cluster totals, Holm on four comparisons",
                    primary="F-RP minus F-CS",status="Exploratory reuse of the previously inspected questions"),
                results=tables,comparisons=tests,training=training,evaluation_alignment=bundle["evaluation"],
                limits=["Intervals describe resampled evaluation questions for fixed checkpoints and omit retraining uncertainty.",
                        "Matching gradient norms need not imply matching gradient vectors.",
                        "Equal update counts do not equate compute. Include independent repair passes and failed attempts.",
                        "An independent repair pass preserves S batches. Repaired scores can still depend on batching.",
                        "A change in a synchronized score can round to zero in the final advantage subtraction."])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("evidence",type=Path)
    parser.add_argument("package",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=json.loads(args.evidence.read_bytes().decode("utf-8-sig"))
    answer=analyze(data,args.package)
    answer["evidence_sha256"]=sha256(args.evidence.read_bytes()).hexdigest()
    raw=(json.dumps(answer,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if args.output.exists():
        require(args.output.read_bytes()==raw,"refuse to replace a different analysis")
    else:
        args.output.write_bytes(raw)
    print("Result file SHA-256",sha256(raw).hexdigest())
    for name,row in answer["results"].items():
        print(name,row["correct_by_seed"],f'EM {row["em_pct"]:.2f}')
    for name,t in answer["comparisons"].items():
        print(name,f'delta {t["estimate"]:+.2f}',t["cluster_ci"],"Holm",t.get("p_holm","descriptive"))
