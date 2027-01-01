"""Cross-dataset paired QA analysis. Python 3.10+, NumPy >=1.22.
Usage: python -B analyze.py hotpot.json wiki.json summary.json
Only fixed labels and numerical aggregates are exported. No training or model calls.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

N, REPS, SEED = 300, 10000, 20261221
DATASETS = ("hotpot", "wiki")
FAMILY_SIZES = {"primary":24, "grid":96, "live":6}
ARMS = ("S", "F-CS", "F-GS")
SEEDS = (1, 2, 3)
PAIRS = (("S", "F-GS"), ("F-CS", "F-GS"), ("S", "F-CS"))
RULES = ("first", "recent", "random", "bm25")
CAPS = (1, 2, 4, 8)
GRID = tuple((rule, k) for rule in RULES for k in CAPS)
CONTROLS = tuple((rule,0) for rule in ("full","empty","head","own","firstwave","live"))
PRIMARY = ("full","transfer","average","attenuation")
CELLS = CONTROLS + GRID
METRICS = ("cards", "available", "em", "f1", "prompt_tokens", "completion_tokens", "cut", "parsable")
TOTAL = len(CELLS)*len(ARMS)*len(SEEDS)*N


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def clusters(values):
    require(isinstance(values,list) and len(values)==N and all(type(v) is int for v in values),
            "expected 300 integer support labels")
    require(set(values)==set(range(len(set(values)))), "clusters must use consecutive integers from zero")
    return np.asarray(values,dtype=np.int64)


def bank(shape):
    return {key:np.zeros(shape,dtype=np.float64 if key=="f1" else np.int64)
            for key in (*METRICS,"shortfall","own_shortfall")}


NEED = {"rule","k","arm","seed","item",*METRICS}


def insert(x,seen,ix,r,num):
    require(not seen[ix], f"duplicate experimental key at row {num}")
    seen[ix] = True
    for key in METRICS:
        value = r[key]
        if key=="f1":
            ok = type(value) in (bool,float,int) and 0<=value<=1 and math.isfinite(value)
        elif key in ("em","cut","parsable"):
            ok = type(value) in (bool,int,float) and value in (0,1)
        else:
            ok = type(value) is int and 0<=value<2**31
        require(ok, f"invalid {key} at row {num}")
        x[key][ix] = value
    require(r["cards"]<=r["available"],f"too many displayed cards at row {num}")


def baseline_rows(rows):
    """Baseline slices never enter the paired significance tests."""
    require(isinstance(rows,list) and len(rows) in (2*N,5*N),"incomplete baseline inventory")
    specs = {("base","live"):(0,), ("base","full"):(0,)}
    if len(rows)==5*N:
        specs["Solo","long"]=SEEDS
    tables = {key:bank((1,len(seeds),N)) for key,seeds in specs.items()}
    seen = {key:np.zeros(t["em"].shape,dtype=bool) for key,t in tables.items()}
    for num,r in enumerate(rows):
        require(isinstance(r,dict) and NEED<=r.keys(),f"missing baseline field at row {num}")
        pair = r["arm"],r["rule"]
        seed,item = r["seed"],r["item"]
        require(pair in specs and type(r["k"]) is int and r["k"]==0 and
                type(seed) is int and seed in specs[pair] and type(item) is int and 0<=item<N,
                f"bad baseline assignment at row {num}")
        insert(tables[pair],seen[pair],(0,specs[pair].index(seed),item),r,num)
    require(all(b.all() for b in seen.values()),"missing baseline")
    require(all(not t["cards"].any() for (a,_),t in tables.items() if a=="Solo"),"solo cannot use cards")
    base = tables["base","full"]
    require(np.array_equal(base["cards"],base["available"]),"base full inventory")
    return base["cards"][0,0], [describe(a,r,0,tables[a,r],seeds) for (a,r),seeds in specs.items()]


def index(rows,base):
    """Use explicit keys. Views with the same question/seed share an inventory per arm."""
    require(isinstance(rows,list) and len(rows)==TOTAL,f"expected {TOTAL} rows")
    x = bank((len(CELLS),len(ARMS),len(SEEDS),N))
    seen = np.zeros(x["em"].shape,dtype=bool)
    for num,r in enumerate(rows):
        require(isinstance(r,dict) and NEED<=r.keys(),f"missing field at row {num}")
        cell = r["rule"],r["k"]
        seed,item,arm = r["seed"],r["item"],r["arm"]
        require(type(cell[1]) is int and cell in CELLS and arm in ARMS and
                type(seed) is int and seed in SEEDS and type(item) is int and 0<=item<N,
                f"invalid experimental key at row {num}")
        insert(x,seen,(CELLS.index(cell),ARMS.index(arm),seed-1,item),r,num)
    require(seen.all(),"incomplete experimental grid")
    a = x["cards"][0]
    common = a.min(axis=0)
    for i,(rule,cap) in enumerate(CELLS):
        require(np.all(x["available"][i]==(base if rule=="head" else a)), f"source inventory changed in {rule}")
        if cap:
            require(np.all(x["cards"][i]==np.minimum(cap,common)), "three-way cardinality match failed")
            x["shortfall"][i] = cap-x["cards"][i]
            x["own_shortfall"][i] = np.maximum(0,cap-a)
        elif rule=="empty":
            require(not x["cards"][i].any(),"empty readout has visible cards")
        elif rule!="firstwave":
            require(np.array_equal(x["cards"][i],x["available"][i]),f"incomplete {rule} board")
    return x


def exact(sums):
    """Two-sided inclusive sign-flip test of integer component sums, using arbitrary precision.

    For magnitudes w, assigning a minus to a subset gives sum(w) - 2*subset_sum.
    A nonzero absolute observation has two disjoint, equiprobable tails. Compute just
    one of them. Flipping a zero component has no effect on the fraction.
    """
    values = list(sums)
    require(all(isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) for x in values),
            "sign-flip inputs must be integer sums")
    weights = sorted(abs(int(v)) for v in values if v)
    target = abs(sum(map(int,values)))
    if target==0:
        return Fraction(1),len(weights)
    limit = (sum(weights)-target)//2
    ways = [1]+[0]*limit
    top = 0
    for w in weights:
        if w>limit:
            break
        top = min(top+w,limit)
        for j in range(top,w-1,-1):
            ways[j] += ways[j-w]
    return Fraction(sum(ways),1<<(len(weights)-1)),len(weights)


def holm(ps):
    require(all(0<=p<=1 for p in ps), "invalid probability")
    out = [None]*len(ps)
    running = Fraction(0)
    for rank,i in enumerate(sorted(range(len(ps)),key=ps.__getitem__)):
        running = min(Fraction(1),max(running,(len(ps)-rank)*ps[i]))
        out[i] = running
    return out


def resampling(labels, reps=REPS):
    """Use the same PCG64 draws for every contrast and keep unequal cluster sizes."""
    k = int(labels.max())+1
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(k,size=(reps,k),dtype=np.int64)
    w = np.zeros((reps,k),dtype=np.int64)
    np.add.at(w,(np.arange(reps)[:,None],draws),1)
    return w,w@np.bincount(labels,minlength=k)


def estimate(diff, labels, boot, scale):
    """diff has axes (cell, seed, question). Give each question equal weight."""
    w,counts = boot
    require(diff.ndim==3 and diff.shape[-1]==len(labels), "unpaired data")
    sums = np.zeros(w.shape[1],dtype=diff.dtype)
    np.add.at(sums,labels,diff.sum(axis=(0,1)))
    draws = np.einsum("ij,j->i",w,sums,optimize=False)/(counts*diff.shape[0]*diff.shape[1])
    bounds = np.quantile(draws,[0.025,0.975],method="linear")*scale
    return (dict(delta=float(diff.mean()*scale),ci95=bounds.tolist(),
                 per_seed=(diff.mean(axis=(0,2))*scale).tolist()),sums)


def describe(a,rule,k,bank,seeds=SEEDS):
    def stats(t):
        return dict(n=t["em"].size,correct=int(t["em"].sum()),em_pct=float(t["em"].mean()*100),
                    f1_pct=float(t["f1"].mean()*100),available_mean=float(t["available"].mean()),
                    cards_mean=float(t["cards"].mean()),cards_total=int(t["cards"].sum()),
                    empty_boards=int((t["cards"]==0).sum()),shortfall_total=int(t["shortfall"].sum()),
                    underfilled=int((t["shortfall"]>0).sum()),
                    own_shortfall_total=int(t["own_shortfall"].sum()),
                    matching_shortfall_total=int((t["shortfall"]-t["own_shortfall"]).sum()),
                    prompt_tokens_mean=float(t["prompt_tokens"].mean()),
                    prompt_tokens_total=int(t["prompt_tokens"].sum()),
                    completion_tokens_mean=float(t["completion_tokens"].mean()),
                    cut=int(t["cut"].sum()),parsable=int(t["parsable"].sum()))
    per_seed = [dict(seed=s,**stats({k:v[:,i] for k,v in bank.items()})) for i,s in enumerate(seeds)]
    return dict(arm=a,rule=rule,k=k,**stats(bank),per_seed=per_seed)


def compare(matrices,labels,boot,left,right,rule,k):
    row = dict(left=left,right=right,rule=rule,k=k)
    for name,unit,scale in (("em","em_pp",100),("f1","f1_pp",100),("prompt_tokens","prompt_tokens",1)):
        summary,grouped = estimate(matrices[name],labels,boot,scale)
        row[unit] = summary
        if name=="em":
            row["em_numerator"] = int(grouped.sum())
            row["em_denominator"] = matrices[name].size
            row["em_numerator_per_seed"] = matrices[name].sum(axis=(0,2)).tolist()
            freq = Counter(abs(int(z)) for z in grouped)
            row["absolute_cluster_counts"] = {str(m):freq[m] for m in sorted(freq)}
            if rule in PRIMARY or rule=="live" or rule in RULES:
                p,nonzero = exact(grouped)
                row.update(p_two_sided=float(p),exact_p=str(p),nonzero_clusters=nonzero)
    return row


def adjust(rows):
    adjusted = holm([Fraction(r["exact_p"]) for r in rows])
    for r,p in zip(rows,adjusted,strict=True):
        r.update(p_holm=float(p),exact_holm=str(p))
    return rows


def dataset(metrics):
    require(isinstance(metrics,dict) and {"rows","clusters","baselines"}<=metrics.keys(),
            "expected clusters, rows and baselines")
    group = clusters(metrics["clusters"])
    base,baselines = baseline_rows(metrics["baselines"])
    t = index(metrics["rows"],base)
    boot = resampling(group)
    start = len(CONTROLS)
    out = dict(n_questions=N,n_clusters=len(np.unique(group)),n_rows=TOTAL,
               n_baseline_rows=len(metrics["baselines"]),means=[],pooled_means=[],baselines=baselines,
               primary=[],grid=[],live=[],controls=[])
    for i,(rule,k) in enumerate(CELLS):
        for j,arm in enumerate(ARMS):
            out["means"].append(describe(arm,rule,k,{key:v[i:i+1,j] for key,v in t.items()}))
    for j,arm in enumerate(ARMS):
        out["pooled_means"].append(describe(arm,"average",None,{key:v[start:,j] for key,v in t.items()}))

    def comparison(left,right,rule,k):
        a,b = ARMS.index(left),ARMS.index(right)
        matrices = {}
        for key in ("em","f1","prompt_tokens"):
            arr = t[key]
            def gap(i):
                return arr[i:i+1,a]-arr[i:i+1,b]
            if rule in ("average","attenuation"):
                d = arr[start:,a]-arr[start:,b]
                if rule=="attenuation":
                    d = gap(0)-d
            elif rule=="transfer":
                d = gap(0)-gap(CELLS.index(("head",0)))
            else:
                d = gap(CELLS.index((rule,k)))
            matrices[key] = d
        return compare(matrices,group,boot,left,right,rule,k)

    for rule in PRIMARY:
        for a,b in PAIRS:
            out["primary"].append(comparison(a,b,rule,0 if rule=="full" else None))
    for rule,k in CELLS:
        if rule=="full":
            continue
        family = "grid" if k else ("live" if rule=="live" else "controls")
        for a,b in PAIRS:
            out[family].append(comparison(a,b,rule,k))
    for i in range(len(PAIRS)):
        values = {r["rule"]:r["em_numerator"] for r in out["primary"][i::len(PAIRS)]}
        require(values["average"]==sum(r["em_numerator"] for r in out["grid"][i::len(PAIRS)]),
                "inconsistent EM average")
        require(values["average"]+values["attenuation"]==len(GRID)*values["full"],
                "inconsistent EM attenuation")
    return out


def analyze(hotpot,wiki):
    data = {"hotpot":dataset(hotpot),"wiki":dataset(wiki)}
    for family,size in FAMILY_SIZES.items():
        rows = [r for name in DATASETS for r in data[name][family]]
        require(len(rows)==size,"wrong Holm family size")
        adjust(rows)
    return dict(design=dict(
        datasets=list(DATASETS),n_questions_per_dataset=N,arms=list(ARMS),seeds=list(SEEDS),
        pairs=[list(x) for x in PAIRS],rules=list(RULES),caps=list(CAPS),holm_families=FAMILY_SIZES,
        primary=list(PRIMARY),bootstrap_draws=REPS,bootstrap_seed=SEED,bootstrap_rng="PCG64",
        matched_cards="Within each seed and question take min(k, available S, available F-CS, available F-GS).",
        shortfall="k minus visible cards. Own shortage is max(k-available,0). The balance is due to matching. No target for uncapped views.",
        units="Left minus right. EM and F1 differences in percentage points. Token totals per live episode or readout. Seed arrays follow ascending seed index.",
        bootstrap="Pointwise 95% percentile intervals. Draw the original number of support components with replacement per dataset, keeping questions, seeds and views paired. Denominator follows sampled question count.",
        test="Two-sided exact sign flips on integer EM component sums. Include ties. Each Holm family spans both datasets. F1, token differences, baselines and control contrasts are descriptive.",
        estimands=dict(full="trained boards with initial answerer",head="initial board with trained answerers",
                        transfer="full gap minus head gap",average="mean gap over the 16 matched views",
                        attenuation="full gap minus average gap",own="trained board and own answerer",
                        firstwave="first wave and own answerer",empty="empty board with initial answerer",
                        live="original end-to-end evaluation"),
        inference="Conditional on the recorded questions, seeds, fitted policies and sampled views."),
        datasets=data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("hotpot","wiki","summary"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    require(len({f.resolve() for f in (args.hotpot,args.wiki,args.summary)})==3,"paths must be distinct")
    result=analyze(json.loads(args.hotpot.read_bytes()),json.loads(args.wiki.read_bytes()))
    args.summary.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
