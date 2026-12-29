"""Anonymous paired analysis of saved-board readouts. Python 3.10+, NumPy >=1.22.
Usage: python -B analyze.py metrics.json summary.json
Only fixed labels and numerical aggregates are exported. No training or model calls.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

N, K, REPS, SEED = 300, 164, 10000, 20261221
CLUSTER_SHA = "10c075662e200426e36036a3090c397b5484aa7bb2361d712096ed7146c7fc53"
ARMS = ("S", "F-CS", "F-GS")
SEEDS = (1, 2, 3)
PAIRS = (("S", "F-GS"), ("F-CS", "F-GS"), ("S", "F-CS"))
RULES = ("first", "recent", "random", "bm25")
CAPS = (1, 2, 4, 8)
GRID = tuple((rule, k) for rule in RULES for k in CAPS)
CONTROLS = (("full", 0), ("empty", 0))
CELLS = CONTROLS + GRID
METRICS = ("cards", "available", "em", "f1", "prompt_tokens", "completion_tokens", "cut", "parsable")
TOTAL = len(CELLS)*len(ARMS)*len(SEEDS)*N


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def clusters(values):
    require(isinstance(values, list) and len(values)==N and all(type(v) is int for v in values),
            "expected 300 integer support labels")
    digest = sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
    require(digest==CLUSTER_SHA, "support labels or held question order do not match release")
    freq = Counter(values)
    require(set(freq)==set(range(K)) and max(freq.values())==14 and
            sum(n==1 for n in freq.values())==121, "frozen support components changed")
    return np.asarray(values, dtype=np.int64)


def index(rows):
    """The order of input rows does not determine any statistic."""
    require(isinstance(rows, list) and len(rows)==TOTAL, f"expected {TOTAL} rows")
    dims = (len(CELLS), len(ARMS), len(SEEDS), N)
    x = {key:np.empty(dims, dtype=np.float64 if key=="f1" else np.int64) for key in METRICS}
    seen = np.zeros(dims, dtype=bool)
    need = {"rule", "k", "arm", "seed", "item", *METRICS}
    for num,r in enumerate(rows):
        require(isinstance(r,dict) and need<=r.keys(), f"missing field in row {num}")
        cell = r["rule"], r["k"]
        seed, item, arm = r["seed"], r["item"], r["arm"]
        require(type(cell[1]) is int and cell in CELLS and arm in ARMS and
                type(seed) is int and seed in SEEDS and type(item) is int and 0<=item<N,
                f"invalid experimental key at row {num}")
        ix = CELLS.index(cell), ARMS.index(arm), seed-1, item
        require(not seen[ix], f"duplicate experimental key at row {num}")
        seen[ix] = True
        for key in METRICS:
            value = r[key]
            if key=="f1":
                ok = type(value) in (float,int) and 0<=value<=1 and math.isfinite(value)
            elif key in ("em","cut","parsable"):
                ok = type(value) in (bool,int,float) and value in (0,1)
            else:
                ok = type(value) is int and 0<=value<2**31
            require(ok, f"invalid {key} at row {num}")
            x[key][ix] = value
    require(seen.all(), "incomplete experimental grid")
    a = x["available"][0]
    require(np.array_equal(x["cards"][0],a), "full readout must use the complete board")
    require(not x["cards"][1].any(), "empty readout must have zero cards")
    require(np.all(x["available"]==a), "pre-restriction card count must be fixed across views")
    common = a.min(axis=0)
    x["shortfall"] = np.zeros(dims,dtype=np.int64)
    x["own_shortfall"] = np.zeros(dims,dtype=np.int64)
    for i,(_,cap) in enumerate(GRID,start=len(CONTROLS)):
        require(np.all(x["cards"][i]==np.minimum(cap,common)), "three-way cardinality match failed")
        x["shortfall"][i] = cap-x["cards"][i]
        x["own_shortfall"][i] = np.maximum(0,cap-a)
    return x


def exact(sums):
    """Two-sided inclusive sign test of integer component sums, using arbitrary precision.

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


def describe(a,rule,k,bank):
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
    per_seed = [dict(seed=s,**stats({k:v[:,s-1] for k,v in bank.items()})) for s in SEEDS]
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
            if rule not in ("full","empty"):
                p,nonzero = exact(grouped)
                row.update(p_two_sided=float(p),exact_p=str(p),nonzero_clusters=nonzero)
    return row


def adjust(rows):
    adjusted = holm([Fraction(r["exact_p"]) for r in rows])
    for r,p in zip(rows,adjusted,strict=True):
        r.update(p_holm=float(p),exact_holm=str(p))
    return rows


def analyze(metrics):
    require(isinstance(metrics,dict) and {"rows","clusters"}<=metrics.keys(), "expected clusters and rows")
    labels = clusters(metrics["clusters"])
    table = index(metrics["rows"])
    boot = resampling(labels)
    means,pooled,primary,grid,controls = [],[],[],[],[]
    first = len(CONTROLS)
    for i,(rule,k) in enumerate(CELLS):
        for j,arm in enumerate(ARMS):
            means.append(describe(arm,rule,k,{key:v[i:i+1,j] for key,v in table.items()}))
    for j,arm in enumerate(ARMS):
        pooled.append(describe(arm,"average",None,{key:v[first:,j] for key,v in table.items()}))
    def contrast(left,right,rule,k,start,stop):
        a,b = ARMS.index(left),ARMS.index(right)
        matrices = {}
        for key in ("em","f1","prompt_tokens"):
            m = table[key]
            d = m[start:stop,a]-m[start:stop,b]
            if rule=="attenuation":
                d = (m[0,a]-m[0,b])-d
            matrices[key] = d
        return compare(matrices,labels,boot,left,right,rule,k)
    for rule in ("average","attenuation"):
        for left,right in PAIRS:
            primary.append(contrast(left,right,rule,None,first,None))
    for i,(rule,k) in enumerate(CELLS):
        for left,right in PAIRS:
            result = contrast(left,right,rule,k,i,i+1)
            (controls if i<first else grid).append(result)
    require((len(primary),len(grid),len(controls))==(6,48,6),"unexpected number of comparisons")
    for i in range(len(PAIRS)):
        avg,att = primary[i],primary[i+len(PAIRS)]
        require(avg["em_numerator"]==sum(r["em_numerator"] for r in grid[i::len(PAIRS)]),
                "inconsistent matched EM totals")
        require(att["em_numerator"]+avg["em_numerator"]==len(GRID)*controls[i]["em_numerator"],
                "inconsistent attenuation")
    design = dict(n_questions=N,n_clusters=K,n_rows=TOTAL,cluster_index_sha256=CLUSTER_SHA,
                  arms=list(ARMS),seeds=list(SEEDS),pairs=[list(x) for x in PAIRS],rules=list(RULES),caps=list(CAPS),
                  bootstrap_draws=REPS,bootstrap_seed=SEED,bootstrap_rng="PCG64",
                  ordering="Rule then cap then pair. Within each seed, match by question index.",
                  matched_cards="min(k, available S, available F-CS, available F-GS) within seed and question.",
                  shortfall="For capped views, k minus displayed cards. Own shortage is max(k-available,0). The balance is due to matching. Controls have no target.",
                  average="Difference of left and right averaged over 16 equally weighted matched cells. All 900 pairs count in each cell.",
                  attenuation="Full-board left-minus-right difference minus the matched average, paired before aggregation. Positive values indicate narrowing of a positive full gap.",
                  units="EM and F1 differences are percentage points. Prompt differences are input tokens per readout. Seed arrays follow seeds.",
                  intervals="Pointwise percentile 95% intervals. Resample 164 entire support components with replacement, all cells and seeds together, with question weighting within each draw.",
                  tests="Two-sided exact sign flips on integer EM sums, one sign per support component. Holm families of 6 primary and 48 cell tests. Full and empty controls, F1 and token differences are descriptive.",
                  scope="Saved-board evaluation conditional on the fitted policies, held questions, sampled board views and terminal readouts.")
    return dict(design=design,means=means,pooled_means=pooled,primary=adjust(primary),
                grid=adjust(grid),controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics",type=Path)
    parser.add_argument("summary",type=Path)
    args = parser.parse_args()
    require(args.metrics.resolve()!=args.summary.resolve(), "input and output paths must differ")
    result = analyze(json.loads(args.metrics.read_bytes()))
    args.summary.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
