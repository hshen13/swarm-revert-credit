"""Independent synthetic calibration for a *future* allocation decoder check.

No model outputs are generated here. This program never reads the historical trials.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
import math
from pathlib import Path

import task as t
from audit import reference

STOCKS = ((1,1,6),(1,2,5),(1,3,4),(2,2,4))


def calibration():
    """For each stock, select four distinct mirrored pairs of unique optima."""
    out = []
    for c in STOCKS:
        vectors = [v for v in product(range(11),repeat=3) if sum(n*x for n,x in zip(c,v)) == 10]
        used = set()
        for a,b in sorted(permutations(vectors,2),key=lambda v:t.stable(["calibration",c,v])):
            if not all(x+y>0 for x,y in zip(a,b)) or not any(x*y>0 for x,y in zip(a,b)):
                continue
            x,n = t.solve(c,a,b)
            y,m = t.solve(c,b,a)
            if n!=1 or m!=1 or x==y or {x,y}&used:
                continue
            t.check(tuple(i+j for i,j in zip(x,y))==c,"complement")
            used.update((x,y))
            out.extend(((c,a,b,x),(c,b,a,y)))
            if len(used)==8:
                break
        t.check(len(used)==8,"not enough calibration outcomes")
    return sorted(out,key=lambda r:t.stable(["dev order",r[:3]]))


def completion(x):
    return "ANSWER: " + " ".join(map(str,x)) + "\n"


def select(stock, logp):
    """Select among all stock-feasible completions by full sequence log probability.

    The caller supplies natural log probabilities of the full strings including newline,
    with the same fixed end-of-turn token sequence. No length normalization or label lookup.
    """
    choices = list(t.feasible(stock))
    required = {completion(x) for x in choices}
    t.check(required == set(logp), "candidate set incomplete or extras present")
    t.check(all(type(v) in (float,int) and math.isfinite(v) and v<=0 for v in logp.values()),
            "invalid sequence likelihood")
    return max(choices,key=lambda x:logp[completion(x)]) # fixed lexical ties


def check_dev(destination=None):
    cases=calibration()
    t.check(len(cases)==len(set(cases))==32,"case count")
    summary,visible,labels=[],[],[]
    for c in STOCKS:
        valid = list(t.feasible(c))
        completions = [completion(x) for x in valid]
        t.check(len(set(completions))==math.prod(k+1 for k in c),"feasible candidate inventory")
        t.check(all(not x.startswith(y) for x,y in permutations(completions,2)), "prefix ambiguity")
        subset = [(a,b,x) for d,a,b,x in cases if c==d]
        t.check(len(subset)==len({x for a,b,x in subset})==8,"stock-only shortcut")
        summary.append(dict(stock=c,n=len(subset),feasible=len(completions),
                            max_hits_from_stock=max(Counter(x for _,_,x in subset).values())))
    for c,a,b,x in cases:
        t.check(reference(c,a,b)==(x,1),"independent optimum")
        visible.append(dict(stock=c,A=a,B=b))
        labels.append(dict(answer=x))
    # Test serialization/ranking against a stub enumerating objective values.
    # This is an exact arithmetic solver, never a fitted policy accuracy.
    for record,expected in zip(visible,labels):
        c,a,b = record["stock"],record["A"],record["B"]
        stub={completion(x):float(t.value(c,a,b,x)-1000) for x in t.feasible(c)}
        t.check(select(c,stub)==expected["answer"],"serialization test")
    streams = {"complete_info.jsonl":visible, "sealed.jsonl":labels}
    data = {name:"".join(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n"
                         for row in rows).encode() for name,rows in streams.items()}
    manifest = dict(kind="synthetic calibration only, no model outcomes", cases=len(cases), stocks=summary,
                    utility_per_side=10, total_units=8, max_hits_from_stock=4,
                    total_candidate_strings=sum(v["feasible"]*v["n"] for v in summary),
                    sha256={k:sha256(v).hexdigest() for k,v in data.items()})
    if destination is not None:
        destination.mkdir(parents=True,exist_ok=False)
        for name,b in data.items():
            (destination/name).write_bytes(b)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--materialize",type=Path,help="Create a fresh directory with views and separate labels.")
    print(json.dumps(check_dev(p.parse_args().materialize),indent=2,sort_keys=True))
