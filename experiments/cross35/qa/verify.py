"""Verify anonymous estimates and exact tests by independent integer convolution.
This check does not recover interval endpoints from counts or inspect held labels.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def close(a,b):
    check(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10),"numerical disagreement")


def convolution(hist, observed, n_components, denominator):
    """Reconstruct the complete signed distribution, including both signs of zeros."""
    check(type(observed) is int and type(n_components) is int and 1<=n_components<=300,"bad input")
    pairs = []
    for label, count in hist.items():
        check(isinstance(label,str) and label.isdigit() and str(int(label))==label and
              type(count) is int and 1<=count<=n_components,"bad histogram bin")
        pairs.append((int(label),count))
    check(sum(n for w,n in pairs)==n_components,"missing cluster sum")
    check(sum(w*n for w,n in pairs)<=2*denominator,"impossible contrast magnitude")
    dist = {0:1}
    for w,n in sorted(pairs):
        new = {}
        for j in range(n+1):
            offset = (2*j-n)*w
            ways = math.comb(n,j)
            for z,p in dist.items():
                new[z+offset] = new.get(z+offset,0)+ways*p
        dist = new
    check(sum(dist.values())==2**n_components and observed in dist,"unattainable total")
    return Fraction(sum(p for d,p in dist.items() if abs(d)>=abs(observed)),2**n_components)


def check_family(rows,size):
    check(len(rows)==size, "wrong family size")
    ordered=sorted(rows,key=lambda r:Fraction(r["exact_p"]))
    for i,r in enumerate(ordered):
        prob=min(Fraction(1),max((size-j)*Fraction(row["exact_p"]) for j,row in enumerate(ordered[:i+1])))
        check(Fraction(r["exact_holm"])==prob and r["p_holm"]==float(prob),"Holm value")


FAMILIES={"primary":24,"grid":96,"live":6}
ARMS=("S","F-CS","F-GS")
PAIRS=(("S","F-GS"),("F-CS","F-GS"),("S","F-CS"))
GRID=[(name,k) for name in ("first","recent","random","bm25") for k in (1,2,4,8)]
VIEWS=[(r,0) for r in ("full","empty","head","own","firstwave","live")]
RULES={"primary":[("full",0),("transfer",None),("average",None),("attenuation",None)],
       "grid":GRID,"live":[("live",0)],"controls":[(r,0) for r in ("empty","head","own","firstwave")]}
SUMS=("n","correct","cards_total","empty_boards","shortfall_total","own_shortfall_total",
      "matching_shortfall_total","underfilled","prompt_tokens_total","cut","parsable")
MEANS=("em_pct","f1_pct","cards_mean","available_mean","prompt_tokens_mean","completion_tokens_mean")


def mean_check(row,seeds,n):
    check(row["n"]==n*len(seeds),"incorrect row size")
    check([s["seed"] for s in row["per_seed"]]==list(seeds),"wrong seed order")
    for s in [row]+row["per_seed"]:
        if s is not row:
            check(s["n"]==n,"wrong seed total")
        check(0<=s["correct"]<=s["n"] and 0<=s["f1_pct"]<=100,"invalid scores")
        check(s["shortfall_total"]==s["own_shortfall_total"]+s["matching_shortfall_total"],
              "unbalanced card shortfall")
        close(s["em_pct"],100*s["correct"]/s["n"])
        close(s["cards_mean"],s["cards_total"]/s["n"])
        close(s["prompt_tokens_mean"],s["prompt_tokens_total"]/s["n"])
    for k in SUMS:
        check(sum(s[k] for s in row["per_seed"])==row[k],"incorrect seed sum")
    for k in MEANS:
        close(sum(s[k] for s in row["per_seed"])/len(seeds),row[k])


def verify_dataset(d):
    check(d["n_questions"]==300 and d["n_rows"]==59400 and 1<=d["n_clusters"]<=300,
          "invalid design counts")
    base=d["baselines"]
    check([(r["arm"],r["rule"]) for r in base] in
          ([("base","live"),("base","full")],[("base","live"),("base","full"),("Solo","long")]),
          "wrong baseline keys")
    for r in base:
        mean_check(r,[0] if r["arm"]=="base" else [1,2,3],300)
    check(d["n_baseline_rows"]==sum(r["n"] for r in base),"baseline count")
    check(len(d["means"])==66 and len(d["pooled_means"])==3,"arm inventory")
    table={(r["arm"],r["rule"],r["k"]):r for r in d["means"]+d["pooled_means"]}
    check(len(table)==69,"duplicate arm")
    for arm in ARMS:
        for rule,k in VIEWS+GRID+[("average",None)]:
            r=table[arm,rule,k]
            mean_check(r,[1,2,3],4800 if rule=="average" else 300)
            if k:
                check(r["cards_total"]+r["shortfall_total"]==k*900,"cap not accounted for")
                for field in ("cards_total","underfilled","empty_boards","shortfall_total"):
                    check(r[field]==table["S","first",k][field],"different matched inventories")
            if rule=="average":
                for field in SUMS:
                    check(sum(table[arm,t,c][field] for t,c in GRID)==r[field],"wrong matched total")
                for field in MEANS:
                    close(sum(table[arm,t,c][field] for t,c in GRID)/16,r[field])
    for family,views in RULES.items():
        rows=d[family]
        keys=[(r["rule"],r["k"],r["left"],r["right"]) for r in rows]
        check(keys==[(rule,k,left,right) for rule,k in views for left,right in PAIRS],"wrong contrast inventory")
        for row in rows:
            rule,k,left,right=row["rule"],row["k"],row["left"],row["right"]
            def gap(field,seed=None):
                def at(arm,view,cap):
                    v=table[arm,view,cap]
                    return (v if seed is None else v["per_seed"][seed])[field]
                def dxy(view,cap):
                    return at(left,view,cap)-at(right,view,cap)
                if rule=="transfer":
                    return dxy("full",0)-dxy("head",0)
                if rule=="attenuation":
                    return (16 if field=="correct" else 1)*dxy("full",0)-dxy("average",None)
                return dxy(rule,k)
            num=row["em_numerator"]
            den=row["em_denominator"]
            check(den==(14400 if rule in ("average","attenuation") else 900),"wrong contrast denominator")
            check(gap("correct")==num and row["em_numerator_per_seed"]==[gap("correct",i) for i in range(3)],
                  "wrong EM numerator")
            close(row["em_pp"]["delta"],100*num/den)
            for field,name in [("em_pct","em_pp"),("f1_pct","f1_pp"),("prompt_tokens_mean","prompt_tokens")]:
                close(gap(field),row[name]["delta"])
                for j,seed in enumerate(row[name]["per_seed"]):
                    close(gap(field,j),seed)
                low,high=row[name]["ci95"]
                check(math.isfinite(low) and math.isfinite(high) and low<=high,"invalid endpoints")
            hist=row["absolute_cluster_counts"]
            prob=convolution(hist,num,d["n_clusters"],den)
            if family in FAMILIES:
                check(d["n_clusters"]-hist.get("0",0)==row["nonzero_clusters"],"nonzero count")
                check(Fraction(row["exact_p"])==prob and row["p_two_sided"]==float(prob),"incorrect sign flip")
            else:
                check("p_holm" not in row and "p_two_sided" not in row,"unexpected control tests")


def verify(result):
    check(result["design"]["holm_families"]==FAMILIES,"wrong family plan")
    studies=result["datasets"]
    check(set(studies)=={"hotpot","wiki"},"need both datasets")
    for d in studies.values():
        verify_dataset(d)
    for name,n in FAMILIES.items():
        check_family([r for d in studies.values() for r in d[name]],n)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    verify(json.loads(parser.parse_args().summary.read_bytes()))
    print("PASS. Two aggregate inventories, 126 exact sign-flip tests and three Holm families.")
    print("Interval endpoint reproduction requires the original anonymous paired rows.")
