"""Independent offline reconstruction from aggregate outputs. Python 3.10+ and NumPy."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(a, b):
    check(math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12), f"{a} differs from {b}")


def signflip(sums):
    """Full sign distribution by polynomial convolution using disjoint integer digits."""
    total, obs = sum(abs(x) for x in sums), abs(sum(sums))
    weights = [abs(x) for x in sums if x]
    n = len(weights)
    # Coefficients are bounded by 2**n, so adding cannot carry into the next digit.
    width = n // 8 + 1
    poly = 1
    for w in weights:
        poly += poly << (8*width*w)
    raw = poly.to_bytes(width*(total+1), byteorder="little")
    freq = [int.from_bytes(raw[j:j+width], byteorder="little") for j in range(0,len(raw),width)]
    check(sum(freq) == 1 << n, "sign distribution mass")
    hits = sum(v for j,v in enumerate(freq) if abs(total - 2*j) >= obs)
    return Fraction(hits, 1 << n)


def holm(rows, name):
    ordered = sorted(rows, key=lambda r: Fraction(r["exact_p"]))
    top = Fraction(0)
    for i, r in enumerate(ordered):
        top = min(Fraction(1), max(top, Fraction(r["exact_p"])*(len(rows)-i)))
        check(top == Fraction(r[name+"_exact"]), "Holm correction")
        close(float(top), r[name])


def intervals(summary, n):
    sizes = np.array(summary["cluster_n"])
    k = len(sizes)
    check(sizes.sum() == n == summary["n_questions"] and k == summary["n_clusters"], "cluster sizes")
    ix = np.random.default_rng(20261221).integers(k, size=(10000,k))
    resampled = sizes[ix].sum(axis=1)
    def verify(r, views):
        sums = r["em_cluster_sums"]
        check(len(sums) == k and all(type(v) is int for v in sums), "cluster vector")
        check(sum(sums) == r["em_numerator"] and 3*n*views == r["em_denominator"], "totals")
        close(r["em_pp"], 100*sum(sums)/(n*views*3))
        close(r["em_pp"], sum(r["em_pp_per_seed"])/3)
        boot = np.asarray(sums)[ix].sum(axis=1) * 100 / (resampled*3*views)
        for v,b in zip(np.percentile(boot,[2.5,97.5]),r["ci95"],strict=True):
            close(v,b)
    return verify


def verify(result):
    d = result["design"]
    check(d["bootstrap_seed"] == 20261221 and d["bootstrap_reps"] == 10000, "bootstrap specification")
    check(d["n_clusters"] == 164 and d["strict"]["n_clusters"] == 79, "components changed")
    check(max(d["cluster_n"]) == 14 and d["cluster_n"].count(1) == 121, "component profile")
    full_ci, strict_ci = intervals(d,300), intervals(d["strict"],95)
    names = list(d["models"])
    reverse = d["primary_has_reverse"]
    arms = ["F-GS", "F-CS", "S", "Posted"]
    pairs = [("S","Posted"), ("F-CS","Posted"), ("Posted","F-GS"),
             ("S","F-GS"), ("F-CS","F-GS"), ("S","F-CS")]
    caps = (1, 2, 4, 8)
    grid = list(product(("first","recent","random","bm25"), caps))
    check(set(names) in ({"main"}, {"main", "extra"}), "unexpected answerer")
    fixed = [("full",0),("empty",0)] + grid
    own = [("head",0), ("own",0), ("firstwave",0)]
    common = [("full",0),("average",None),("attenuation",None)]
    family = dict(primary=[], grid=[], by_cap=[], controls=[])
    expected_means = set()
    for name in names:
        rev = name == "main" and reverse
        check(d["models"][name] == (75600 if rev else 64800), "wrong number of scored rows")
        more = [("head",0),("transfer",None)] if rev else []
        by_cap = [("by_cap",k) for k in caps]
        controls = [("empty",0)] + (own[1:] if rev else [])
        for kind,cells in (("controls",controls),("primary",common+more),("by_cap",by_cap),("grid",grid)):
            family[kind].extend((name,r,k,a,b) for r,k in cells for a,b in pairs)
        cells = fixed + (own if rev else []) + by_cap + [("average",None)]
        expected_means.update((name,r,k,arm) for r,k in cells for arm in arms)
    if len(names) == 2:
        family["interaction"] = [("extra_minus_main",r,k,a,b) for r,k in common for a,b in pairs]

    capdata = {v["k"]:v for v in result["capacity"]}
    check(len(capdata) == len(result["capacity"]) == 4, "cap totals")
    means = {(v["answerer"],v["rule"],v["k"],v["arm"]):v for v in result["means"]}
    check(set(means) == expected_means and len(means) == len(result["means"]), "mean inventory")
    totals = ("n","correct","empty_boards","cut","parsable","cards_total","available_total",
              "prompt_tokens_total","completion_tokens_total","unchanged_boards","nonempty_sources")
    for (name,rule,k,arm), row in means.items():
        size = 16 if rule == "average" else 4 if rule == "by_cap" else 1
        check(row["n"] == 900*size, "mean denominator")
        check([s["seed"] for s in row["per_seed"]] == [1,2,3], "seed order")
        for sub in [row]+row["per_seed"]:
            n = sub["n"]
            for field,scale,target in (("em_pct",100,"correct"),("cut_pct",100,"cut"),
                                       ("cards_mean",1,"cards_total"),("available_mean",1,"available_total"),
                                       ("prompt_tokens_mean",1,"prompt_tokens_total"),
                                       ("completion_tokens_mean",1,"completion_tokens_total")):
                close(sub[field],scale*sub[target]/n)
            if sub["available_total"]:
                close(sub["retention_pct"],100*sub["cards_total"]/sub["available_total"])
            check(0 <= sub["correct"] <= sub["parsable"] <= n and 0 <= sub["cut"] <= n, "outcomes")
        components = [row["per_seed"]]
        if size > 1:
            components.append([means[name,r,cap,arm] for r,cap in grid if k in (None,cap)])
        for parts in components:
            for col in totals:
                check(sum(v[col] for v in parts) == row[col], f"mismatched {col} sum")
            close(row["f1_pct"], sum(v["f1_pct"] for v in parts)/len(parts))
        if k:
            cap = capdata[k]
            check(row["cards_total"] == size*cap["cards"], "unequal card counts")
            close(row["retention_pct"],cap["retention_pct"][arm])
    def difference(name,r,k,a,b,field):
        if name == "extra_minus_main":
            return difference("extra",r,k,a,b,field)-difference("main",r,k,a,b,field)
        if r == "attenuation":
            return difference(name,"full",0,a,b,field)-difference(name,"average",None,a,b,field)
        if r == "transfer":
            return difference(name,"full",0,a,b,field)-difference(name,"head",0,a,b,field)
        return means[name,r,k,a][field]-means[name,r,k,b][field]

    def key(r):
        return r["answerer"],r["rule"],r["k"],r["left"],r["right"]

    out = {}
    for kind, keys in family.items():
        rows = result[kind]
        check(len(rows) == len(keys) and set(map(key,rows)) == set(keys), "wrong contrast set: "+kind)
        for row in rows:
            name, rule, k, a, b = key(row)
            views = 16 if rule in ("average", "attenuation") else 4 if rule == "by_cap" else 1
            close(difference(name,rule,k,a,b,"em_pct"),row["em_pp"])
            close(difference(name,rule,k,a,b,"f1_pct"),row["f1_pp"])
            full_ci(row,views)
            if kind in ("primary","interaction"):
                strict_ci(row["strict"],views)
            if kind != "controls":
                exact = signflip(row["em_cluster_sums"])
                check(exact == Fraction(row["exact_p"]), "exact probability changed")
                close(float(exact),row["p_two_sided"])
            else:
                check("exact_p" not in row and "p_holm" not in row, "unexpected control test")
            out[key(row)] = np.asarray(row["em_cluster_sums"])
        if kind != "controls":
            check(d["holm_families"][kind]==len(keys), "wrong Holm family size")
            holm(rows,"p_holm")
            if kind != "interaction":
                for name in names:
                    holm([r for r in rows if r["answerer"]==name],"p_within_model")

    for name in names:
        for a,b in pairs:
            def values(r,k):
                return out[name,r,k,a,b]
            summed = sum(values(r,k) for r,k in grid)
            check(np.array_equal(summed,values("average",None)), "inconsistent grid totals")
            check(np.array_equal(summed+values("attenuation",None),16*values("full",0)), "attenuation")
            for k in caps:
                vals = sum(values(r,c) for r,c in grid if c==k)
                check(np.array_equal(vals,values("by_cap",k)), "by-cap totals")
            if name == "main" and reverse:
                check(np.array_equal(values("transfer",None),values("full",0)-values("head",0)), "transfer")
    for _,r,k,a,b in family.get("interaction",[]):
        diff = out["extra",r,k,a,b] - out["main",r,k,a,b]
        check(np.array_equal(diff,out["extra_minus_main",r,k,a,b]), "answerer interaction")
    return len(means), len(out), sum(d["holm_families"].values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    rows, intervals_n, tests = verify(json.loads(p.parse_args().summary.read_bytes()))
    print("Checked", rows, "means,", intervals_n, "paired contrasts plus strict intervals and",
          tests, "exact tests with Holm corrections.")
