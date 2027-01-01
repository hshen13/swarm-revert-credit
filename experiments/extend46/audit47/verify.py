"""Independent audit of aggregate EM data. Python 3 and NumPy only."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"evidence/stats/both.json"
data = json.loads(SOURCE.read_bytes())
d = data["design"]
assert __debug__ and d["bootstrap_reps"]==10000 and d["bootstrap_seed"]==20261221
sizes = np.array(d["cluster_n"])
assert len(sizes)==164 and sum(sizes)==300 and min(sizes)>0
sample = np.random.Generator(np.random.PCG64(20261221)).integers(164,size=(10000,164))
den = sizes[sample].sum(axis=1)
means = {(x["answerer"],x["arm"],x["rule"],x["k"]):x for x in data["means"]}
assert len(means)==len(data["means"])
primary = {(r["answerer"],r["left"],r["right"],r["rule"]):r for r in data["primary"]}
assert len(primary)==48
inter = {(r["left"],r["right"],r["rule"]):r for r in data["interaction"]}
assert len(inter)==18


def exact(values):
    # Pack subset-sum counts as coefficients of a power of two, one
    # zero-padded integer limb per exponent. No coefficient can overflow.
    m = len(values)
    total = sum(map(abs,values))
    diff = abs(sum(values))
    if not diff:
        return Fraction(1)
    a = 1
    for x in values:
        a += a << ((m+1)*abs(x))
    lower = (total-diff)//2
    # Positive and negative tails have equal mass. Fold the low bins.
    bins = a & ((1 << ((lower+1)*(m+1))) - 1)
    return Fraction(2*(bins % ((1 << (m+1))-1)),1 << m)


def check_rows(entries):
    unadjusted = []
    for x in entries:
        v = x["em_cluster_sums"]
        assert len(v)==164 and sum(v)==x["em_numerator"]
        n = x["em_denominator"]
        assert abs(sum(v)*100/n-x["em_pp"])<1e-10
        b = 30000*np.array(v)[sample].sum(axis=1)/(den*n)
        assert np.allclose(np.percentile(b,[2.5,97.5]),x["ci95"],rtol=0,atol=1e-10)
        p = exact(v)
        assert p==Fraction(x["exact_p"]) and float(p)==x["p_two_sided"]
        unadjusted.append((p,x))
    bound = Fraction(0)
    for m,(p,x) in enumerate(sorted(unadjusted,key=lambda e:e[0])):
        bound = max(bound,min(Fraction(1),(len(entries)-m)*p))
        assert bound==Fraction(x["p_holm_exact"]) and float(bound)==x["p_holm"]


def arm(reader,team,view):
    row = means[reader,team,view,None if view=="average" else 0]
    cells = [means[reader,team,r,k] for r in d["rules"] for k in d["caps"]] if view=="average" else [row]
    n = sum(x["n"] for x in cells)
    num = sum(x["correct"] for x in cells)
    assert row["n"]==n==900*len(cells) and row["correct"]==num
    assert abs(num*100/n-row["em_pct"])<1e-10
    per = [sum(x["per_seed"][s]["correct"] for x in cells) for s in range(3)]
    assert sum(per)==num
    return np.array(per)*300/n


for r in data["primary"]:
    reader,a,b,rule = (r[k] for k in ("answerer","left","right","rule"))
    if rule in ("full","head","average"):
        expected = arm(reader,a,rule)-arm(reader,b,rule)
        if rule=="average":
            cells = [x for x in data["grid"] if (x["answerer"],x["left"],x["right"])==(reader,a,b)]
            assert len(cells)==16
            assert np.array_equal(np.sum([x["em_cluster_sums"] for x in cells],axis=0),r["em_cluster_sums"])
    else:
        x = primary[reader,a,b,"full"]
        y = primary[reader,a,b,"average" if rule=="attenuation" else "head"]
        factor = y["em_denominator"]//x["em_denominator"]
        assert np.array_equal(factor*np.array(x["em_cluster_sums"])-y["em_cluster_sums"],r["em_cluster_sums"])
        expected = np.array(x["em_pp_per_seed"])-y["em_pp_per_seed"]
    assert np.allclose(expected,r["em_pp_per_seed"],rtol=0,atol=1e-10)
    assert abs(expected.mean()-r["em_pp"])<1e-10
for key,r in inter.items():
    diff = np.array(primary[("extra",*key)]["em_cluster_sums"])-primary[("main",*key)]["em_cluster_sums"]
    assert np.array_equal(diff,r["em_cluster_sums"])
check_rows(list(primary.values()))
check_rows(list(inter.values()))

def rounded(x):
    return round(float(x),6)


def render(r,s):
    lo,hi = r["ci95"]
    return {"pp":rounded(s*r["em_pp"]),"ci95":sorted([rounded(lo*s),rounded(hi*s)]),
            "seed_pp":[rounded(s*z) for z in r["em_pp_per_seed"]],
            "holm":rounded(r["p_holm"]),"strict95_pp":rounded(s*r["strict"]["em_pp"])}


out = {"input_sha256":sha256(SOURCE.read_bytes()).hexdigest(),
       "scope":"Aggregate EM only. 164 support clusters, 300 items, 3 seeds. Pointwise bootstrap, exact sign flips and Holm across 48 primary or 18 interaction tests.",
       "empty":{},"comparisons":{}}
for reader in ("main","extra"):
    empty = [means[reader,a,"empty",0] for a in d["arms"]]
    assert len(set((r["correct"],r["n"],r["cut"]) for r in empty))==1
    assert all(all(k==0 for k in r["em_cluster_sums"]) for r in data["controls"]
               if r["rule"]=="empty" and r["answerer"]==reader)
    out["empty"][reader] = {"correct":empty[0]["correct"],"n":900,"cut":empty[0]["cut"],
                           "em_pct":rounded(empty[0]["em_pct"])}
for a,b,sign,name in (("S","F-CS",1,"EWR-Card"),("S","Posted",1,"EWR-Posted"),("Posted","F-GS",-1,"Group-Posted")):
    out["comparisons"][name] = {
        rule:{reader:render(primary[reader,a,b,rule] if reader!="extra_minus_main" else inter[a,b,rule],sign)
              for reader in ("main","extra","extra_minus_main")}
        for rule in ("full","average","attenuation")}
(HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
print("All checks passed",out["input_sha256"])

