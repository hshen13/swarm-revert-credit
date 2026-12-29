"""Paired source-to-target training contrasts on two frozen evaluation cohorts.

python -B compare.py hotpot_source.json hotpot_target.json wiki_source.json wiki_target.json summary.json
python -B compare.py --verify summary.json

Inputs are anonymous metrics dictionaries with clusters and rows. The paired
observations stay local. Public verification uses aggregates, not individual rows.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

# Avoid confusing qa/analyze.py with other studies' modules of the same name.
HERE = Path(__file__).resolve().parent
QA_DIR = HERE.parent / "qa"


def load_qa(name):
    spec = importlib.util.spec_from_file_location("external_qa_" + name, QA_DIR/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qa = load_qa("analyze")
require = qa.require
ENDPOINTS = ("full","average","attenuation","live","transfer")
KINDS = ("interaction","direct")
PINS = {
    "hotpot":"f390495e398294411c501760a11c3aae58ac05b2b51fbff4ecb6b1b4001f1911",
    "wiki":"b3dbf8385e58150d650adab029a2f06317eb9b597bf9bfcd0ed7f78eafec2640",
}
METRICS = ("em","f1","prompt_tokens")
GRID_START = len(qa.CONTROLS)
I_FULL,I_HEAD,I_LIVE = (qa.CELLS.index((x,0)) for x in ("full","head","live"))


def get_table(data):
    """Infer each question's shared initial board size from the readout rows."""
    require(isinstance(data,dict) and {"clusters","rows"}<=data.keys(),"need clusters and rows")
    labels = qa.clusters(data["clusters"])
    rows = data["rows"]
    require(isinstance(rows,list) and len(rows)==qa.TOTAL,"expected 59,400 positions")
    base = np.full(qa.N,-1,dtype=np.int64)
    for r in rows:
        require(isinstance(r,dict) and qa.NEED<=r.keys(),"incomplete numeric row")
        if r["rule"]=="head" and r["arm"]=="S" and r["seed"]==1:
            j,n = r["item"],r["cards"]
            require(type(j) is int and 0<=j<qa.N and type(n) is int and 0<=n<2**31,
                    "bad initial board inventory")
            require(base[j]==-1,"duplicate initial board")
            base[j]=n
    require((base>=0).all(),"missing initial board")
    return labels,qa.index(rows,base)


def measure(x, endpoint):
    """Shape (settings, arm, seed, item). Preserve integer EM through subtraction."""
    full=x[I_FULL:I_FULL+1]
    if endpoint=="full":
        return full
    if endpoint=="average":
        return x[GRID_START:]
    if endpoint=="attenuation":
        return full-x[GRID_START:]
    if endpoint=="live":
        return x[I_LIVE:I_LIVE+1]
    require(endpoint=="transfer","unknown endpoint")
    return full-x[I_HEAD:I_HEAD+1]


def summarize(table):
    rows=[]
    for j,arm in enumerate(qa.ARMS):
        for i,(rule,k) in enumerate(qa.CELLS):
            rows.append(qa.describe(arm,rule,k,{m:v[i:i+1,j] for m,v in table.items()}))
        rows.append(qa.describe(arm,"average",None,{m:v[GRID_START:,j] for m,v in table.items()}))
    return rows


def match_counts(source,target):
    """Equal capacities within a domain do not require equal counts across domains."""
    result=[]
    for k in qa.CAPS:
        i=qa.CELLS.index(("first",k))
        s=source["cards"][i,0]
        t=target["cards"][i,0]
        result.append(dict(k=k,n=s.size,source_total=int(s.sum()),target_total=int(t.sum()),
                           target_fewer=int((t<s).sum()),same=int((t==s).sum()),
                           target_more=int((t>s).sum())))
    return result


def within(x,left,right):
    a=x[:,qa.ARMS.index(left)]
    return a if right is None else a-x[:,qa.ARMS.index(right)]


def contrast(source,target,endpoint,left,right,labels,boot):
    """Estimate one paired change. All subtraction precedes support resampling."""
    delta={}
    for m in METRICS:
        s=within(source[m],left,right)
        t=within(target[m],left,right)
        d=t-s
        if m=="em":
            # Independent ordering of operations must recover the same interaction.
            require(np.array_equal(within(target[m]-source[m],left,right),d),
                    "training and method comparisons disagree")
            orig,trained=s,t
        delta[m]=d
    k=0 if endpoint in ("full","live") else None
    row=qa.compare(delta,labels,boot,left,right,endpoint,k)
    row.update(source_em_pp=float(100*orig.mean()),target_em_pp=float(100*trained.mean()),
               source_em_numerator=int(orig.sum()),target_em_numerator=int(trained.sum()))
    require(row["target_em_numerator"]-row["source_em_numerator"]==row["em_numerator"],
            "paired numerator mismatch")
    return row


def dataset(name,source_data,target_data):
    labs,s=get_table(source_data)
    other,t=get_table(target_data)
    require(np.array_equal(labs,other),"support components differ across training domains")
    index_hash=sha256(json.dumps(labs.tolist(),separators=(",",":")).encode()).hexdigest()
    require(index_hash==PINS[name],"unexpected evaluation index or datasets reversed")
    require(np.array_equal(s["cards"][I_HEAD],t["cards"][I_HEAD]),
            "initial board counts differ across domains")
    boot=qa.resampling(labs)
    result=dict(n_questions=qa.N,n_clusters=int(labs.max()+1),positions_per_domain=qa.TOTAL,
                support_sha256=index_hash,card_match=match_counts(s,t),
                source_means=summarize(s),target_means=summarize(t),interaction=[],direct=[])
    for endpoint in ENDPOINTS:
        sm={m:measure(s[m],endpoint) for m in METRICS}
        tm={m:measure(t[m],endpoint) for m in METRICS}
        for left,right in qa.PAIRS:
            result["interaction"].append(contrast(sm,tm,endpoint,left,right,labs,boot))
        for arm in qa.ARMS:
            result["direct"].append(contrast(sm,tm,endpoint,arm,None,labs,boot))
    return result


def report(datasets):
    require(set(datasets)==set(qa.DATASETS),"both evaluation datasets required")
    for kind in KINDS:
        all_rows=[]
        for endpoint in ENDPOINTS:
            rows=[r for ds in qa.DATASETS for r in datasets[ds][kind] if r["rule"]==endpoint]
            require(len(rows)==6,"each endpoint needs two datasets and three contrasts")
            qa.adjust(rows)
            all_rows.extend(rows)
        adjusted=qa.holm([Fraction(r["exact_p"]) for r in all_rows])
        for r,p in zip(all_rows,adjusted,strict=True):
            r.update(p_holm_30=float(p),exact_holm_30=str(p))
    design=dict(arms=list(qa.ARMS),pairs=[list(a) for a in qa.PAIRS],seeds=list(qa.SEEDS),
                endpoints=list(ENDPOINTS),settings_per_average=len(qa.GRID),
                interaction="(target left - target right) - (source left - source right).",
                direct="Target training minus source training for the arm in left. No right arm.",
                definitions=dict(full="Final boards with the original base answerer.",
                                 live="Live episode.",
                                 average="Equally weighted mean over the 16 matched settings.",
                                 attenuation="Full minus matched average.",
                                 transfer="Full minus the trained answerer reading the original base board."),
                units="EM and F1 in percentage points. Prompt tokens per episode or readout.",
                pairing="Within each evaluation cohort, pair on question index, seed and setting before averaging. Card counts match across the three arms within each training domain. The two domains can retain different numbers.",
                inference="Two-sided exact sign flips of integer EM sums by support component. Unsigned histograms include zero. F1 and token statistics are descriptive.",
                holm="p_holm uses six comparisons per endpoint over both datasets. p_holm_30 covers all five endpoints. Interactions and direct changes are separate families.",
                bootstrap="Pointwise percentile 95% intervals. Resample whole support components within each evaluation cohort with replacement and retain question weights. Matched arms, seeds, settings and both training domains move together.",
                bootstrap_rng="PCG64",bootstrap_seed=qa.SEED,bootstrap_draws=qa.REPS,
                limits="Conditional on the recorded cohorts and fitted policies. Pairing relies on the same frozen item order. These summaries cannot verify the underlying text or checkpoint provenance.")
    return dict(design=design,datasets=datasets)


def analyze(hotpot_source,hotpot_target,wiki_source,wiki_target):
    return report(dict(hotpot=dataset("hotpot",hotpot_source,hotpot_target),
                       wiki=dataset("wiki",wiki_source,wiki_target)))


def audit(result):
    """Reconcile aggregate numerators, exact distributions and both Holm views."""
    v=load_qa("verify")
    data=result["datasets"]
    require(set(data)==set(qa.DATASETS),"bad dataset inventory")
    for name,study in data.items():
        require(study["n_questions"]==300 and study["positions_per_domain"]==59400 and
                study["support_sha256"]==PINS[name],"invalid public design")
        tables=[]
        for key in ("source_means","target_means"):
            rows=study[key]
            bank={(r["arm"],r["rule"],r["k"]):r for r in rows}
            require(len(bank)==len(rows)==69,"duplicate or missing levels")
            for a in qa.ARMS:
                for rule,k in qa.CELLS+(("average",None),):
                    r=bank[a,rule,k]
                    v.mean_check(r,[1,2,3],4800 if rule=="average" else 300)
                    if rule=="average":
                        for field in v.SUMS:
                            require(r[field]==sum(bank[a,x,y][field] for x,y in qa.GRID),"pooled totals")
                        for field in v.MEANS:
                            v.close(r[field],sum(bank[a,x,y][field] for x,y in qa.GRID)/16)
                    elif k:
                        require(r["cards_total"]==bank["S","first",k]["cards_total"],"unequal counts")
            tables.append(bank)
        require([r["k"] for r in study["card_match"]]==list(qa.CAPS),"missing caps")
        for row in study["card_match"]:
            require(row["target_fewer"]+row["same"]+row["target_more"]==row["n"]==900,
                    "cap comparison")
            for b,field in zip(tables,["source_total","target_total"]):
                require(b["S","first",row["k"]]["cards_total"]==row[field],"matched card totals")
        for kind in KINDS:
            pairs=qa.PAIRS if kind=="interaction" else [(a,None) for a in qa.ARMS]
            expected=[(r,a,b) for r in ENDPOINTS for a,b in pairs]
            require([(x["rule"],x["left"],x["right"]) for x in study[kind]]==expected,
                    "contrast keys")
            for r in study[kind]:
                endpoint=r["rule"]
                denominator=14400 if endpoint in ("average","attenuation") else 900
                require(r["em_denominator"]==denominator,"denominator")
                def score(table,field,j=None):
                    def cell(arm,rule):
                        val=table[arm,rule,None if rule=="average" else 0]
                        return (val if j is None else val["per_seed"][j])[field]
                    def gap(rule):
                        return cell(r["left"],rule)-(0 if kind=="direct" else cell(r["right"],rule))
                    if endpoint=="transfer":
                        return gap("full")-gap("head")
                    if endpoint=="attenuation":
                        return (16 if field=="correct" else 1)*gap("full")-gap("average")
                    return gap(endpoint)
                for b,domain in zip(tables,("source","target")):
                    v.close(score(b,"em_pct"),r[domain+"_em_pp"])
                    require(score(b,"correct")==r[domain+"_em_numerator"],"training-domain numerator")
                def diff(field,j=None):
                    return score(tables[1],field,j)-score(tables[0],field,j)
                require(r["em_numerator"]==diff("correct") and
                        r["em_numerator_per_seed"]==[diff("correct",i) for i in range(3)],"paired numerator")
                for field,key in [("em_pct","em_pp"),("f1_pct","f1_pp"),("prompt_tokens_mean","prompt_tokens")]:
                    v.close(diff(field),r[key]["delta"])
                    require(len(r[key]["per_seed"])==3,"missing seed")
                    for i,value in enumerate(r[key]["per_seed"]):
                        v.close(diff(field,i),value)
                    lo,hi=r[key]["ci95"]
                    require(math.isfinite(lo) and math.isfinite(hi) and lo<=hi,"CI endpoints")
                # A difference of two interaction terms can reach four EM units.
                expanded=kind=="interaction" and endpoint in ("transfer","attenuation")
                hist=r["absolute_cluster_counts"]
                p=v.convolution(hist,r["em_numerator"],study["n_clusters"],denominator*(2 if expanded else 1))
                require(r["nonzero_clusters"]==study["n_clusters"]-hist.get("0",0),"nonzero components")
                require(Fraction(r["exact_p"])==p and r["p_two_sided"]==float(p),"sign-flip test")
    for kind in KINDS:
        all_rows=[r for study in data.values() for r in study[kind]]
        for endpoint in ENDPOINTS:
            v.check_family([r for r in all_rows if r["rule"]==endpoint],6)
        v.check_family([dict(r,exact_holm=r["exact_holm_30"],p_holm=r["p_holm_30"]) for r in all_rows],30)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",type=Path,help="check a public summary without the private paired rows")
    p.add_argument("files",nargs="*",type=Path,help="hotpot source and target, wiki source and target, output")
    args=p.parse_args()
    if args.verify:
        require(not args.files,"supply only --verify SUMMARY")
        audit(json.loads(args.verify.read_bytes()))
        print("PASS. 30 paired interaction tests and 30 direct changes. Intervals require the paired rows.")
        return
    if len(args.files)!=5:
        p.error("expected hotpot_source.json hotpot_target.json wiki_source.json wiki_target.json summary.json")
    require(len({path.resolve() for path in args.files})==5,"input and output paths must differ")
    studies={}
    for i,name in enumerate(qa.DATASETS):
        source,target=args.files[2*i:2*i+2]
        studies[name]=dataset(name,json.loads(source.read_bytes()),json.loads(target.read_bytes()))
    result=report(studies)
    audit(result)
    args.files[-1].write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
