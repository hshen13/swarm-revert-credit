"""Post hoc paired readout and later coverage. Reads only published numerical data."""
import sys
import hashlib
if not __debug__:
    raise RuntimeError("Run without -O.")
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
N, K, B, SEED = 300, 3, 10_000, 20261221
ARMS = ("S","F-CS","F-GS")
PAIRS = (("S","F-GS"),("F-CS","F-GS"),("S","F-CS"))
PATHS = ("followup/observations.json","interventions/derived/relay_observations.json",
         "interventions/derived/relay_summary.json","interventions/mechanism/hop_summary.json")


def inputs():
    archive = HERE.parent/"Upload"/"03-Software.zip"
    if archive.is_file():
        with ZipFile(archive) as z:
            raw = {n:z.read(n) for n in PATHS}
    else:
        # In the unpacked release, this script lives in posthoc/analysis_first/.
        raw = {n:(HERE.parents[1]/n).read_bytes() for n in PATHS}
    hashes = {name:hashlib.sha256(x).hexdigest() for name,x in raw.items()}
    assert hashes[PATHS[0]] == "eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac"
    assert hashes[PATHS[1]] == "3bc0a650f104ba2d13ddae8568a10603ada33d1bed8d0bbe80c8e83a4e415190"
    return hashes, [json.loads(raw[n]) for n in PATHS]


def sample_counts(labels):
    # Reproduce the draw order in followup/summarize.py, keeping seed triples paired.
    _, rev = np.unique(labels,return_inverse=True)
    size = int(rev.max())+1
    random = np.random.Generator(np.random.PCG64(SEED))
    samples = random.integers(size,size=(B,size))
    counts = np.zeros((B,size),dtype=np.int64)
    np.add.at(counts,(np.arange(B)[:,None],samples),1)
    return counts[:,rev]


def contrast(x,weights,mask=None):
    assert x.shape == (K,N)
    if mask is None:
        mask = np.ones_like(x,dtype=bool)
    numerator = (x*mask).sum(axis=0)
    denominator = mask.sum(axis=0)
    y,n = weights@numerator,weights@denominator
    assert np.all(n>0)
    q = np.quantile(y/n,[.025,.975],method="linear")
    return (100*np.array([numerator.sum()/denominator.sum(),*q])).round(6).tolist()


def paired_columns(data,relay,arm,expected):
    names = [f"{arm}-s{i}" for i in range(1,K+1)]
    def col(key):
        x = np.array([[r[key] for r in data["runs"][m]] for m in names],dtype=np.int64)
        assert x.shape == (K,N)
        return x
    v = {}
    for view in ("first","full"):
        items = []
        for m in names:
            label = f"{m}__{m}__{view}"
            assert relay["cells"][label] == {"view":view,"board":m,"answerer":m}
            rs = relay["runs"][label]
            assert len(rs)==N and all(r["em"] in (0,1) and (r["parsable"] or not r["em"]) for r in rs)
            items.append([r["em"] for r in rs])
        v[view] = np.asarray(items,dtype=np.int64)
    v["gain"] = v["full"]-v["first"]
    # Sixteen initial reader calls. A later wave exists iff at least one more reader was called.
    readers = col("reader_calls")
    depth = np.where(readers==16,1,col("calls")-readers+1)
    assert np.array_equal(readers>16,depth>1)
    assert np.all((depth>=1)&(depth<=4)&(readers>=15+depth)&(readers<=16*depth))
    assert np.bincount(depth.ravel(),minlength=5)[1:].tolist()==expected["reader_depth_1_to_4"]
    v["continued"] = readers>16
    for metric, ref in (("exact","exact_absent_then_w1_to_w4"),("hop","last_hop_absent_then_w1_to_w4")):
        w = col(metric+"_first_wave")
        assert np.all((w>=0)&(w<=depth))
        assert np.bincount(w.ravel(),minlength=5).tolist()==expected[ref]
        v[metric] = w
    return v


def matched_coverage(a,b,metric,weights):
    x,y = a[metric],b[metric]
    both_missed = (x!=1)&(y!=1)  # Zero denotes never covered.
    both_continued = a["continued"] & b["continued"]
    left,right = (x>1).astype(np.int64),(y>1).astype(np.int64)
    ret = {"both_continued_pairs":int(both_continued.sum())}
    for label,mask in (("both_missed",both_missed),("both_missed_and_both_continued",both_missed & both_continued)):
        n = int(mask.sum())
        assert n>0
        ret[label] = {
            "pairs":n,"questions":int(mask.any(axis=0).sum()),
            "pairs_by_seed":mask.sum(axis=1).tolist(),
            "later_counts":[int((m*mask).sum()) for m in (left,right)],
            "left_only":int(((left>right)&mask).sum()),"right_only":int(((right>left)&mask).sum()),
            "both_later":int(((left==1)&(right==1)&mask).sum()),
            "neither_later":int(((left==0)&(right==0)&mask).sum()),
            "later_pct_left":contrast(left,weights,mask),
            "later_pct_right":contrast(right,weights,mask),
            "delta_pp":contrast(left-right,weights,mask)}
        row = ret[label]
        # Same selected pairs, different endpoint. Do later views also improve forced EM?
        row["forced_EM_on_same_pairs_pp"] = {
            "left_full_minus_first":contrast(a["gain"],weights,mask),
            "right_full_minus_first":contrast(b["gain"],weights,mask),
            "difference_in_gains":contrast(a["gain"]-b["gain"],weights,mask)}
        assert sum(row[k] for k in ("left_only","right_only","both_later","neither_later"))==n
        assert row["later_counts"]==[row["left_only"]+row["both_later"],row["right_only"]+row["both_later"]]
    return ret


def main():
    hashes,(data,relay,summary,hops) = inputs()
    assert relay["n"]==N and relay["total"]==17400 and len(relay["runs"])==58
    assert len(data["clusters"])==N and len(set(data["clusters"]))==164
    wq = sample_counts(np.arange(N))
    wc = sample_counts(data["clusters"])
    v = {a:paired_columns(data,relay,a,hops["held_out_by_hops"]["all"]["arms"][a]) for a in ARMS}
    output = {
        "inputs_sha256":hashes,"draws":B,"PCG64":SEED,"questions":N,"seeds":K,
        "labels":{"S":"Revert Credit","F-CS":"Card only","F-GS":"Group"},
        "description":"All intervals are pointwise bootstrap estimates [effect, lower, upper] conditional on the fitted runs. Percentages use 0 to 100. Comparisons are left minus right. Selected subsets depend on both observed rollouts.",
        "forced_answer":{},"forced_contrasts":{},"coverage":{}}
    for m in ARMS:
        arm = v[m]
        correct = {k:arm[k].sum(axis=1).tolist() for k in ("first","full")}
        for k in correct:
            assert correct[k]==summary["means"][m][k]["correct_counts"]
        gain = contrast(arm["gain"],wq)
        cluster_gain = contrast(arm["gain"],wc)
        orig = summary["contrasts"][m]["full - first"]
        for result,field in ((gain,"ci_pp"),(cluster_gain,"cluster_pp")):
            assert np.allclose(result,[orig["pp"],*orig[field]],rtol=0,atol=1e-6)
        output["forced_answer"][m] = {
            "correct_by_seed":correct,"first_pct":contrast(arm["first"],wq),
            "full_pct":contrast(arm["full"],wq),"full_minus_first_pp":gain,
            "support_cluster_gain_pp":cluster_gain,
            "became_correct":int((arm["gain"]>0).sum()),"became_wrong":int((arm["gain"]<0).sum())}
    for a,b in PAIRS:
        pair = f"{a} vs {b}"
        d = {k:v[a][k]-v[b][k] for k in ("first","full","gain")}
        assert np.array_equal(d["gain"],d["full"]-d["first"])
        output["forced_contrasts"][pair] = {
            "question_pp":{k:contrast(x,wq) for k,x in d.items()},
            "support_cluster_pp":{k:contrast(x,wc) for k,x in d.items()},
            "by_seed_counts_out_of_300":{k:x.sum(axis=1).tolist() for k,x in d.items()}}
        output["coverage"][pair] = {k:matched_coverage(v[a],v[b],k,wq) for k in ("exact","hop")}
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else Path("first-replay.json")
    dest.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for pair,d in output["forced_contrasts"].items():
        print(pair,d["question_pp"],"cluster interaction",d["support_cluster_pp"]["gain"])
        for k,c in output["coverage"][pair].items():
            print(k)
            for name in ("both_missed","both_missed_and_both_continued"):
                print(name,c[name]["questions"],c[name]["pairs"],c[name]["later_counts"],c[name]["delta_pp"])
    print("All published first/final EM counts, intervals, depths and coverage histories matched.")


if __name__=="__main__":
    main()

