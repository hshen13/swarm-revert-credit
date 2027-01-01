"""Descriptive coverage checks using only the released numerical data. CPU, NumPy."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O.")
ARMS = ("S","F-CS","F-GS")
PAIRS = (("S","F-GS"), ("F-CS","F-GS"), ("S","F-CS"))
N, K, B, SEED = 300, 3, 10000, 20261221


def measures(data, arm, reference):
    def col(name):
        x = np.array([[r[name] for r in data["runs"][f"{arm}-s{s}"]] for s in (1,2,3)])
        assert x.shape == (K,N) and x.dtype.kind in "iu"
        return x
    readers = col("reader_calls")
    depth = np.where(readers == 16, 1, 1+col("calls")-readers)
    assert (depth >= 1).all() and (depth <= 4).all()
    v = {"em":col("em")}
    assert np.isin(v["em"],[0,1]).all()
    for k,field in (("exact","exact_absent_then_w1_to_w4"),("hop","last_hop_absent_then_w1_to_w4")):
        w = col(k+"_first_wave")
        assert (w >= 0).all() and (w <= depth).all()
        assert np.bincount(w.ravel(),minlength=5).tolist() == reference[arm][field]
        v[k+"_in_wave1"] = (w == 1).astype(int)
        v[k+"_on_board"] = (w > 0).astype(int)
        v[k+"_later"] = (w > 1).astype(int)
        assert np.array_equal(v[k+"_in_wave1"]+v[k+"_later"],v[k+"_on_board"])
    v["em_without_exact"] = v["em"]*(1-v["exact_on_board"])
    v["em_with_exact"] = v["em"]*v["exact_on_board"]
    for stage in ("in_wave1", "on_board"):
        x,h = v["exact_"+stage],v["hop_"+stage]
        v["hop_only_"+stage],v["exact_only_"+stage],v["both_"+stage] = h*(1-x),x*(1-h),h*x
    return v


def weights(labels):
    # Keep all runs for each question together. For sensitivity, keep whole components together.
    _, inv = np.unique(labels, return_inverse=True)
    m = 1 + int(inv.max())
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(m,size=(B,m))
    w = np.zeros((B,m),dtype=np.int64)
    np.add.at(w,(np.arange(B)[:,None],draws),1)
    return w[:,inv]


def interval(diff, w, mask=None):
    if mask is None:
        mask = np.ones_like(diff)
    y,n = (diff*mask).sum(axis=0),mask.sum(axis=0)
    counts = w@n
    assert (counts > 0).all()
    lo,hi = np.quantile((w@y)/counts,[.025,.975],method="linear")
    return (100*np.array([y.sum()/n.sum(),lo,hi])).round(6).tolist()


def main():
    paths = ["followup/observations.json","followup/statistics.json","interventions/mechanism/hop_summary.json"]
    files = {k:(HERE.parents[1]/k).read_bytes() for k in paths}
    hashes = {k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    data,stats,hops = [json.loads(v) for v in files.values()]
    assert hashes[paths[0]] == hops["inputs_sha256"][paths[0]]
    assert hashes[paths[0]] == "eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac"
    assert len(data["clusters"]) == N and len(set(data["clusters"])) == 164
    wq,wc = weights(np.arange(N)),weights(data["clusters"])
    v = {a:measures(data,a,hops["held_out_by_hops"]["all"]["arms"]) for a in ARMS}
    out = {
        "inputs_sha256":hashes,"questions":N,"seeds":K,"bootstrap_draws":B,"PCG64":SEED,
        "labels":{"S":"Revert Credit","F-CS":"Card only","F-GS":"Group"},
        "method":"Pointwise percentile intervals conditional on the three fitted policies per method. Descriptive, unadjusted. Each vector is [delta, lower, upper] in percentage points. Resample questions with all runs paired, or entire support components in the sensitivity check.",
        "counts_out_of_900":{},"contrasts":{},
    }
    for a in ARMS:
        cnt = {k:int(x.sum()) for k,x in v[a].items()}
        assert cnt["em"] == cnt["em_with_exact"] + cnt["em_without_exact"]
        for k,count in cnt.items():
            if k in stats["runs"][a]["mean"]:
                assert np.isclose(count/(K*N),stats["runs"][a]["mean"][k],atol=1e-12,rtol=0)
        out["counts_out_of_900"][a] = cnt
    for a,b in PAIRS:
        pair = a+" vs "+b
        r = out["contrasts"][pair] = {"question_pp":{}, "support_cluster_pp":{}}
        old = stats["contrasts"][pair]
        assert len(old["board"]) == 6
        for k in v[a]:
            diff = v[a][k]-v[b][k]
            q = r["question_pp"][k] = interval(diff,wq)
            r["support_cluster_pp"][k] = interval(diff,wc)
            if k in old["board"]:
                item = old["board"][k]
                assert np.allclose(q,100*np.array([item["delta"],*item["ci"]]),atol=1e-6,rtol=0)
            if k=="em":
                assert np.allclose(q,100*np.array([old["em"],*old["ci"]]),atol=1e-6,rtol=0)
        if b=="F-GS":
            def gap(k):
                return int((v[a][k]-v[b][k]).sum())
            r["first_wave_share_of_net_gap_pct"] = {
                k:round(100*gap(k+"_in_wave1")/gap(k+"_on_board"),5) for k in ("exact","hop")}
        neither = (1-v[a]["exact_on_board"])*(1-v[b]["exact_on_board"])
        r["post_treatment_neither_exact"] = {
            "warning":"Neither observed board has a whole-value answer alias. Selection depends on both policies. This cannot identify the effect of withholding direct-match credit.",
            "pairs":int(neither.sum()),"questions":int(neither.any(axis=0).sum()),
            "correct":[int((v[m]["em"]*neither).sum()) for m in (a,b)],
            "em_delta_pp":interval(v[a]["em"]-v[b]["em"],wq,neither)}
    assert [(out["counts_out_of_900"][a]["em_with_exact"],out["counts_out_of_900"][a]["em_without_exact"])
            for a in ("S","F-GS")] == [(386,31),(161,142)]
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else Path("wave-replay.json")
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    print("Verified 18 coverage contrasts, 3 EM contrasts and 6 wave histories.")
    for pair,r in out["contrasts"].items():
        print(pair)
        for k in ("hop_in_wave1","hop_on_board","hop_later","hop_only_in_wave1","hop_only_on_board","em_without_exact","em_with_exact"):
            print(k, np.round(r["question_pp"][k],2),np.round(r["support_cluster_pp"][k],2))
        print("Post-treatment subset", r["post_treatment_neither_exact"])


if __name__ == "__main__":
    main()

