"""Paired support-cluster intervals and leave-one-seed-out swap contrasts."""
import json
from pathlib import Path
import numpy as np
from check_first import inputs, sample_counts, contrast, B, K, N, SEED

HERE = Path(__file__).resolve().parent

def swaps(relay, arm):
    names = [f"{arm}-s{i}" for i in range(1,K+1)]
    def em(keys):
        scores = np.asarray([[int(r["em"]) for r in relay["runs"][k]] for k in keys])
        assert scores.shape==(K,N) and np.isin(scores,[0,1]).all()
        return scores
    board = em([f"{name}__base__full" for name in names])
    answerer = em([f"base__{name}__full" for name in names])
    return board,answerer

def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    hashes,(live,relay,_,_) = inputs()
    labels = np.asarray(live["clusters"])
    clusters,idx = np.unique(labels,return_inverse=True)
    m = len(clusters)
    assert (N,K,m,B,SEED)==(300,3,164,10000,20261221)
    assert len(idx)==N
    counts = sample_counts(labels)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(m,size=(B,m))
    den = K*np.bincount(idx)[draws].sum(axis=1)
    assert np.array_equal(den,K*counts.sum(axis=1))
    seed_stats = json.loads((HERE/"seed_results.json").read_bytes())["all"]
    contrasts = json.loads((HERE/"contrasts.json").read_bytes())
    results = {}
    for left,right in [("S","F-GS"),("F-CS","F-GS"),("S","F-CS")]:
        key = left+" vs "+right
        board_l,answer_l = swaps(relay,left)
        board_r,answer_r = swaps(relay,right)
        gb,ga = board_l-board_r,answer_l-answer_r
        d = gb-ga
        assert np.array_equal(d,(board_l-answer_l)-(board_r-answer_r))
        original = seed_stats[key]
        for name,values in [("board",gb),("answerer",ga),("transfer",d)]:
            assert original[name]["counts"]==values.sum(axis=1).tolist()
            assert abs(original[name]["pp"]-100*values.mean())<5.01e-7
            if right=="F-GS":
                assert contrasts[left][name][0]==K*N
                assert original[name]["pp"]==contrasts[left][name][3]
                assert original[name]["q"]==contrasts[left][name][4:]
        point,lo,hi = contrast(d,counts)
        sums = np.bincount(idx,weights=d.sum(axis=0))
        draws_pp = 100*sums[draws].sum(axis=1)/den
        limits = np.quantile(draws_pp,[.025,.975],method="linear")
        assert np.allclose([lo,hi],limits,rtol=0,atol=5.01e-7)
        assert point==original["transfer"]["pp"]
        leave_out = [round(100*float(np.delete(d,i,axis=0).mean()),6) for i in range(K)]
        assert abs(np.mean(leave_out)-point)<1.01e-6
        results[key] = dict(board_pp=original["board"]["pp"],answerer_pp=original["answerer"]["pp"],
                            transfer_pp=point,support_ci_pp=[lo,hi],seed_net=d.sum(axis=1).tolist(),
                            omit_seed_1_2_3_pp=leave_out)
    print(json.dumps(dict(inputs_sha256=hashes,questions=N,paired_seeds=K,support_components=m,
                          draws=B,PCG64=SEED,contrasts=results),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
