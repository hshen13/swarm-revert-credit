# CPU simulation on the feasibility data: does choosing items from the loop's history beat random truncation?
import json, itertools, numpy as np
D = "/workspace/arr_fcg/results/forward/granite8_a23"
prompts = json.load(open(D + "/prompts.json"))
rows = [json.loads(l) for l in open(D + "/scores.jsonl")]
rows = [r for r in rows if r.get("repeat", 0) == 0]
ids = sorted({r["id"] for r in rows}); pid = [p["id"] for p in prompts]
ix = {i: k for k, i in enumerate(ids)}; px = {p: k for k, p in enumerate(pid)}
Y = np.full((len(pid), len(ids)), np.nan)
for r in rows: Y[px[r["prompt"]], ix[r["id"]]] = float(r["correct"])
assert not np.isnan(Y).any(), "missing cells"
hist = [px[p["id"]] for p in prompts if p["split"] == "history"]
test = [px[p["id"]] for p in prompts if p["split"] == "test"]
parent = {px[p["id"]]: px[p["parent"]] for p in prompts if p.get("parent") not in (None, "None")}
rng = np.random.default_rng(20261121)
n = Y.shape[1]
print("prompts", Y.shape[0], "items", n, "mean score hist %.3f test %.3f" % (Y[hist].mean(), Y[test].mean()))
print("item variance across history prompts: zero-variance items", int((Y[hist].var(0) == 0).sum()), "of", n)

def detectable(a, b, B=2000):
    d = Y[a] - Y[b]; m = d.mean()
    bs = d[rng.integers(0, n, size=(B, n))].mean(1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return (lo > 0 or hi < 0), m

pairs_all = [(a, b) for a, b in itertools.combinations(test, 2)]
pairs_pc = [(c, p) for c, p in parent.items() if c in test and p in test]
def prep(pairs):
    out = []
    for a, b in pairs:
        det, m = detectable(a, b)
        if det: out.append((a, b, np.sign(m)))
    return out
det_all, det_pc = prep(pairs_all), prep(pairs_pc)
print("test pairs", len(pairs_all), "detectable", len(det_all), "| parent-child", len(pairs_pc), "detectable", len(det_pc))

H = Y[hist]                      # history outcomes
var = H.var(0)
# pairwise history differences: target = full-set mean difference
hp = [(a, b) for a, b in itertools.combinations(range(len(hist)), 2)]
Dh = np.array([H[a] - H[b] for a, b in hp])          # (pairs, items)
th = Dh.mean(1)

def acc_items(items, w, pairs):
    ok = 0.0
    for a, b, s in pairs:
        v = float(((Y[a, items] - Y[b, items]) * w).sum())
        ok += 1.0 if np.sign(v) == s else (0.5 if v == 0 else 0.0)
    return ok / max(1, len(pairs))

def greedy_select(k):
    # forward selection of items whose mean difference best tracks the full difference on history pairs
    chosen = []
    for _ in range(k):
        best, bj = None, None
        cur = Dh[:, chosen].sum(1) if chosen else np.zeros(len(hp))
        for j in range(n):
            if j in chosen: continue
            est = (cur + Dh[:, j]) / (len(chosen) + 1)
            # sign agreement on history pairs, ties broken by correlation
            score = (np.sign(est) == np.sign(th)).mean() + 1e-3 * (np.corrcoef(est, th)[0, 1] if est.std() > 0 else 0)
            if best is None or score > best: best, bj = score, j
        chosen.append(bj)
    return chosen

def ridge_weights(items, lam=1.0):
    X = Dh[:, items]
    w = np.linalg.solve(X.T @ X + lam * np.eye(len(items)), X.T @ th)
    return w

print("\nk | random (mean of 2000 draws) | top-variance | nonzero-variance random | greedy history | greedy+ridge   [all detectable pairs / parent-child]")
for k in (2, 5, 10, 20, 30, 50):
    res = {}
    for name, pairs in (("all", det_all), ("pc", det_pc)):
        r = np.mean([acc_items(rng.choice(n, k, replace=False), np.ones(k), pairs) for _ in range(2000)])
        tv = np.argsort(-var)[:k]; a_tv = acc_items(tv, np.ones(k), pairs)
        nz = np.where(var > 0)[0]
        a_nz = np.mean([acc_items(rng.choice(nz, min(k, len(nz)), replace=False), np.ones(min(k, len(nz))), pairs) for _ in range(2000)])
        g = greedy_select(k); a_g = acc_items(g, np.ones(k), pairs)
        a_gr = acc_items(g, ridge_weights(g), pairs)
        res[name] = (r, a_tv, a_nz, a_g, a_gr)
    print("%2d | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f" % (k, res["all"][0], res["pc"][0], res["all"][1], res["pc"][1], res["all"][2], res["pc"][2], res["all"][3], res["pc"][3], res["all"][4], res["pc"][4]))

# how many items would random truncation need for 0.90 on all detectable pairs
for k in (12, 15, 18, 25, 40):
    r = np.mean([acc_items(rng.choice(n, k, replace=False), np.ones(k), det_all) for _ in range(2000)])
    print("random k=%d: %.3f" % (k, r))
# leave-one-family-out check of the greedy selection: families are test-0..3; history families are separate already
flips = np.abs(Y[[c for c in parent]] - Y[[parent[c] for c in parent]]).mean()
print("mean share of items whose correctness differs between child and parent: %.3f" % flips)
