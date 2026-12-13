# Robustness of history-informed item selection: all 70 splits of the 8 prompt families into 4 history / 4 test.
import json, itertools, numpy as np
D = "/workspace/arr_fcg/results/forward/granite8_a23"
prompts = json.load(open(D + "/prompts.json"))
rows = [json.loads(l) for l in open(D + "/scores.jsonl") if '"repeat": 0' in l]
ids = sorted({r["id"] for r in rows}); pid = [p["id"] for p in prompts]
ix = {i: k for k, i in enumerate(ids)}; px = {p: k for k, p in enumerate(pid)}
Y = np.zeros((len(pid), len(ids)))
for r in rows: Y[px[r["prompt"]], ix[r["id"]]] = float(r["correct"])
n = Y.shape[1]
fam = {}
for p in prompts:
    root = "-".join(p["id"].split("-")[:2]); fam.setdefault(root, []).append(px[p["id"]])
fams = sorted(fam); print("families", {f: len(fam[f]) for f in fams})
rng = np.random.default_rng(7)
# detectable pairs over all 30 prompts, computed once
det = {}
for a, b in itertools.combinations(range(len(pid)), 2):
    d = Y[a] - Y[b]; bs = d[rng.integers(0, n, size=(1000, n))].mean(1); lo, hi = np.quantile(bs, [0.025, 0.975])
    if lo > 0 or hi < 0: det[(a, b)] = np.sign(d.mean())
print("all pairs", 435, "detectable", len(det))

def greedy(H, k):
    hp = list(itertools.combinations(range(H.shape[0]), 2))
    Dh = np.array([H[a] - H[b] for a, b in hp]); th = Dh.mean(1)
    chosen = []
    for _ in range(k):
        cur = Dh[:, chosen].sum(1) if chosen else np.zeros(len(hp))
        est = (cur[:, None] + Dh) / (len(chosen) + 1)
        sc = (np.sign(est) == np.sign(th)[:, None]).mean(0)
        c = np.array([np.corrcoef(est[:, j], th)[0, 1] if est[:, j].std() > 0 else 0 for j in range(n)])
        sc = sc + 1e-3 * c
        sc[chosen] = -1
        chosen.append(int(np.argmax(sc)))
    return chosen

def acc(items, pairs):
    ok = 0.0
    for (a, b), s in pairs:
        v = (Y[a, items] - Y[b, items]).sum()
        ok += 1.0 if np.sign(v) == s else (0.5 if v == 0 else 0.0)
    return ok / max(1, len(pairs))

KS = (1, 2, 3, 5, 10, 20)
out = {k: {"greedy": [], "random": [], "nz": [], "tie_g": [], "tie_r": []} for k in KS}
for hf in itertools.combinations(fams, 4):
    h = [i for f in hf for i in fam[f]]; t = [i for f in fams if f not in hf for i in fam[f]]
    tp = [((a, b), s) for (a, b), s in det.items() if a in t and b in t]
    if len(tp) < 10: continue
    H = Y[h]; nz = np.where(H.var(0) > 0)[0]
    g20 = greedy(H, 20)
    for k in KS:
        g = g20[:k]
        out[k]["greedy"].append(acc(g, tp))
        out[k]["tie_g"].append(np.mean([(Y[a, g] - Y[b, g]).sum() == 0 for (a, b), s in tp]))
        rr = [rng.choice(n, k, replace=False) for _ in range(200)]
        out[k]["random"].append(np.mean([acc(r, tp) for r in rr]))
        out[k]["tie_r"].append(np.mean([np.mean([(Y[a, r] - Y[b, r]).sum() == 0 for (a, b), s in tp]) for r in rr[:50]]))
        out[k]["nz"].append(np.mean([acc(rng.choice(nz, min(k, len(nz)), replace=False), tp) for _ in range(200)]))
print("\nk | greedy mean [min, 10%, median, 90%] | random mean | nonzero-variance random | share of ties greedy / random   (70 splits)")
for k in KS:
    g = np.array(out[k]["greedy"])
    print("%2d | %.3f [%.3f, %.3f, %.3f, %.3f] | %.3f | %.3f | %.3f / %.3f" % (k, g.mean(), g.min(), np.quantile(g, .1), np.median(g), np.quantile(g, .9), np.mean(out[k]["random"]), np.mean(out[k]["nz"]), np.mean(out[k]["tie_g"]), np.mean(out[k]["tie_r"])))
print("splits where greedy beats random at k=2: %.2f, at k=5: %.2f, at k=10: %.2f" % tuple(np.mean(np.array(out[k]["greedy"]) > np.array(out[k]["random"])) for k in (2, 5, 10)))
