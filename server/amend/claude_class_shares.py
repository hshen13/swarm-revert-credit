"""Read-only (CPU). Post-hoc (labelled as such): class-level credit shares on the A21 B batch.
Classes use gold hops of the training items (measurement only, from data/raw/musique_train.jsonl).
Then compare, per cell, the observed probe contrast change with the class-level share contrast."""
import json, sys, math, collections, glob, os
from swarm.ours_v4 import contains
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import train_items
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize as N

B = "/workspace/arr_swarm/results/a21/B"
rows = json.load(open("/workspace/arr_swarm/results/train_a19/qwen35_9b/BL-MAGRPO/update_1/rollout.json"))["rows"]
sh = json.load(open(f"{B}/shares.json")); W = sh["weights"]
ids = sorted({r["problem"] for r in rows})
gold = dict(annotations(set(ids), path=ROOT / "data/raw/musique_train.jsonl"))
items = {i.id: i for i in train_items(ids)}
outs = []
for r in rows:
    hops = gold.get(r["problem"], [])
    task = items[r["problem"]].policy_input(); hands = task.policy_evidence_indices(r["share_count"])
    for wv in r["waves"]:
        for x in wv["readers"]:
            t = x["call"]["text"].strip(); isv = t.upper().startswith("VALUE"); v = N(t.partition(":")[2]) if isv else ""
            hand = set(hands[x["share"]]); held = [h for h in hops if h["paragraph"] in hand]
            al = set()
            for h in held: al |= {N(a) for a in h.get("aliases", [h["answer"]])} | {N(h["answer"])}
            trig = {N(u) for u in (x.get("triggers") or [])}
            w1 = wv["wave"] == 1
            if held:
                if not isv: k = "NONE"
                elif v in al: k = "exact"
                elif any(a and a in v for a in al): k = "sentence"
                elif v in trig: k = "echo"
                else: k = "other"
                k = ("w1-holder-" if w1 else "woken-holder-") + k
            else:
                k = ("w1-non-" if w1 else "woken-non-") + ("VALUE" if isv else "NONE")
            outs.append((k, max(1, len(x["call"].get("completion_ids") or []))))
assert len(outs) == len(W["E1"]), (len(outs), len(W["E1"]))
# order check against E1 = EM - group mean
grp = collections.defaultdict(list)
for r in rows: grp[r["problem"]].append(r["em"] or 0)
e1 = []
for r in rows:
    m = sum(grp[r["problem"]]) / len(grp[r["problem"]])
    for wv in r["waves"]:
        for x in wv["readers"]: e1.append((r["em"] or 0) - m)
print("order check E1 max abs diff:", max(abs(a - b) for a, b in zip(e1, W["E1"])))
cnt = collections.Counter(k for k, _ in outs); print("class counts:", dict(sorted(cnt.items())))
def shares(A):
    R = math.sqrt(sum(a * a * l for a, (k, l) in zip(A, outs)))
    out = {}
    for pre in ("w1-holder-", "w1-non-", "woken-holder-", "woken-non-"):
        idx = [i for i, (k, _) in enumerate(outs) if k.startswith(pre)]
        if not idx: continue
        for k in {outs[i][0] for i in idx}:
            p = sum(outs[i][0] == k for i in idx) / len(idx)
            out[k] = sum(A[i] * ((outs[i][0] == k) - p) for i in idx) / R
    return out
CON = {"P1 VALUE − NONE": ("w1-holder-exact", "w1-holder-NONE"), "P2 VALUE − NONE": ("w1-non-VALUE", "w1-non-NONE"),
       "P3 exact − sentence": ("woken-holder-exact", "woken-holder-sentence"),
       "P3 exact − echo": ("woken-holder-exact", "woken-holder-echo"), "P3 exact − NONE": ("woken-holder-exact", "woken-holder-NONE")}
table = []
for e in sorted(W):
    s = shares(W[e])
    for S in (1, 8):
        f = f"{B}/{e}_S{S}.json"
        if not os.path.exists(f): continue
        obs = json.load(open(f))["contrasts"]
        for name, (a, b) in CON.items():
            x = s.get(a, 0.0) - s.get(b, 0.0)
            table.append((e, S, name, S * x, obs[name]["mean"], obs[name]["se"]))
for row in table: print("%s S%d %-22s S*share=%+.4f obs=%+.4f se=%.4f" % row)
for name in CON:
    pts = [(t[3], t[4]) for t in table if t[2] == name]
    if len(pts) < 3: continue
    sx = sum(x * y for x, y in pts) / max(1e-12, sum(x * x for x, _ in pts))
    ss = sum((y - sx * x) ** 2 for x, y in pts); st = sum((y - sum(q for _, q in pts) / len(pts)) ** 2 for _, y in pts)
    sign = sum((x > 0) == (y > 0) for x, y in pts if abs(x) > 1e-9) / max(1, sum(abs(x) > 1e-9 for x, _ in pts))
    print("FIT %-22s slope=%+.3f R2(through0)=%.2f sign-agree=%.2f n=%d" % (name, sx, 1 - ss / st if st else float('nan'), sign, len(pts)))
