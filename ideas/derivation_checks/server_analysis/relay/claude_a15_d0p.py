"""Read-only (CPU): what changed between I8''' and I8'''' (Amendment 15 runtime) on the same 50 items and adapters.
Pairs: base (train_a13 D0/a vs train_a15 D0/a), OA update-4 adapter (train_a13 OA/evaluation_4/ungated vs
train_a15 D0/b).  EM ledger EM = P(L) q_L + (1-P(L)) q_notL, board size, waves, paired flips, first-hop holder.
Gold hops are used for measurement only."""
import json, collections, random, statistics as st
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize as N

R = Path("/workspace/arr_swarm/results")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
PAIRS = [("base", R / "train_a13/qwen35_9b/D0/a", R / "train_a15/qwen35_9b/D0/a"),
         ("OA u4", R / "train_a13/qwen35_9b/OA/evaluation_4/ungated", R / "train_a15/qwen35_9b/D0/b")]


def load(d):
    return {r["problem"]: r for r in (json.loads(p.read_text()) for p in sorted(d.glob("musique_*.json")))}


def stats(rows):
    c = collections.Counter()
    for pid, r in rows.items():
        hops = gold[pid]
        final = r["waves"][-1]["board"]
        L = any(hop_fact(dict(cd), hops[-1]) for cd in final)
        c["n"] += 1; c["em"] += r["em"]; c["L"] += L; c["emL"] += r["em"] * L; c["emnL"] += r["em"] * (not L)
        c["cards"] += len(final)
        c["distinct values"] += len({N(cd["value"]) for cd in final})
        c["waves"] += len(r["waves"])
        c["L after wave 1"] += any(hop_fact(dict(cd), hops[-1]) for cd in r["waves"][0]["board"])
        checks = collections.Counter(x["check"] for w in r["waves"] for x in (w["readers"] or []))
        for k, v in checks.items():
            c["check " + k] += v
        w1 = {x["share"]: x for x in r["waves"][0]["readers"]}
        hands = items[pid].policy_input().policy_evidence_indices(r["share_count"])
        fs = [s for s, h in enumerate(hands) if hops[0]["paragraph"] in h][0]
        c["first-hop holder NONE at wave 1"] += w1[fs]["check"] == "none"
        c["seconds"] += r["seconds"]
    return c


def show(name, c):
    n = c["n"]
    print(f"  {name:6s} EM {c['em']:.0f}/{n}  P(L) {c['L']}/{n}  q_L {c['emL']:.0f}/{c['L']}  q_notL {c['emnL']:.0f}/{n - c['L']}"
          f"  L after w1 {c['L after wave 1']}  cards {c['cards']/n:.1f} (distinct values {c['distinct values']/n:.1f})"
          f"  waves {c['waves']/n:.2f}  first-hop NONE {c['first-hop holder NONE at wave 1']}  sec {c['seconds']/n:.3f}")
    print("         checks:", {k[6:]: v for k, v in sorted(c.items()) if k.startswith("check ")})


for name, a, b in PAIRS:
    A, B = load(a), load(b)
    print(f"PAIR {name}: {a.relative_to(R)}  vs  {b.relative_to(R)}")
    show("before", stats(A)); show("after", stats(B))
    common = sorted(set(A) & set(B))
    flips = collections.Counter((int(A[p]["em"]), int(B[p]["em"])) for p in common)
    d = [B[p]["em"] - A[p]["em"] for p in common]
    rng = random.Random(0)
    boot = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(10000))
    print(f"  paired flips (before, after): {dict(flips)}  diff {st.mean(d):+.3f}  95% CI [{boot[249]:+.3f}, {boot[9749]:+.3f}]")
    # where the gained / lost items sit: last hop on board before/after
    for p in common:
        if A[p]["em"] != B[p]["em"]:
            hops = gold[p]
            la = any(hop_fact(dict(cd), hops[-1]) for cd in A[p]["waves"][-1]["board"])
            lb = any(hop_fact(dict(cd), hops[-1]) for cd in B[p]["waves"][-1]["board"])
            print(f"     {p[:40]:40s} em {int(A[p]['em'])}->{int(B[p]['em'])}  L {int(la)}->{int(lb)}  hops {len(hops)}"
                  f"  cards {len(A[p]['waves'][-1]['board'])}->{len(B[p]['waves'][-1]['board'])}  answer {A[p]['answer']!r} -> {B[p]['answer']!r}")
