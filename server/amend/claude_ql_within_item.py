"""Read-only (CPU). Within-item version of the distraction law: for each development item, over readouts where the
last hop is on the final board, compare pairs with different numbers of non-hop cards k. Among pairs whose EM differs,
how often is the lower-k board the correct one? Also a fixed-effects (within-item demeaned) linear slope of EM on k.
Gold hops label cards only. Usage: python claude_ql_within_item.py label=dir ..."""
import json, sys, collections, itertools
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
per = collections.defaultdict(list)
for spec in sys.argv[1:]:
    lab, d = spec.split("=", 1)
    for p in sorted(Path(d).glob("musique_*.json")):
        r = json.loads(p.read_text()); hops = gold[r["problem"]]; board = r["waves"][-1]["board"]
        if not any(hop_fact(dict(c), hops[-1]) for c in board): continue
        k = len(board) - sum(any(hop_fact(dict(c), h) for h in hops) for c in board)
        per[r["problem"]].append((k, r["em"] or 0, lab))
conc = disc = tie_k = 0
for pid, xs in per.items():
    for (k1, e1, _), (k2, e2, _) in itertools.combinations(xs, 2):
        if e1 == e2: continue
        if k1 == k2: tie_k += 1; continue
        lowk_right = (e1 > e2) == (k1 < k2)
        conc += lowk_right; disc += not lowk_right
print(f"items with >=2 last-hop readouts: {sum(len(v) >= 2 for v in per.values())}; pairs with differing EM: lower-k right {conc}, higher-k right {disc}, same k {tie_k}")
num = den = 0.0; n = 0
for pid, xs in per.items():
    if len(xs) < 2: continue
    mk = sum(k for k, _, _ in xs) / len(xs); me = sum(e for _, e, _ in xs) / len(xs)
    for k, e, _ in xs:
        num += (k - mk) * (e - me); den += (k - mk) ** 2; n += 1
print(f"within-item slope dEM/dk = {num / den:+.4f} per non-hop card (n={n} readout-items)")
