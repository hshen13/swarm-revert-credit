"""Read-only (CPU). Does the answerer's accuracy with the last hop on the board (q_L) fall with the number of
non-hop cards on the final board? Gold hops (dev annotations) are used only to label cards.
Usage: python claude_ql_vs_board.py label=dir [label=dir ...]"""
import json, sys, collections, math
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems

items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
pooled = collections.defaultdict(lambda: [0, 0])
rows_all = []
for spec in sys.argv[1:]:
    lab, d = spec.split("=", 1)
    per = collections.defaultdict(lambda: [0, 0]); nL = em = n = 0; cards = 0
    for p in sorted(Path(d).glob("musique_*.json")):
        r = json.loads(p.read_text()); hops = gold[r["problem"]]
        board = r["waves"][-1]["board"]
        hop_cards = sum(any(hop_fact(dict(c), h) for h in hops) for c in board)
        dis = len(board) - hop_cards
        L = any(hop_fact(dict(c), hops[-1]) for c in board)
        e = r["em"] or 0
        n += 1; em += e; cards += len(board)
        if L:
            nL += 1
            b = "0-2" if dis <= 2 else "3-5" if dis <= 5 else "6-9" if dis <= 9 else "10+"
            per[b][0] += e; per[b][1] += 1; pooled[b][0] += e; pooled[b][1] += 1
            rows_all.append((dis, e))
    qs = " ".join(f"{b}:{per[b][0]}/{per[b][1]}" for b in ("0-2", "3-5", "6-9", "10+") if per[b][1])
    print(f"{lab:22s} n={n} EM={em} L={nL} cards/task={cards / max(1, n):.2f}  q_L by non-hop cards: {qs}")
print("POOLED q_L by non-hop cards:", " ".join(f"{b}:{pooled[b][0]}/{pooled[b][1]}={pooled[b][0] / pooled[b][1]:.2f}"
                                          for b in ("0-2", "3-5", "6-9", "10+") if pooled[b][1]))
# logistic fit q_L = sigmoid(a + b*dis) by Newton
a = b = 0.0
for _ in range(50):
    ga = gb = haa = hab = hbb = 0.0
    for x, y in rows_all:
        p = 1 / (1 + math.exp(-(a + b * x))); w = p * (1 - p)
        ga += y - p; gb += (y - p) * x; haa += w; hab += w * x; hbb += w * x * x
    det = haa * hbb - hab * hab
    a += (hbb * ga - hab * gb) / det; b += (haa * gb - hab * ga) / det
se_b = math.sqrt(haa / det)
print(f"LOGIT q_L = sigmoid({a:+.3f} {b:+.3f}*noncards)  se(b)={se_b:.3f}  n={len(rows_all)}")
for x in (2, 5, 8, 12):
    print(f"  predicted q_L at {x} non-hop cards: {1 / (1 + math.exp(-(a + b * x))):.3f}")
