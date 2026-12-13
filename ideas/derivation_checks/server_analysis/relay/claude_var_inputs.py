"""Read-only (CPU). Inputs for the variance comparison (gold hops for measurement only).
Per training rollout: reader outputs, posted cards, posted cards that state a gold hop fact (on-chain), EM.
Within-task variance of EM across the G rollouts of one task, and the removal deltas of arm E's gate (on/off chain)."""
import json, sys, collections, statistics as st
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import train_items

c = collections.Counter(); em_by_task = collections.defaultdict(list); n_roll = 0
for upd in sys.argv[1:]:
    rows = json.load(open(f"{upd}/rollout.json"))["rows"]
    ids = sorted({r["problem"] for r in rows}); gold = dict(annotations(set(ids)))
    for r in rows:
        n_roll += 1; hops = gold.get(r["problem"])
        em_by_task[(upd, r["problem"])].append(float(r["em"] or 0))
        for wv in r["waves"]:
            for x in wv["readers"]:
                c["outputs"] += 1
                if x.get("posted"):
                    c["posted"] += 1
                    if hops and any(hop_fact(dict(x["card"]), h) for h in hops): c["posted on-chain"] += 1
groups = [v for v in em_by_task.values() if len(v) > 1]
p = st.mean(e for v in groups for e in v)
within = st.mean(st.pvariance(v) * len(v) / (len(v) - 1) for v in groups)
print(json.dumps({"rollouts": n_roll, "per rollout": {k: round(v / n_roll, 2) for k, v in c.items()},
                  "train EM": round(p, 3), "Var(EM)": round(p * (1 - p), 3), "within-task Var(EM) (unbiased)": round(within, 3),
                  "groups": len(groups), "group size": statistics_mode if (statistics_mode := st.mode(len(v) for v in groups)) else None}))
