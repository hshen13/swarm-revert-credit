"""Read-only: answerer stop decision vs last hop on board (gold for measurement only)."""
import json, collections
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
RES = Path("/workspace/arr_swarm/results")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
for name, d in (("O4", RES / "train_a12_restart/qwen35_9b/O/evaluation_4/ungated"), ("U0", RES / "smoke_v4pp/qwen35_9b/A1/k16")):
    c = collections.Counter()
    for p in sorted(d.glob("musique_*.json")):
        r = json.loads(p.read_text()); hops = gold[r["problem"]]; last = hops[-1]
        for w in r["waves"][1:]:
            have = any(hop_fact(dict(cd), last) for cd in w["board_before"])
            a = w["answerer"]; said = "ANSWER" if (a and not w["final_answerer"] and any(x["used"] is False for x in w["readers"]) or (a and w is r["waves"][-1])) else "MORE"
            key = f"wave {w['wave']} last-hop {'on' if have else 'off'} board"
            c[key + " asked"] += 1
            c[key + " stopped"] += (w is r["waves"][-1])
            c[key + " stopped forced"] += (w is r["waves"][-1] and w["final_answerer"])
            if w is r["waves"][-1]:
                c[key + " stopped EM"] += r["em"]
    print(name, json.dumps(dict(sorted(c.items())), indent=1))
