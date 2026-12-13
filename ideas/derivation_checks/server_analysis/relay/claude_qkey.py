"""Read-only (CPU): can wave 1 tell the first-hop holder apart? Uses the runtime field question_key_match
(a paragraph title of the reader's share appears in the question). Gold hops are used for measurement only."""
import json, collections, statistics, sys
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize as N

BASE = Path("/workspace/arr_swarm/results/train_a13/qwen35_9b")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
for ro in sys.argv[1:] or ["D0/b", "O/evaluation_4/ungated", "OA/evaluation_4/ungated"]:
    c = collections.Counter()
    nmatch = []
    for p in sorted((BASE / ro).glob("musique_*.json")):
        r = json.loads(p.read_text())
        hops = gold[r["problem"]]
        task = items[r["problem"]].policy_input()
        hands = task.policy_evidence_indices(r["share_count"])
        slot = {q: s for s, h in enumerate(hands) for q in h}
        fs, ls = slot[hops[0]["paragraph"]], slot[hops[-1]["paragraph"]]
        w1 = {x["share"]: x for x in r["waves"][0]["readers"]}
        m = [s for s, x in w1.items() if x.get("question_key_match")]
        nmatch.append(len(m))
        c["tasks"] += 1
        c["first-hop holder question-key-matched"] += fs in m
        c["last-hop holder question-key-matched"] += ls in m
        t = (w1[fs].get("call") or {}).get("text", "")
        isnone = "NONE" in t.upper()
        c["first-hop holder wrote NONE"] += isnone
        c["first-hop holder wrote NONE and is matched"] += isnone and fs in m
        nm = [s for s in m if s not in (fs, ls)]
        c["matched readers that hold neither first nor last hop"] += len(nm)
        c["matched readers that wrote NONE"] += sum("NONE" in ((w1[s].get("call") or {}).get("text", "")).upper() for s in m)
    print("READOUT", ro, json.dumps(dict(sorted(c.items())), indent=1),
          "matched readers per task mean %.2f median %s max %d" % (statistics.mean(nmatch), statistics.median(nmatch), max(nmatch)))
