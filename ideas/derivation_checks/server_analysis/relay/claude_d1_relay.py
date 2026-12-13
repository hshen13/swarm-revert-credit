"""Read-only (CPU): where the relay breaks after stage-D1 training. Gold hops are used for measurement only.
For each readout: first-hop holder at wave 1 (posted the first-hop value / NONE / other); for tasks without the
last hop after wave 1: previous hop on the board, holder in the wave-2 frontier, what the holder wrote."""
import json, collections, sys
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize as N

BASE = Path("/workspace/arr_swarm/results/train_a13/qwen35_9b")
READOUTS = sys.argv[1:] or ["D0/a", "D0/b", "O/evaluation_4/ungated", "OA/evaluation_4/ungated", "GT/evaluation_4/ungated"]
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))


def text_of(x):
    return (x.get("call") or {}).get("text", "")


def kind(t, aliases):
    if t.strip().startswith("NONE") or t.partition(":")[2].strip().upper().startswith("NONE"):
        return "NONE"
    return "right" if N(t.partition(":")[2].strip()) in aliases else "other"


for ro in READOUTS:
    c = collections.Counter()
    for p in sorted((BASE / ro).glob("musique_*.json")):
        r = json.loads(p.read_text())
        pid = r["problem"]
        item, hops = items[pid], gold[pid]
        last, first = hops[-1], hops[0]
        task = item.policy_input()
        ev = task.evidence
        hands = task.policy_evidence_indices(r["share_count"])
        slot = {q: s for s, h in enumerate(hands) for q in h}
        W = r["waves"]
        c["tasks"] += 1
        # first-hop holder at wave 1
        fs = slot[first["paragraph"]]
        fo = [x for x in W[0]["readers"] if x["share"] == fs]
        if fo:
            k = kind(text_of(fo[0]), {N(a) for a in first.get("aliases", [first["answer"]])} | {N(first["answer"])})
            c["F first-hop holder wave 1: " + k] += 1
        c["F first-hop value on board after wave 1"] += any(hop_fact(dict(cd), first) for cd in W[0]["board"])
        have1 = any(hop_fact(dict(cd), last) for cd in W[0]["board"])
        final = max((w["board"] for w in W), key=len)
        haveF = any(hop_fact(dict(cd), last) for cd in final)
        if have1:
            c["A last on board after wave 1"] += 1
            continue
        c["B missing after wave 1"] += 1
        c["B filled by end"] += haveF
        prev = hops[-2]
        lslot = slot[last["paragraph"]]
        prev_other = [cd for cd in W[0]["board"] if hop_fact(dict(cd), prev) and cd["share"] != lslot]
        c["B prev hop on board (another reader)"] += bool(prev_other)
        if len(W) > 1 and W[1]["readers"] is not None:
            w2 = [x for x in W[1]["readers"] if x["share"] == lslot]
            if w2:
                c["B holder in wave-2 frontier"] += 1
                c["B   holder wrote " + kind(text_of(w2[0]), {N(a) for a in last["aliases"]})] += 1
            else:
                c["B holder not in frontier" + (" (prev hop on board)" if prev_other else " (prev hop not on board)")] += 1
    print("READOUT", ro, json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))
