"""Read-only (CPU). Gold hops are used only to score. For every reader output at wave >= 2 from the holder of a
gold hop h >= 2 whose previous hop h-1 is already on the board (the relay situation), classify what it wrote:
NONE / right / echo (value equals a value already on the board or its trigger) / own-paragraph-other (value text is
in the reader's own share but is not the hop answer) / not-in-share. Pooled over the readouts given."""
import json, collections, sys
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize as N

items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
for ro in sys.argv[1:]:
    c = collections.Counter()
    for p in sorted(Path(ro).glob("musique_*.json")):
        r = json.loads(p.read_text())
        pid = r["problem"]; item, hops = items[pid], gold[pid]
        task = item.policy_input(); ev = task.evidence
        hands = task.policy_evidence_indices(r["share_count"])
        slot = {q: s for s, h in enumerate(hands) for q in h}
        W = r["waves"]
        seen = set()
        for w in range(1, len(W)):
            before = W[w].get("board_before") or W[w - 1]["board"]
            for h in range(1, len(hops)):
                if (h, ) in seen: continue
                if not any(hop_fact(dict(cd), hops[h - 1]) for cd in before): continue
                if any(hop_fact(dict(cd), hops[h]) for cd in before): continue
                s = slot[hops[h]["paragraph"]]
                outs = [x for x in (W[w]["readers"] or []) if x["share"] == s]
                if not outs: 
                    c["situation: holder not woken"] += 1; seen.add((h,)); continue
                seen.add((h,))
                t = (outs[0].get("call") or {}).get("text", "")
                v = t.partition(":")[2].strip()
                al = {N(a) for a in hops[h].get("aliases", [hops[h]["answer"]])} | {N(hops[h]["answer"])}
                c["situation: holder woken"] += 1
                if t.strip().upper().startswith("NONE") or v.upper().startswith("NONE") or not v:
                    k = "NONE"
                elif N(v) in al:
                    k = "right"
                elif N(v) in {N(cd["value"]) for cd in before} | {N(x) for x in outs[0].get("triggers") or []}:
                    k = "echo (board value or trigger)"
                elif any(contains(ev[q], v) for q in hands[s]):
                    k = "own-share other value"
                else:
                    k = "not in own share"
                c["  wrote " + k] += 1
                if k not in ("right", "NONE"):
                    hit = any(a and a in N(t) for a in al)
                    c["   " + k + " | text contains hop answer=" + str(hit)] += 1
                    c["   wordcount>=8 among non-right values"] += len(v.split()) >= 8
                c["  posted " + k] += bool(outs[0].get("posted"))
                if k == "right" and not outs[0].get("posted"): c["   right-not-posted check=" + str(outs[0].get("check"))] += 1
    print("READOUT", ro.split("results/")[-1], json.dumps(dict(sorted(c.items())), indent=1))
