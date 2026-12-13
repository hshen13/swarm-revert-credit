"""Read-only (CPU). Gold hops only to score. Relay situations (hop h>=2 holder, hop h-1 on the board before wave w,
hop h not yet on it) where the holder is NOT called at wave w: split by cause.
  stop       : wave w is the answering wave and no readers ran (answerer said ANSWER, or final)
               - and of those, would the frontier at w have included the holder (relay was ready)?
  stale      : readers ran at w, the hop h-1 card was posted before wave w-1 (router only looks at wave w-1)
  no-match   : readers ran at w, hop h-1 card from wave w-1, but its value is not a substring of the holder's share
Also: answerer decisions at the first ask (wave 3) and EM of runs with a ready-but-stopped relay."""
import json, collections, sys
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.ours_a13_relay import frontier

items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
tot = collections.Counter()
for ro in sys.argv[1:]:
    c = collections.Counter(); seen_pid = set()
    for p in sorted(Path(ro).glob("musique_*.json")):
        r = json.loads(p.read_text()); pid = r["problem"]
        if pid in seen_pid: continue
        seen_pid.add(pid)
        item, hops = items[pid], gold[pid]
        task = item.policy_input(); ev = task.evidence
        hands = task.policy_evidence_indices(r["share_count"])
        slot = {q: s for s, h in enumerate(hands) for q in h}
        W = r["waves"]; seen = set(); ready_stop = False
        for w in range(1, len(W)):
            before = W[w].get("board_before") or W[w - 1]["board"]
            for h in range(1, len(hops)):
                if h in seen: continue
                prev = [cd for cd in before if hop_fact(dict(cd), hops[h - 1])]
                if not prev or any(hop_fact(dict(cd), hops[h]) for cd in before): continue
                s = slot[hops[h]["paragraph"]]
                called = [x["reader"] for x in (W[w]["readers"] or [])]
                seen.add(h)
                if s in called: c["woken"] += 1; continue
                if not called:
                    ready = s in frontier(ev, hands, before, W[w]["wave"])
                    c["not woken: run stopped at this wave"] += 1
                    c["  stopped, holder WOULD be in the frontier"] += ready
                    ready_stop |= ready
                    a = W[w].get("answerer") or {}
                    c["  stopped by answerer ANSWER" if not W[w].get("final_answerer") else "  stopped: final (no frontier / max waves)"] += 1
                elif all(cd["wave"] < W[w]["wave"] - 1 for cd in prev):
                    c["not woken: previous-hop card older than wave-1 (stale)"] += 1
                else:
                    c["not woken: previous-hop value not a substring of holder share"] += 1
        c["tasks"] += 1; c["tasks with a ready relay cut by the stop"] += ready_stop
        c["EM on tasks with a ready relay cut by the stop"] += ready_stop and bool(r["em"])
        for wv in W:
            a = wv.get("answerer")
            if a and not wv.get("final_answerer"): c["non-final asks"] += 1; c["non-final asks MORE"] += a["text"].strip() == "MORE"
    print(ro.split("results/")[-1], json.dumps(dict(sorted(c.items()))))
    tot.update(c)
print("POOLED", json.dumps(dict(sorted(tot.items())), indent=1))
