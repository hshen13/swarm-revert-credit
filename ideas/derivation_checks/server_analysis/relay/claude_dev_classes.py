"""Read-only (CPU). Development readouts: wave-1 non-holder NONE rate and woken non-holder output mix (R2, R3 of the
sealed A22 S u8 predictions). Gold hops (dev annotations) label holders only. Usage: label=dir ..."""
import json, sys, collections
from pathlib import Path
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize as N
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
for spec in sys.argv[1:]:
    lab, d = spec.split("=", 1); c = collections.Counter()
    for p in sorted(Path(d).glob("musique_*.json")):
        r = json.loads(p.read_text()); hops = gold[r["problem"]]
        hands = items[r["problem"]].policy_input().policy_evidence_indices(r["share_count"])
        for wv in r["waves"]:
            bvals = {N(x["value"]) for x in (wv.get("board_before") or [])}
            for x in wv["readers"] or []:
                held = any(h["paragraph"] in set(hands[x["share"]]) for h in hops)
                t = x["call"]["text"].strip(); isv = t.upper().startswith("VALUE"); v = N(t.partition(":")[2]) if isv else ""
                trig = {N(q) for q in (x.get("triggers") or [])}
                if wv["wave"] == 1 and not held:
                    c["w1-non " + ("VALUE" if isv and v else "NONE")] += 1
                elif wv["wave"] > 1 and not held:
                    c["woken-non " + ("NONE" if not (isv and v) else "echo" if v in trig | bvals else "VALUE")] += 1
    w1 = c["w1-non VALUE"] + c["w1-non NONE"]; wk = sum(v for k, v in c.items() if k.startswith("woken-non"))
    print(f"{lab:8s} w1-non NONE {c['w1-non NONE']}/{w1}={c['w1-non NONE'] / max(1, w1):.3f} | woken-non echo {c['woken-non echo']}/{wk}={c['woken-non echo'] / max(1, wk):.3f} VALUE {c['woken-non VALUE']} NONE {c['woken-non NONE']}")
