"""Read-only (CPU). Hidden-channel check for leave-cone-out credit.
Arm E/F evaluator replays re-run later waves greedily on an edited board (a wave-t card removed, or a forced VALUE added).
For every reader called at the same wave in both the factual greedy re-run and the edited re-run, compare its text.
Split by whether the edit changed that reader's trigger set (router channel) or not (only the board text changed:
hidden channel). Also count answerer MORE decisions, multi-trigger calls and duplicate drops in the training rows."""
import json, glob, collections, sys
from swarm.ours_v4 import contains
from swarm.ours_v4_train import train_items
c = collections.Counter()
ex = []
for upd in sys.argv[1:]:
    rows = json.load(open(f"{upd}/rollout.json"))["rows"]
    items = {i.id: i for i in train_items(sorted({r['problem'] for r in rows}))}
    by_ep = {r["episode"]: r for r in rows}
    for f in sorted(glob.glob(f"{upd}/branches/*.json")):
        d = json.load(open(f))
        fact = {(e["episode"], str(e["wave"])): e for e in d["factual_evals"]}
        for e in d["events"]:
            rep = e.get("replay")
            if not rep: continue
            fe = fact.get((e["episode"], str(e["wave"])))
            if fe is None: c["no factual eval"] += 1; continue
            r = by_ep[e["episode"]]; w = int(e["wave"]); rd = int(e["reader"])
            item = items[r["problem"]]; task = item.policy_input(); ev = task.evidence
            hands = task.policy_evidence_indices(r["share_count"])
            wrec = r["waves"][w - 1]
            out = [x for x in wrec["readers"] if x["reader"] == rd]
            if not out: c["event reader missing"] += 1; continue
            out = out[0]
            if e["posted"]:
                edited = (out.get("card") or {}).get("value"); kind = "remove posted card"
            else:
                # forced VALUE text is in the replay's first call for this reader? use the edited wave's forced value if recorded
                t = (e.get("forced") or {}).get("text", ""); edited = t.partition(":")[2].strip() if t.strip().upper().startswith("VALUE") else None
                kind = "add forced card"
            if not edited: c[kind + ": edited value unknown"] += 1; continue
            fr = {x["action"]: x["text"] for x in fe["calls"] if ":reader:" in x["action"]}
            rr = {x["action"]: x["text"] for x in rep["calls"] if ":reader:" in x["action"]}
            nxt = f"wave:{w + 1}:"
            for a in set(fr) & set(rr):
                if not a.startswith(nxt): continue   # only the wave right after the edit: the board differs by exactly one card
                slot = int(a.rsplit(":", 1)[1])
                trig = any(contains(edited, ev[p]) for p in hands[slot])
                key = f"{kind} | next-wave reader {'IS' if trig else 'NOT'} triggered by edited card"
                same = fr[a].strip() == rr[a].strip()
                c[key + " | n"] += 1; c[key + " | text changed"] += (not same)
                if not same and not trig and len(ex) < 6: ex.append((fr[a][:80], rr[a][:80]))
            c[kind + " | next-wave readers only in factual"] += len([a for a in set(fr) - set(rr) if a.startswith(nxt)])
            c[kind + " | next-wave readers only in edited"] += len([a for a in set(rr) - set(fr) if a.startswith(nxt)])
    for r in rows:
        for wv in r["waves"]:
            a = wv.get("answerer")
            if a: c["answerer calls"] += 1; c["answerer MORE"] += a["text"].strip() == "MORE"
            for x in wv["readers"]:
                if wv["wave"] >= 2:
                    c["woken reader calls"] += 1; c["woken calls with >=2 triggers"] += len(x.get("triggers") or []) >= 2
                c["check=" + str(x.get("check"))] += 1
print(json.dumps(dict(sorted(c.items())), indent=1))
for a, b in ex: print("EX factual:", repr(a), "| edited:", repr(b))
