"""Read-only (CPU): where the I8''' relay breaks in stage D0. Gold hops are used for measurement only."""
import json, collections
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize

RES = Path("/workspace/arr_swarm/results/train_a13/qwen35_9b/D0")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))


def text_of(x):
    return (x.get("call") or {}).get("text", "")


for arm in "abc":
    c = collections.Counter()
    fails = []
    for p in sorted((RES / arm).glob("musique_*.json")):
        r = json.loads(p.read_text())
        pid = r["problem"]
        item, hops = items[pid], gold[pid]
        last = hops[-1]
        task = item.policy_input()
        ev = task.evidence
        hands = task.policy_evidence_indices(r["share_count"])
        slot = {q: s for s, h in enumerate(hands) for q in h}
        lslot = slot[last["paragraph"]]
        W = r["waves"]
        boards = [w["board"] for w in W]
        final = max(boards, key=len)
        c["tasks"] += 1
        c["hops=%d" % len(hops)] += 1
        have1 = any(hop_fact(dict(cd), last) for cd in W[0]["board"])
        haveF = any(hop_fact(dict(cd), last) for cd in final)
        stop_wave = W[-1]["wave"]
        if have1:
            c["A last on board after wave 1"] += 1
        else:
            c["B missing after wave 1"] += 1
            c["B filled by end"] += haveF
            prev = hops[-2]
            prev_cards = [cd for cd in W[0]["board"] if hop_fact(dict(cd), prev)]
            c["B prev hop on board after wave 1"] += bool(prev_cards)
            prev_other = [cd for cd in prev_cards if cd["share"] != lslot]
            c["B prev hop on board, posted by another reader"] += bool(prev_other)
            share_text = "\n".join(ev[q] for q in hands[lslot])
            c["B holder share contains a wave-1 VALUE of another reader"] += any(
                cd["share"] != lslot and contains(cd["value"], share_text) for cd in W[0]["board"])
            c["B holder share contains prev-hop value (gold)"] += contains(prev["answer"], share_text)
            if len(W) > 1:
                w2 = [x for x in W[1]["readers"] if x["share"] == lslot]
                if w2:
                    c["B holder ran at wave 2"] += 1
                    t = text_of(w2[0])
                    post = w2[0].get("posted")
                    val = t.partition(":")[2].strip()
                    al = {qa_normalize(a) for a in last["aliases"]}
                    if t.startswith("NONE"):
                        c["B   wave-2 holder wrote NONE"] += 1
                    elif qa_normalize(val) in al:
                        c["B   wave-2 holder wrote alias"] += 1
                        c["B   ... and posted"] += bool(post)
                    else:
                        c["B   wave-2 holder wrote other value"] += 1
                        fails.append(("holder-other", pid, t[:80], last["answer"]))
                else:
                    c["B holder not in wave-2 frontier"] += 1
                    if prev_other:
                        c["B   ... although prev hop posted by another reader"] += 1
                        fails.append(("not-frontier", pid, [cd["value"] for cd in prev_other][:2],
                                      [ev[q].partition("\n")[0] for q in hands[lslot]]))
            else:
                c["B episode ended after wave 1"] += 1
        c["stop wave %d" % stop_wave] += 1
        a = W[-1]["answerer"]
        ans = text_of({"call": a}) if a else ""
        if haveF and not r["em"]:
            c["Q last on final board but EM 0"] += 1
            c["Q   F1>0"] += r["f1"] > 0
            vals = {qa_normalize(cd["value"]) for cd in final}
            c["Q   answer equals another card value"] += qa_normalize(r["answer"]) in vals
            fails.append(("qL-miss", pid, r["answer"], last["answer"], len(final), round(r["f1"], 2)))
        if haveF and r["em"]:
            c["Q last on final board and EM 1"] += 1
    print("ARM", arm, json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))
    for f in fails:
        print("  ", f)
