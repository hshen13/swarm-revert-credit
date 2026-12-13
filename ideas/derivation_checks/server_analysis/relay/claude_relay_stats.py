"""Read-only relay statistics (CPU). Gold hops are used for measurement only."""
import json, collections, statistics
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems, train_items, VALUE_PLAN, read
from swarm.scoring import qa_normalize

RES = Path("/workspace/arr_swarm/results")
K = 16
out = {}


def static_stats(items, name):
    gold = dict(annotations({i.id for i in items}))
    c = collections.Counter()
    fan = []
    for item in items:
        hops = gold.get(item.id)
        if not hops:
            c["no annotation"] += 1
            continue
        task = item.policy_input()
        ev = task.evidence
        hands = task.policy_evidence_indices(K)
        shares = ["\n".join(ev[i] for i in h) for h in hands]
        n = len(hops)
        c[f"hops={n}"] += 1
        aliases = {qa_normalize(a) for a in item.answers} - {""}
        c["shares with final alias: %d" % min(3, sum(any(contains(a, s) for a in aliases) for s in shares))] += 1
        first = hops[0]
        title = ev[first["paragraph"]].partition("\n")[0]
        c["first title in question"] += contains(title, task.question)
        c["first key in question"] += contains(first["key"], task.question)
        # how many shares contain a paragraph whose title is in the question
        qshares = sum(any(contains(ev[p].partition("\n")[0], task.question) for p in h) for h in hands)
        fan.append(("qshares", qshares))
        ok_chain = True
        for k in range(n - 1):
            nxt = ev[hops[k + 1]["paragraph"]]
            hit = contains(hops[k]["answer"], nxt)
            c["link k->k+1 contains"] += hit
            c["links"] += 1
            ok_chain &= hit
            m = sum(contains(hops[k]["answer"], s) for s in shares)
            fan.append(("match_shares", m))
            # shares matched other than the true next holder
            nxt_slot = [s for s, h in enumerate(hands) if hops[k + 1]["paragraph"] in h][0]
            fan.append(("spurious_matches", m - int(contains(hops[k]["answer"], shares[nxt_slot]))))
        c["all links contain"] += ok_chain
        c["items"] += 1
    agg = collections.defaultdict(list)
    for k, v in fan:
        agg[k].append(v)
    out[name] = {"counts": dict(c), **{k: {"mean": statistics.mean(v), "median": statistics.median(v),
                                           "max": max(v), "n": len(v)} for k, v in agg.items()}}


def rollout_stats(directory, name, items):
    gold = dict(annotations({i.id for i in items}))
    byid = {i.id: i for i in items}
    c = collections.Counter()
    matched_counts, waves2 = [], []
    for p in sorted(directory.glob("musique_*.json")):
        r = json.loads(p.read_text())
        pid = r["problem"]
        item, hops = byid[pid], gold[pid]
        task = item.policy_input()
        ev = task.evidence
        hands = task.policy_evidence_indices(r["share_count"])
        last = hops[-1]
        last_slot = [s for s, h in enumerate(hands) if last["paragraph"] in h][0]
        board1 = r["waves"][0]["board"]
        aliases = last["aliases"]
        have_last = any(c_["paragraph"] == last["paragraph"] and qa_normalize(c_["value"]) in aliases or
                        qa_normalize(c_["value"]) in aliases for c_ in board1)
        c["tasks"] += 1
        # readers matched after wave 1 under the "new value in my share" rule
        matched = [s for s, h in enumerate(hands)
                   if any(card["reader"] != s and any(contains(card["value"], ev[q]) for q in h) for card in board1)]
        matched_counts.append(len(matched))
        if have_last:
            c["last hop on board after wave 1"] += 1
            continue
        c["missing last hop after wave 1"] += 1
        c["  last holder matched at wave 2"] += last_slot in matched
        if len(hops) >= 2:
            prev = hops[-2]
            prev_on = any(contains(prev["answer"], card["value"]) or contains(card["value"], prev["answer"]) and
                          qa_normalize(card["value"]) for card in board1)
            c["  previous hop value on board"] += bool(prev_on)
            c["  previous hop value on board and last holder matched"] += bool(prev_on) and last_slot in matched
        # what did the last holder write at wave 1
        w1 = [x for x in r["waves"][0]["readers"] if x["share"] == last_slot]
        c["  last holder wave-1 " + (w1[0]["check"] if w1 else "absent")] += 1
        # what happened later
        later = [x for w in r["waves"][1:] for x in w["readers"] if x["share"] == last_slot]
        c["  last holder ran later"] += bool(later)
        c["  waves run"] += len(r["waves"])
    out[name] = {"counts": dict(c), "matched readers after wave 1": {
        "mean": statistics.mean(matched_counts), "median": statistics.median(matched_counts),
        "max": max(matched_counts)}}


dev = problems()
static_stats(dev, "dev50 static")
train_ids = read(VALUE_PLAN)["train"]
static_stats(train_items(train_ids), "train pool static")
rollout_stats(RES / "train_a12_restart/qwen35_9b/O/evaluation_4/ungated", "O4 dev rollouts", dev)
rollout_stats(RES / "smoke_v4pp/qwen35_9b/A1/k16", "U0 dev rollouts", dev)
print(json.dumps(out, indent=1, ensure_ascii=False))
