"""Read-only (CPU): stage D0 arm (b). (1) what the wave-2 last-hop holder wrote when wrong;
(2) where the frozen answerer goes wrong with the last hop on the board; (3) whether the chain
order on the board (machine-only: card j follows card i when j's paragraph contains VALUE_i and
j is another reader's card; roots are cards whose paragraph title is in the question) ends at the
answer card. Gold hops are used for measurement only."""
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
N = qa_normalize


def chain_terminals(cards, ev, question):
    n = len(cards)
    par = [ev[cd["paragraph"]] for cd in cards]
    edge = [[j for j in range(n) if j != i and cards[j]["share"] != cards[i]["share"]
             and contains(cards[i]["value"], par[j]) and N(cards[j]["value"]) != N(cards[i]["value"])]
            for i in range(n)]
    roots = [i for i in range(n) if contains(par[i].partition("\n")[0], question)]
    depth = {i: 0 for i in roots}
    frontier = list(roots)
    while frontier:
        nxt = []
        for i in frontier:
            for j in edge[i]:
                if j not in depth:
                    depth[j] = depth[i] + 1
                    nxt.append(j)
        frontier = nxt
    if not depth:
        return roots, [], 0
    d = max(depth.values())
    return roots, [i for i, v in depth.items() if v == d], d


for arm in "abc":
    c = collections.Counter()
    for p in sorted((RES / arm).glob("musique_*.json")):
        r = json.loads(p.read_text())
        pid = r["problem"]
        item, hops = items[pid], gold[pid]
        last = hops[-1]
        al = {N(a) for a in last["aliases"]}
        earlier = {N(h["answer"]) for h in hops[:-1]}
        task = item.policy_input()
        ev = task.evidence
        W = r["waves"]
        final = max((w["board"] for w in W), key=len)
        board_vals = lambda w: {N(cd["value"]) for cd in w["board_before"]}
        # (1) wrong wave-2 holder outputs
        hands = task.policy_evidence_indices(r["share_count"])
        lslot = [s for s, h in enumerate(hands) if last["paragraph"] in h][0]
        have1 = any(hop_fact(dict(cd), last) for cd in W[0]["board"])
        if not have1 and len(W) > 1:
            for x in W[1]["readers"]:
                if x["share"] != lslot:
                    continue
                t = (x.get("call") or {}).get("text", "")
                v = N(t.partition(":")[2].strip())
                if t.startswith("NONE") or v in al:
                    continue
                c["1 holder wrong at wave 2"] += 1
                c["1   copies a value already on the board"] += v in board_vals(W[1])
                c["1   equals an earlier-hop answer"] += v in earlier
        # (2) answerer with last hop on board
        haveF = any(hop_fact(dict(cd), last) for cd in final)
        a = N(r["answer"] or "")
        roots, term, d = chain_terminals(final, ev, task.question)
        term_alias = any(N(final[i]["value"]) in al for i in term)
        if haveF:
            c["2 last on board"] += 1
            c["2   EM"] += r["em"]
            if not r["em"]:
                c["2   miss: answer = earlier-hop answer"] += a in earlier
                c["2   miss: answer = another card value"] += a in {N(cd["value"]) for cd in final} and a not in earlier
                c["2   miss: answer not a card value"] += a not in {N(cd["value"]) for cd in final}
            c["3   deepest chain card is an alias"] += term_alias
            c["3   deepest chain card unique and alias"] += term_alias and len(term) == 1
            c["3   EM 1 and deepest chain card not alias"] += bool(r["em"]) and not term_alias
            c["3   EM 0 and deepest chain card alias"] += (not r["em"]) and term_alias
        c["3 tasks with a root card"] += bool(roots)
        c["3 cards on final board"] += len(final)
        c["tasks"] += 1
    print("ARM", arm, json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))
