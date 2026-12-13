"""Read-only: direction of chain verification in value-only mode. Gold hops for measurement only."""
import json, collections
from pathlib import Path
from swarm.ours_v4 import contains, value_verified_indices
from swarm.ours_v4_credit import verified_chain
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize

RES = Path("/workspace/arr_swarm/results")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))


def backward(board, evidence, aliases):
    v = {i for i, c in enumerate(board) if qa_normalize(c["value"]) in aliases}
    while True:
        add = {i for i, c in enumerate(board) if i not in v and any(
            board[j]["reader"] != c["reader"] and contains(c["value"], evidence[board[j]["paragraph"]]) for j in v)}
        if not add:
            return v
        v |= add


def label(card, hops):
    for h in hops:
        if hop_fact(dict(card), h):
            return h["position"]
    return "no gold fact"


def run(directory, name):
    c = collections.Counter()
    for p in sorted(directory.glob("musique_*.json")):
        r = json.loads(p.read_text())
        pid = r["problem"]
        item, hops = items[pid], gold[pid]
        task = item.policy_input()
        ev = task.evidence
        hands = task.policy_evidence_indices(r["share_count"])
        shares = ["\n".join(ev[i] for i in h) for h in hands]
        aliases = {qa_normalize(a) for a in item.answers} - {""}
        board = r["waves"][-1]["board"]
        last = {s for s, sh in enumerate(shares) if any(contains(a, sh) for a in aliases)}
        reg = value_verified_indices(board, ev, item.answers)
        terminals = [i for i, cd in enumerate(board) if cd["reader"] in last and qa_normalize(cd["value"]) in aliases]
        chain = verified_chain(board, task.question, terminals, ev)
        bwd = backward(board, ev, aliases)
        c["tasks"] += 1
        c["tasks with alias card"] += bool(terminals)
        c["tasks registered chain nonempty"] += bool(chain)
        c["registered chain length sum"] += len(chain)
        for tag, s in (("registered", reg), ("backward", bwd)):
            for i in s:
                c[f"{tag} verified: {label(board[i], hops)}"] += 1
        # off-chain readers under each chain
        support = {h["paragraph"] for h in hops}
        for tag, cards in (("registered", list(chain)), ("backward", [board[i] for i in bwd])):
            if not cards:
                continue
            spans = [cd[f] for cd in cards for f in ("key", "value")]
            for s, sh in enumerate(shares):
                if s in last or any(contains(x, sh) for x in spans):
                    continue
                c[f"{tag} none-role readers"] += 1
                c[f"{tag} none-role readers holding a gold paragraph"] += bool(support & set(hands[s]))
    print(name, json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))


run(RES / "train_a12_restart/qwen35_9b/O/evaluation_4/ungated", "O4")
run(RES / "smoke_v4pp/qwen35_9b/A1/k16", "U0")
