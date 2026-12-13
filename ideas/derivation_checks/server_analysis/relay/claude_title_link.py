"""Read-only: link by paragraph title vs by paragraph text (gold for measurement only)."""
import json, collections
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems
from swarm.scoring import qa_normalize
RES = Path("/workspace/arr_swarm/results")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
c = collections.Counter()
for item in items.values():
    hops = gold[item.id]; ev = item.policy_input().evidence
    for k in range(len(hops) - 1):
        nxt = ev[hops[k + 1]["paragraph"]]
        c["gold links"] += 1
        c["link in text"] += contains(hops[k]["answer"], nxt)
        c["link in title"] += contains(hops[k]["answer"], nxt.partition("\n")[0])
        c["title in prev answer"] += contains(nxt.partition("\n")[0], hops[k]["answer"])
print(json.dumps(dict(c)))

def backward(board, ev, aliases, where):
    v = {i for i, cd in enumerate(board) if qa_normalize(cd["value"]) in aliases}
    while True:
        add = set()
        for i, cd in enumerate(board):
            if i in v: continue
            for j in v:
                if board[j]["reader"] == cd["reader"]: continue
                para = ev[board[j]["paragraph"]]
                tgt = para.partition("\n")[0] if where == "title" else para
                if contains(cd["value"], tgt): add.add(i); break
        if not add: return v
        v |= add

for name, d in (("O4", RES / "train_a12_restart/qwen35_9b/O/evaluation_4/ungated"), ("U0", RES / "smoke_v4pp/qwen35_9b/A1/k16")):
    c = collections.Counter()
    for p in sorted(d.glob("musique_*.json")):
        r = json.loads(p.read_text()); item = items[r["problem"]]; hops = gold[item.id]
        ev = item.policy_input().evidence
        aliases = {qa_normalize(a) for a in item.answers} - {""}
        board = r["waves"][-1]["board"]
        for where in ("title", "text"):
            for i in backward(board, ev, aliases, where):
                if qa_normalize(board[i]["value"]) in aliases: continue
                lab = next((h["position"] for h in hops if hop_fact(dict(board[i]), h)), "no gold fact")
                c[f"{where}: bridge-credited {lab}"] += 1
        # runtime matching recall: readers matched after wave 1 by title vs text
    print(name, json.dumps(dict(sorted(c.items()))))
