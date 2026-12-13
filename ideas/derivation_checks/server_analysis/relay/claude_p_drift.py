"""Read-only (CPU): arm P (Amendment 15) training rollouts, updates 1-8.
For wave-1 reader outputs, split by whether the reader holds a MuSiQue supporting paragraph (measurement only):
NONE rate, role, and the fixed label each output received (undetermined outputs carry no credit under C1).
Question: do supporting holders get any direct gradient, and does their NONE rate follow the none-role mass?"""
import json, collections
from pathlib import Path
from swarm.ours_a13_credit import task_evidence
from swarm.ours_v4_train import train_items

BASE = Path("/workspace/arr_swarm/results/train_a15/qwen35_9b/P")
for u in range(1, 9):
    rows = json.loads((BASE / f"update_{u}" / "rollout.json").read_text())["rows"]
    items = {i.id: i for i in train_items(list(dict.fromkeys(r["problem"] for r in rows)))}
    cnt = collections.Counter()
    for r in rows:
        item = items[r["problem"]]
        task = item.policy_input()
        hands = task.policy_evidence_indices(r["share_count"])
        sup = {s for s, h in enumerate(hands) if set(h) & set(task.supporting)}
        evidence, _ = task_evidence(item, r, triggered_relay=True)
        for e in evidence:
            if not e.write["call"]["completion_ids"]:
                continue
            w = "w1" if e.wave == 1 else "w2+"
            s = "sup" if e.write["reader"] in sup else "oth"
            kind = "NONE" if e.write["check"] == "none" else "value"
            cnt[(w, s, kind)] += 1
            if e.correctness is None:
                lab = "dropped"
            else:
                lab = f"{e.role}:c={e.correctness:.0f}" if e.correctness in (0, 1) else f"{e.role}:c={e.correctness:.2f}"
            cnt[(w, s, kind, lab)] += 1
    print(f"update {u}: rollouts {len(rows)}")
    for w in ("w1", "w2+"):
        for s in ("sup", "oth"):
            n_none, n_val = cnt[(w, s, "NONE")], cnt[(w, s, "value")]
            tot = n_none + n_val
            if not tot:
                continue
            print(f"   {w:3s} {s}: outputs {tot:4d}  NONE {n_none:4d} ({n_none / tot:.2f})")
            for kind in ("NONE", "value"):
                labs = {k[3]: v for k, v in cnt.items() if len(k) == 4 and k[:3] == (w, s, kind)}
                print(f"        {kind:5s} " + "  ".join(f"{k} {v}" for k, v in sorted(labs.items(), key=lambda kv: -kv[1])))
