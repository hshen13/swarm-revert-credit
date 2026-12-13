"""Read-only (CPU): the credit arm O actually gave in stage D1 updates 1-4, split by role, by NONE versus a value,
and by whether the reader holds a supporting paragraph (MuSiQue supporting set; measurement only).
Undetermined outputs are valued by the critic fitted before update 1 (critic_0), as o_evidence does for steps 1-4.
Also: injected boards per update, and the injection probe of the D1 O / OA evaluations."""
import json, collections, statistics as st
from pathlib import Path
from swarm.ours_a13_credit import task_evidence
from swarm.ours_v3_credit import predict
from swarm.ours_v4_credit import runtime_features
from swarm.ours_v4_train import train_items

BASE = Path("/workspace/arr_swarm/results/train_a13/qwen35_9b")
critic = json.loads((BASE / "O" / "critic_0.json").read_text())["model"]
print("critic_0", critic)
for u in (1, 2, 3, 4):
    ro = json.loads((BASE / "O" / f"update_{u}" / "rollout.json").read_text())
    rows = ro["rows"]
    items = {i.id: i for i in train_items(list(dict.fromkeys(r["problem"] for r in rows)))}
    vals = collections.defaultdict(list)
    for r in rows:
        item = items[r["problem"]]
        task = item.policy_input()
        hands = task.policy_evidence_indices(r["share_count"])
        sup_slots = {s for s, h in enumerate(hands) if set(h) & set(task.supporting)}
        evidence, _ = task_evidence(item, r)
        for e in evidence:
            if not e.write["call"]["completion_ids"]:
                continue
            c = e.correctness
            filled = c is None
            if filled:
                c = float(predict(critic, [runtime_features(e.wave, e.write)])[0])
            kind = "NONE" if e.write["check"] == "none" else "value"
            w = "w1" if e.wave == 1 else "w2+"
            sup = "supporting" if e.write["reader"] in sup_slots else "other"
            vals[(e.role, w, sup, kind, "critic" if filled else "label")].append(c)
    print(f"update {u}: injected boards {len(ro.get('injected') or [])} of chosen {len(ro.get('injection_chosen') or [])}")
    for k in sorted(vals):
        v = vals[k]
        print(f"   {'/'.join(k):48s} n {len(v):4d}  mean c {st.mean(v):.3f}  mass {sum(v):6.1f}")

for arm in ("O", "OA"):
    p = BASE / arm / "evaluation_4" / "injection_probe" / "summary.json"
    if p.is_file():
        d = json.loads(p.read_text())
        print(arm, "injection probe:", json.dumps({k: v for k, v in d.items() if k not in ("inputs", "inference_stack")})[:1500])
