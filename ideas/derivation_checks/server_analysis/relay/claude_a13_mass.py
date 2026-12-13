"""Read-only: apply the A13 credit and the A12 credit to saved A12 O training rollouts (I8'' runtime)."""
import json, collections
from pathlib import Path
from swarm.ours_a13_credit import task_evidence as ev13
from swarm.ours_v4_credit import task_evidence as ev12
from swarm.ours_v4_train import train_items

R = Path("/workspace/arr_swarm/results/train_a12_restart/qwen35_9b/O")
for upd in (1, 4):
    d = json.loads((R / f"update_{upd}" / "rollout.json").read_text())
    rows = d["rows"]
    items = {i.id: i for i in train_items(sorted({r["problem"] for r in rows}))}
    out = {}
    for name, fn in (("A12", lambda it, r: ev12(it, r, value_only=True)[:2]), ("A13", ev13)):
        c = collections.Counter()
        for r in rows:
            evidence, targets = fn(items[r["problem"]], r)
            for e in evidence:
                w = "w1" if e.wave == 1 else "w2+"
                c[f"{e.role} {w} outputs"] += 1
                if e.correctness is not None:
                    c[f"{e.role} {w} c=1"] += e.correctness == 1
                    c[f"{e.role} {w} c=0"] += e.correctness == 0
            waves = {id(e.write): e.wave for e in evidence}
            for t in targets:
                c[f"target {t.role} {'w1' if waves.get(id(t.write), 1) == 1 else 'w2+'}"] += 1
                c[f"target {t.role}"] += 1
            c["rows"] += 1
        out[name] = dict(sorted(c.items()))
    print(f"update {upd} ({len(rows)} rows, injected {len(d.get('injected') or [])})")
    print(json.dumps(out, indent=1))
