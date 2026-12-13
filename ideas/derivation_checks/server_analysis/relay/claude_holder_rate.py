"""Read-only (CPU). Per training update, the wave-1 holder-exact rate in factual rollouts.

A wave-1 reader is a holder when its share contains a gold hop of the training item (gold hops label only, from
data/raw/musique_train.jsonl). Holder-exact = it writes exactly one of its held hops as a VALUE card.
Reports: holder outputs, exact rate, and NONE / sentence / other rates among holder outputs; plus the share of tasks
whose four rollouts all have the same EM (these tasks carry no signal under any group-centred credit).
Works on any results/train_a2x/qwen35_9b/<arm> folder with update_*/rollout.json.
Usage: python claude_holder_rate.py <arm folder> [...]"""
import json, sys, collections
from pathlib import Path
from swarm.ours_a19_train import UPDATES, stage_d
from swarm.ours_a23 import TRAIN_GOLD
from swarm.ours_v4 import VALUE_CARD
from swarm.ours_v4_stage_a import annotations
from swarm.scoring import qa_normalize

train_ids = set(t for step in range(1, UPDATES + 1) for t in stage_d.task_ids(step, "F"))
gold = dict(annotations(train_ids, path=TRAIN_GOLD))
held = {}
for item in stage_d.train_items(sorted(train_ids)):
    hands = item.policy_input().policy_evidence_indices(stage_d.WIDTH)
    held[item.id] = [{qa_normalize(a) for hop in gold[item.id] if hop["paragraph"] in hand
                      for a in (hop["answer"], *hop["aliases"])} - {""} for hand in hands]


def kind(text, al):
    v = VALUE_CARD.fullmatch(text.strip())
    if v is None:
        return "NONE"
    val = qa_normalize(v["value"])
    if not val or val == "none":
        return "NONE"
    if val in al:
        return "exact"
    if any(a and a in val for a in al):
        return "sentence"
    return "other"


for folder in sys.argv[1:]:
    base = Path(folder)
    print(base)
    for u in range(1, UPDATES + 1):
        p = base / f"update_{u}" / "rollout.json"
        if not p.exists():
            continue
        rows = json.load(open(p))["rows"]
        c = collections.Counter()
        byp = collections.defaultdict(list)
        for r in rows:
            byp[r["problem"]].append(r["em"])
            if r["problem"] not in held:
                c["unlabelled"] += 1
                continue
            for x in r["waves"][0]["readers"]:
                al = held[r["problem"]][x["share"]]
                if not al:
                    continue
                c[kind(x["call"]["text"], al)] += 1
        n = sum(c[k] for k in ("exact", "sentence", "other", "NONE"))
        const = sum(len(set(v)) == 1 for v in byp.values())
        print(f"  u{u}: holder outputs {n}  exact {c['exact']/n:.3f}  sentence {c['sentence']/n:.3f}  other {c['other']/n:.3f}"
              f"  NONE {c['NONE']/n:.3f}  | tasks with constant EM {const}/{len(byp)}  EM {sum(r['em'] for r in rows):.0f}/{len(rows)}"
              + (f"  unlabelled rows {c['unlabelled']}" if c['unlabelled'] else ""))
