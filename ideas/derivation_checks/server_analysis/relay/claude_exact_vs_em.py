"""Read-only (CPU). Does a wave-1 holder writing its hop exactly co-occur with a correct team answer?
Per update: holder-exact rate in EM=1 rollouts vs EM=0 rollouts, and the number of holder outputs in EM=1 rollouts.
Used to derive the expected sign of selected-vs-alternative credit (AT-GRPO with reader-local terms masked:
reward = EM for the selected output, 0 for its alternatives, GRPO-normalised per decision).
Usage: python claude_exact_vs_em.py <arm folder> [...]"""
import json, sys, collections
from pathlib import Path
from math import sqrt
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


def exact(text, al):
    v = VALUE_CARD.fullmatch(text.strip())
    return v is not None and qa_normalize(v["value"]) in al


for folder in sys.argv[1:]:
    print(folder)
    tot = collections.Counter()
    for u in range(1, UPDATES + 1):
        p = Path(folder) / f"update_{u}" / "rollout.json"
        if not p.exists():
            continue
        c = collections.Counter()
        for r in json.load(open(p))["rows"]:
            e = int(r["em"])
            for x in r["waves"][0]["readers"]:
                al = held[r["problem"]][x["share"]]
                if al:
                    c[(e, "n")] += 1
                    c[(e, "x")] += exact(x["call"]["text"], al)
        tot.update(c)
        p1 = c[(1, "x")] / max(1, c[(1, "n")]); p0 = c[(0, "x")] / max(1, c[(0, "n")])
        print(f"  u{u}: P(exact | EM=1) {p1:.3f} (n={c[(1, 'n')]})  P(exact | EM=0) {p0:.3f} (n={c[(0, 'n')]})  diff {p1 - p0:+.3f}")
    p1 = tot[(1, "x")] / tot[(1, "n")]; p0 = tot[(0, "x")] / tot[(0, "n")]
    print(f"  pooled: {p1:.3f} vs {p0:.3f}  diff {p1 - p0:+.3f}")
