"""Read-only (CPU). Amendment 24 saved advantages, split by the task group that produced them.

A group is (problem, reader slot) across the update's rollouts of that problem. For wave-1 holder-exact outputs
(the share holds a gold hop and the card is exactly that hop; gold hops are used only to label), report per update:
  n, nonzero, positive, negative, summed credit,
  how many groups are pure (every output of that slot in the group is holder-exact) or mixed,
  and how much of the summed credit comes from pure vs mixed groups.
Under any group-centred rule (r - group mean) / group std, a pure group with a constant reward contributes 0, so the
class sum is a within-group contrast carried by mixed groups.
Usage: python claude_a24_groups.py <arm> [updates...]"""
import json, sys, collections
from math import fsum
from swarm.ours_a19_train import UPDATES, stage_d
from swarm.ours_a23 import TRAIN_GOLD
from swarm.ours_a24 import OUT
from swarm.ours_v4 import VALUE_CARD
from swarm.ours_v4_stage_a import annotations
from swarm.scoring import qa_normalize

arm = sys.argv[1]
base = OUT / arm
ups = [int(u) for u in sys.argv[2:]] or sorted(int(p.name.split("_")[1]) for p in base.glob("update_*")
                                               if (p / "advantages.json").exists())
train_ids = set(t for step in range(1, UPDATES + 1) for t in stage_d.task_ids(step, "F"))
gold = dict(annotations(train_ids, path=TRAIN_GOLD))
held = {}
for item in stage_d.train_items(sorted(train_ids)):
    hands = item.policy_input().policy_evidence_indices(stage_d.WIDTH)
    held[item.id] = [{qa_normalize(a) for hop in gold[item.id] if hop["paragraph"] in hand
                      for a in (hop["answer"], *hop["aliases"])} - {""} for hand in hands]


def label(e):
    al = held[e["problem"]][e["share"]]
    v = VALUE_CARD.fullmatch(e["text"].strip())
    if v is not None and qa_normalize(v["value"]) in al:
        return "exact"
    return "holder-other" if al else "non-holder"


def holder_kind(e):
    """exact / sentence (contains a held alias) / NONE / other, for holder outputs."""
    al = held[e["problem"]][e["share"]]
    v = VALUE_CARD.fullmatch(e["text"].strip())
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


print(f"arm {arm}")
print("upd | exact n nz + - sum | groups pure mixed | sum_pure sum_mixed | holder groups with any exact / all holder groups"
      " | mean exact rate in holder groups")
for u in ups:
    outs = json.load(open(base / f"update_{u}" / "advantages.json"))["outputs"]
    w1 = [e for e in outs if e.get("wave") == 1]
    groups = collections.defaultdict(list)
    for e in w1:
        groups[(e["problem"], e["reader"])].append((label(e), e["advantage"]))
    ex = [a for g in groups.values() for (k, a) in g if k == "exact"]
    pure = mixed = 0
    s_pure, s_mixed = [], []
    holder_groups = any_exact = 0
    rates = []
    for g in groups.values():
        kinds = [k for k, _ in g]
        if any(k != "non-holder" for k in kinds):
            holder_groups += 1
            rates.append(sum(k == "exact" for k in kinds) / len(kinds))
        if "exact" not in kinds:
            continue
        any_exact += 1
        vals = [a for k, a in g if k == "exact"]
        if all(k == "exact" for k in kinds):
            pure += 1
            s_pure += vals
        else:
            mixed += 1
            s_mixed += vals
    # mixed groups split by the partner outputs (the non-exact outputs of the same holder slot in the same task group)
    partner = collections.defaultdict(lambda: [0, []])
    raw = collections.defaultdict(list)
    for e in w1:
        raw[(e["problem"], e["reader"])].append(e)
    for key, es in raw.items():
        kinds = [holder_kind(e) if label(e) != "non-holder" else "non-holder" for e in es]
        if "exact" not in kinds or all(k == "exact" for k in kinds):
            continue
        others = {k for k in kinds if k != "exact"}
        tag = "+".join(sorted(others))
        partner[tag][0] += 1
        partner[tag][1] += [e["advantage"] for e, k in zip(es, kinds) if k == "exact"]
    nz = [a for a in ex if a != 0]
    ptxt = "; ".join(f"vs {t}: {c} groups, exact sum {fsum(v):+.3f}" for t, (c, v) in sorted(partner.items()))
    print(f"{u} | {len(ex)} {len(nz)} {sum(a > 0 for a in ex)} {sum(a < 0 for a in ex)} {fsum(ex):+.4f} | "
          f"{any_exact} {pure} {mixed} | {fsum(s_pure):+.4f} {fsum(s_mixed):+.4f} | {any_exact}/{holder_groups} | "
          f"{(sum(rates) / len(rates)) if rates else float('nan'):.3f}")
    print("   ", ptxt)
    sizes = collections.Counter(len(g) for g in groups.values())
    if u == ups[0]:
        print("  group sizes (outputs per (problem, slot)):", dict(sorted(sizes.items())))
