# -*- coding: utf-8 -*-
"""Read-only CPU measurement for the relay chapters, part 2.  Aggregates only; hop labels are used only to score.

 A29  agreement at the level of reader cards: the four rollouts of one training task give the same reader the same
      first-wave observation four times.  For each posted first-wave card: in how many of the four rollouts did this
      reader post a card with the same answer span, against whether the card carries a needed fact.
"""
from collections import defaultdict

from swarm.ours_v3 import read
from swarm.ours_v3_credit import OUT as CREDIT, gold_labels
from swarm.ours_v3_report import matches
from swarm.scoring import qa_normalize
from swarm.tasks import load_problems


def frac(hits, total):
    return f"{hits}/{total} ({hits / total:.2f})" if total else "0/0"


def main():
    rows = read(CREDIT / "qwen35_9b" / "C1" / "update_1" / "rollout.json")["rows"]
    ids = {row["problem"] for row in rows}
    items = {p.id: p for p in load_problems("musique", "train") if p.id in ids}
    labels = gold_labels("train", ids)
    groups = defaultdict(list)  # (task, reader) -> one entry per rollout: (posted, answer, carries)
    for row in rows:
        item = items[row["problem"]]
        hops = labels[row["problem"]]
        slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
        owner = {p: reader for reader, hand in enumerate(slots) for p in hand}
        for w in row["waves"][0]["readers"]:
            posted = w["check"] == "posted"
            answer = qa_normalize(w["card"]["answer"]) if posted else None
            text = (w["card"]["answer"] + "\n" + w["card"]["quote"]) if posted else ""
            carries = posted and any(owner.get(p) == w["reader"] and matches(a, text) for _, p, a in hops)
            groups[row["problem"], w["reader"]].append((posted, answer, carries))
    bins = defaultdict(lambda: [0, 0])
    holders = defaultdict(lambda: [0, 0])
    for (task, reader), outs in groups.items():
        hold = any(c for _, _, c in outs)
        for posted, answer, carries in outs:
            if not posted:
                continue
            k = sum(1 for p2, a2, _ in outs if p2 and a2 == answer)
            bins[k][0] += 1
            bins[k][1] += carries
    n = sum(b[0] for b in bins.values())
    base = sum(b[1] for b in bins.values()) / n
    between = sum(b[0] * (b[1] / b[0] - base) ** 2 for b in bins.values()) / n
    print(f"   qwen35_9b B=16, training rollouts: {len(groups)} (task, reader) pairs with {len(next(iter(groups.values())))} rollouts each; "
          f"posted first-wave cards {n}, of which carry a needed fact {frac(sum(b[1] for b in bins.values()), n)}")
    for k in sorted(bins):
        print(f"        same answer span from this reader in {k} of 4 rollouts: cards {bins[k][0]:>4}, carry a needed fact {frac(bins[k][1], bins[k][0])}")
    print(f"        share of the variance of 'carries a needed fact' explained by this count: {between / (base * (1 - base)):.3f}")


if __name__ == "__main__":
    print("A29  agreement at the level of reader cards")
    main()
