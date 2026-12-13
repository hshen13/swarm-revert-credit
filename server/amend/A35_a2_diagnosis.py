# -*- coding: utf-8 -*-
"""Read-only CPU diagnosis of amendment 10a stage A2 (saved scores, no model call).

Question: the difference credit D_i = l(B) - l(B without i) was derived under the assumption that the
answerer's probability of the gold final answer is a product of one factor per needed part.  Where does
that assumption break on the saved rollouts?  Prints aggregates only.
"""
from collections import defaultdict
from statistics import mean, median

import numpy as np

from swarm.ours_v3 import problems, read
from swarm.ours_v3_credit import OUT, cluster_correlation, gold_labels, rollout_signals
from swarm.ours_v3_report import matches
from swarm.runtime import ROOT

WIDTH = 16


def per_output(row, item, labels):
    """Same matching rule as ours_v3_credit.oracle, but keeps which hop each posted card carries."""
    slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
    owners = {p: reader for reader, hand in enumerate(slots) for p in hand}
    by_owner = defaultdict(list)
    for hop, (_, p, aliases) in enumerate(labels):
        by_owner[owners[p]].append((hop, aliases))
    out = []
    for write, posted, used in rollout_signals(row):
        card = write["card"]
        hops = {h for h, aliases in by_owner[write["reader"]]
                if posted and matches(aliases, card["answer"] + "\n" + card["quote"])}
        out.append((posted, used, hops))
    return out


def describe(name, values):
    if not values:
        print(f"   {name:<58} n=0")
        return
    v = np.asarray(values)
    print(f"   {name:<58} n={len(v):>3}  mean {v.mean():+6.2f}  median {np.median(v):+6.2f}  "
          f"share>0 {np.mean(v > 0):.2f}  share<0 {np.mean(v < 0):.2f}")


def analyse(base):
    items = problems()
    labels = gold_labels("dev", {item.id for item in items})
    groups = defaultdict(list)
    board_gain = defaultdict(list)
    gaps = defaultdict(list)
    pairs = defaultdict(list)
    for item in items:
        score = read(OUT / base / "stage_a2" / f"{item.id.replace(':', '_')}.json")
        row = read(ROOT / score["source"]["path"])
        hops = labels[item.id]
        last = len(hops) - 1
        outs = per_output(row, item, hops)
        on_board = set().union(*[h for _, _, h in outs]) if outs else set()
        complete = len(on_board) == len(hops)
        last_on = last in on_board
        earlier_on = all(h in on_board for h in range(last))
        d = np.asarray(score["direct"], dtype=float)
        gold = [bool(h) for _, _, h in outs]
        assert len(d) == len(outs)
        for (posted, _, h), value in zip(outs, d):
            if not posted:
                continue
            if not h:
                groups["other posted card (not a gold hop fact)"].append(value)
            elif last in h:
                groups["gold, LAST hop (its span is the final answer)"].append(value)
                groups["gold, last hop | earlier hops all on board" if earlier_on
                       else "gold, last hop | an earlier hop missing"].append(value)
            else:
                groups["gold, EARLIER hop (bridge fact)"].append(value)
                groups["gold, earlier hop | last hop on board" if last_on
                       else "gold, earlier hop | last hop NOT on board"].append(value)
        key = "all hops on board" if complete else "last hop on board, an earlier one missing" if last_on \
            else "last hop not on board"
        board_gain[key].append(score["board_likelihood"] - score["empty_likelihood"])
        gaps[key].append(score["additivity_gap"])
        posted_mask = np.asarray([p for p, _, _ in outs], dtype=float)
        # transforms of D: is the weak alignment a matter of heavy tails, or of structure?
        for name, x in (("posted indicator (C1)", posted_mask),
                        ("D", d),
                        ("D clipped to [-2, 2]", np.clip(d, -2, 2)),
                        ("1[D > 0]", (d > 0).astype(float)),
                        ("1[D > 0.5]", (d > 0.5).astype(float)),
                        ("posted - 1[D < 0]  (posted, minus cards that lower l)", posted_mask - (d < 0))):
            pairs[name].append((x - x.mean(), gold))

    print(f"\n===== {base}, B = {WIDTH}, {len(items)} tasks =====")
    print("1. D of posted cards by what the card carries (nats)")
    for name in ("gold, LAST hop (its span is the final answer)",
                 "gold, last hop | earlier hops all on board",
                 "gold, last hop | an earlier hop missing",
                 "gold, EARLIER hop (bridge fact)",
                 "gold, earlier hop | last hop on board",
                 "gold, earlier hop | last hop NOT on board",
                 "other posted card (not a gold hop fact)"):
        describe(name, groups[name])
    print("2. l(board) - l(empty board) and additivity gap by coverage (nats)")
    for key in ("all hops on board", "last hop on board, an earlier one missing", "last hop not on board"):
        if board_gain[key]:
            print(f"   {key:<44} tasks {len(board_gain[key]):>2}  gain mean {mean(board_gain[key]):+6.2f} "
                  f"median {median(board_gain[key]):+6.2f}  |gap| mean {mean(map(abs, gaps[key])):.2f}")
    print("3. task-centred correlation with the oracle (same routine as the report)")
    for name, pair in pairs.items():
        r = cluster_correlation(pair)
        low, high = r.get("interval", (None, None)) if isinstance(r.get("interval"), (list, tuple)) else (None, None)
        extra = f" [{low:.3f}, {high:.3f}]" if low is not None else ""
        print(f"   {name:<56} r = {r['r']:.3f}{extra}")


for base in ("qwen35_9b", "gemma4_12b"):
    analyse(base)
