# -*- coding: utf-8 -*-
"""Read-only CPU measurements for DERIVATION_v9, part 2.  No model call, aggregates only.

 A9   output lengths in wave 1 (what sets the wave time) on the development rollouts, B = 16
 A10  groups: the 32 training tasks of update 1, 4 rollouts each in cell C1 and 4 in cell C0 (both sampled
      from the untrained adapter): dependence between rollouts of one task, pooled coverage of hop facts,
      answer-anchored verification on the pooled board
 A11  what the check did to owner outputs that contained the fact
 A12  the same pooling across widths on the development items (different share partitions)
"""
import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean, median

import numpy as np

from swarm.ours_v3 import OUT as SMOKE, problems, read
from swarm.ours_v3_credit import OUT as CREDIT, gold_labels
from swarm.ours_v3_report import matches
from swarm.scoring import qa_normalize
from swarm.tasks import load_problems

CELLS = {"qwen35_9b": (2, 4, 8, 16), "gemma4_12b": (4, 16)}


def frac(hits, total):
    return f"{hits}/{total} ({hits / total:.2f})" if total else "0/0"


def digest(row, item, hops):
    slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
    owners = {p: reader for reader, hand in enumerate(slots) for p in hand}
    owner_of = [owners[p] for _, p, _ in hops]
    outputs = []
    for wave in row["waves"]:
        for write in wave["readers"]:
            if not write["used"]:
                continue
            posted = write["check"] == "posted"
            card = write["card"]
            text = (card["answer"] + "\n" + card["quote"]) if posted else ""
            mine = [h for h in range(len(hops)) if owner_of[h] == write["reader"]]
            outputs.append({"wave": wave["wave"], "reader": write["reader"], "posted": posted, "check": write["check"],
                            "mine": mine, "wrote": {h for h in mine if matches(hops[h][2], write["call"]["text"])},
                            "carried": {h for h in mine if posted and matches(hops[h][2], text)},
                            "card": card if posted else None, "tokens": write["call"]["completion_tokens"]})
    return outputs


def a9(base):
    items = problems()
    labels = gold_labels("dev", {item.id for item in items})
    wave_max, by_check = [], defaultdict(list)
    for item in items:
        row = read(SMOKE / base / "b16" / f"{item.id.replace(':', '_')}.json")
        outs = [o for o in digest(row, item, labels[item.id]) if o["wave"] == 1]
        wave_max.append(max(o["tokens"] for o in outs))
        for o in outs:
            by_check[o["check"]].append(o["tokens"])
    print(f"   {base}: longest output in wave 1, median {median(wave_max)}, share of waves that hit 60+ tokens {np.mean(np.asarray(wave_max) >= 60):.2f}")
    for check, tokens in sorted(by_check.items()):
        t = np.asarray(tokens)
        print(f"        {check:<22} n={len(t):>4}  tokens median {np.median(t):>4.0f}  p90 {np.percentile(t, 90):>4.0f}  share 60+ {np.mean(t >= 60):.2f}")
    flat = np.asarray([x for v in by_check.values() for x in v])
    pred = sum(1 - np.mean(flat <= l) ** 16 for l in range(0, 64))
    print(f"        expected longest of 16 independent draws from the pooled length distribution: {pred:.1f} tokens; measured mean {mean(wave_max):.1f}")


def a11(base):
    items = problems()
    labels = gold_labels("dev", {item.id for item in items})
    lost = Counter()
    wrote = posted = 0
    for width in CELLS[base]:
        for item in items:
            row = read(SMOKE / base / f"b{width}" / f"{item.id.replace(':', '_')}.json")
            for o in digest(row, item, labels[item.id]):
                if o["wrote"]:
                    wrote += 1
                    if o["carried"]:
                        posted += 1
                    else:
                        lost[o["check"]] += 1
    print(f"   {base}, all widths: owner outputs that contain their gold fact {wrote}; posted with it {frac(posted, wrote)}; "
          f"the rest by check result: {dict(lost.most_common())}")


def pooled_verification(group_outputs, gold):
    """Union board of several rollouts of one task; answer-anchored backward chaining by span-in-quote."""
    cards = [(g, o) for g, outs in enumerate(group_outputs) for o in outs if o["posted"]]
    depth = {}
    for i, (_, o) in enumerate(cards):
        if matches(gold, o["card"]["answer"]):
            depth[i] = 0
    changed = True
    while changed:
        changed = False
        for i, (_, o) in enumerate(cards):
            if i in depth:
                continue
            span = qa_normalize(o["card"]["answer"])
            if len(span) < 2:
                continue
            for j, d in list(depth.items()):
                other = cards[j][1]
                if other["reader"] != o["reader"] and f" {span} " in f" {qa_normalize(other['card']['quote'])} ":
                    depth[i] = d + 1
                    changed = True
                    break
    return cards, depth


def a10(base):
    rows = []
    for cell in ("C1", "C0"):
        path = CREDIT / base / cell / "update_1" / "rollout.json"
        if path.is_file():
            for row in read(path)["rows"]:
                rows.append((cell, row))
    if not rows:
        print(f"   {base}: no training rollouts saved")
        return
    ids = {row["problem"] for _, row in rows}
    items = {p.id: p for p in load_problems("musique", "train") if p.id in ids}
    labels = gold_labels("train", ids)
    by_task = defaultdict(list)
    for cell, row in rows:
        item = items[row["problem"]]
        by_task[row["problem"]].append((cell, row["replicate"], digest(row, item, labels[row["problem"]]), int(row["em"])))
    sizes = Counter(len(v) for v in by_task.values())
    print(f"   {base}: {len(by_task)} training tasks, rollouts per task {dict(sizes)}, hops {dict(Counter(len(labels[t]) for t in by_task))}")

    def on(outs, h, field="carried"):
        return int(any(h in o[field] for o in outs))

    # per-rollout rates and dependence between rollouts of one task
    for name, pick in (("last hop", lambda hops: [len(hops) - 1]), ("earlier hops", lambda hops: list(range(len(hops) - 1)))):
        per, groups = [], []
        for task, group in by_task.items():
            for h in pick(labels[task]):
                x = [on(outs, h) for _, _, outs, _ in group]
                per.extend(x)
                groups.append(x)
        p = mean(per)
        counts = Counter(sum(x) for x in groups)
        n = len(groups[0])
        between = np.var([mean(x) for x in groups])
        icc = (between - p * (1 - p) / n) / (p * (1 - p) * (1 - 1 / n)) if 0 < p < 1 else float("nan")
        print(f"        {name:<12} posted per rollout {p:.3f};  rollouts (of {n}) that post it, per task-hop: {dict(sorted(counts.items()))};  "
              f"intraclass correlation {icc:.2f}")
        for G in (1, 2, 4, 8):
            if G > n:
                continue
            pooled = [np.mean([int(any(x[i] for i in idx)) for idx in combinations(range(n), G)]) for x in groups]
            print(f"             pooled over G={G}: at least one rollout posts it {mean(pooled):.3f};  independence would give {1 - (1 - p) ** G:.3f}")

    # all hops: per rollout against the pooled board
    n = min(len(v) for v in by_task.values())
    for G in (1, 2, 4, 8):
        if G > n:
            continue
        complete, anchor = [], []
        for task, group in by_task.items():
            H = len(labels[task])
            vals, anch = [], []
            for idx in combinations(range(n), G):
                vals.append(int(all(any(on(group[i][2], h) for i in idx) for h in range(H))))
                anch.append(int(any(on(group[i][2], H - 1) for i in idx)))
            complete.append(mean(vals))
            anchor.append(mean(anch))
        print(f"        G={G}: every hop fact present somewhere in the pooled board {mean(complete):.3f};  last-hop fact present {mean(anchor):.3f}")
    print(f"        EM per rollout {mean(em for g in by_task.values() for _, _, _, em in g):.3f};  tasks with at least one correct rollout {frac(sum(any(em for _, _, _, em in g) for g in by_task.values()), len(by_task))}")

    # determinism of one reader on one task across rollouts (wave 1)
    same = total = 0
    distinct = []
    for task, group in by_task.items():
        per_reader = defaultdict(list)
        for _, _, outs, _ in group:
            for o in outs:
                if o["wave"] == 1:
                    per_reader[o["reader"]].append((o["check"], qa_normalize(o["card"]["answer"]) if o["posted"] else ""))
        for reader, xs in per_reader.items():
            total += 1
            same += len(set(xs)) == 1
            distinct.append(len(set(xs)))
    print(f"        wave-1 output of one reader on one task: identical check result and span in all rollouts {frac(same, total)};  distinct results mean {mean(distinct):.2f} of {n}")

    # answer-anchored verification, single rollout against the pooled board
    for G in (1, n):
        tab = defaultdict(Counter)
        for task, group in by_task.items():
            item, hops = items[task], labels[task]
            gold = {a for a in map(qa_normalize, item.answers) if a}
            sets = [list(range(len(group)))] if G == n else [[i] for i in range(len(group))]
            for idx in sets:
                cards, depth = pooled_verification([group[i][2] for i in idx], gold)
                last = len(hops) - 1
                for i, (_, o) in enumerate(cards):
                    kind = "gold last hop" if last in o["carried"] else "gold earlier hop" if o["carried"] else "other card"
                    tab[kind]["verified" if i in depth else "unverified"] += 1
        print(f"        answer-anchored verification with G={G}: " + ";  ".join(
            f"{k}: verified {frac(v['verified'], v['verified'] + v['unverified'])}" for k, v in sorted(tab.items())))


def a12(base):
    items = problems()
    labels = gold_labels("dev", {item.id for item in items})
    widths = CELLS[base]
    per_width = defaultdict(list)
    pooled_last, pooled_all = [], []
    for item in items:
        hops = labels[item.id]
        outs = {w: digest(read(SMOKE / base / f"b{w}" / f"{item.id.replace(':', '_')}.json"), item, hops) for w in widths}
        has = {w: [int(any(h in o["carried"] for o in outs[w])) for h in range(len(hops))] for w in widths}
        for w in widths:
            per_width[w].append(has[w][-1])
        pooled_last.append(int(any(has[w][-1] for w in widths)))
        pooled_all.append(int(all(any(has[w][h] for w in widths) for h in range(len(hops)))))
    indep = 1 - np.prod([1 - mean(per_width[w]) for w in widths])
    print(f"   {base}: last-hop fact posted, by width " + ", ".join(f"B={w}: {mean(per_width[w]):.2f}" for w in widths) +
          f";  in at least one width {mean(pooled_last):.2f} (independence would give {indep:.2f});  every hop in at least one width {mean(pooled_all):.2f}")


print("A9. output lengths in wave 1, B = 16")
for base in CELLS:
    a9(base)
print("A11. the check on owner outputs that contain the fact")
for base in CELLS:
    a11(base)
print("A10. groups of rollouts of one training task (B = 16, untrained adapter)")
for base in CELLS:
    a10(base)
print("A12. pooling across widths on the development items")
for base in CELLS:
    a12(base)
