# -*- coding: utf-8 -*-
"""Read-only CPU measurements for the relay chapters.  No model call, aggregates only.
The gold decomposition is used only to score; the rules under test read the gold final answer, the evidence and the cards.

 A26  hindsight value in the raw data: is the key of a dependent hop the title of that hop's own paragraph?
      and can it be recovered from the gold final answer alone (unique answer paragraph -> its title)?
 A27  the same rule applied to saved rollouts: cards whose answer equals the title of the answer paragraph,
      scored against "carries the fact of the hop the last hop depends on"
 A28  agreement between samples as evidence: share of the largest answer cluster against whether the voted answer is right
      (one agent, saved pilot samples; mathematics 4 samples per problem, multi-hop QA 8 and 64)
"""
import json
import re
from collections import Counter, defaultdict
from statistics import mean

from swarm.ours_v3 import OUT as SMOKE, problems, read
from swarm.ours_v3_credit import OUT as CREDIT, gold_labels
from swarm.ours_v3_report import matches
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize
from swarm.tasks import load_problems


def frac(hits, total):
    return f"{hits}/{total} ({hits / total:.2f})" if total else "0/0"


def same(a, b):
    """Normalised strings equal, or one contains the other as whole words (both at least 3 characters)."""
    if not a or not b or min(len(a), len(b)) < 3:
        return False
    return a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} "


def deps(rec):
    """For each step, the earlier steps its question refers to with #k."""
    return [[int(k) - 1 for k in re.findall(r"#(\d+)", step["question"])] for step in rec["question_decomposition"]]


def hindsight_value(rec):
    """Rule: the unique paragraph that contains the gold final answer -> (its idx, its normalised title); else None."""
    final = {a for a in map(qa_normalize, [rec["answer"], *rec.get("answer_aliases", [])]) if a}
    hits = [p for p in rec["paragraphs"]
            if any(f" {a} " in f" {qa_normalize(p['title'] + ' ' + p['paragraph_text'])} " for a in final)]
    if len(hits) != 1:
        return None
    return hits[0]["idx"], qa_normalize(hits[0]["title"])


def a26(limit=5000):
    stats = defaultdict(Counter)
    with (ROOT / "data/raw/musique_train.jsonl").open() as stream:
        seen = Counter()
        for line in stream:
            rec = json.loads(line)
            steps = rec["question_decomposition"]
            H = len(steps)
            if not rec.get("answerable", True):
                continue
            seen[H] += 1
            if seen[H] > limit:
                continue
            st = stats[H]
            st["tasks"] += 1
            title = {p["idx"]: qa_normalize(p["title"]) for p in rec["paragraphs"]}
            dep = deps(rec)
            for j, step in enumerate(steps):
                for k in dep[j]:
                    if not 0 <= k < j:
                        continue
                    key = qa_normalize(steps[k]["answer"])
                    st["dependent links"] += 1
                    st["key is the title of the dependent hop's paragraph"] += same(key, title[step["paragraph_support_idx"]])
            last = H - 1
            if dep[last]:
                st["tasks whose last step depends on an earlier one"] += 1
                hv = hindsight_value(rec)
                st["  exactly one paragraph contains the gold answer"] += hv is not None
                if hv is not None:
                    st["  ... and it is the last hop's paragraph"] += hv[0] == steps[last]["paragraph_support_idx"]
                    ok = any(same(qa_normalize(steps[k]["answer"]), hv[1]) for k in dep[last] if 0 <= k < last)
                    st["  ... and its title is a key of the last hop (rule gives a right value)"] += ok
    for H in sorted(stats):
        st = stats[H]
        print(f"   train, {st['tasks']} answerable {H}-hop questions")
        title_key = "key is the title of the dependent hop's paragraph"
        print(f"        {title_key}: {frac(st[title_key], st['dependent links'])} of links")
        n = st["tasks whose last step depends on an earlier one"]
        for key in ("  exactly one paragraph contains the gold answer", "  ... and it is the last hop's paragraph",
                    "  ... and its title is a key of the last hop (rule gives a right value)"):
            print(f"        {key.strip():<70} {frac(st[key], n)}")


def raw_records(split, ids):
    out = {}
    with (ROOT / f"data/raw/musique_{split}.jsonl").open() as stream:
        for line in stream:
            rec = json.loads(line)
            if "musique:" + rec["id"] in ids:
                out["musique:" + rec["id"]] = rec
    return out


def a27(name, rows, items, labels, raws):
    verified = right = 0
    carrying = carrying_verified = 0
    by_last = {True: [0, 0], False: [0, 0]}
    tasks = with_value = value_right = 0
    for row in rows:
        item = items[row["problem"]]
        rec = raws[row["problem"]]
        hops = labels[row["problem"]]
        H = len(hops)
        dep = [k for k in deps(rec)[H - 1] if 0 <= k < H - 1]
        if not dep:
            continue
        tasks += 1
        hv = hindsight_value(rec)
        slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
        hand = {reader: set(h) for reader, h in enumerate(slots)}
        if hv is not None:
            with_value += 1
            value_right += any(same(qa_normalize(rec["question_decomposition"][k]["answer"]), hv[1]) for k in dep)
        cards = []
        last_on_board = False
        for wave in row["waves"]:
            for w in wave["readers"]:
                if not w["used"] or w["check"] != "posted":
                    continue
                text = w["card"]["answer"] + "\n" + w["card"]["quote"]
                carries_dep = any(matches(hops[k][2], text) and hops[k][1] in hand[w["reader"]] for k in dep)
                carries_last = matches(hops[H - 1][2], text) and hops[H - 1][1] in hand[w["reader"]]
                last_on_board |= carries_last
                ok = hv is not None and hv[0] not in hand[w["reader"]] and same(qa_normalize(w["card"]["answer"]), hv[1])
                cards.append((carries_dep, ok))
        for carries_dep, ok in cards:
            verified += ok
            right += ok and carries_dep
            carrying += carries_dep
            carrying_verified += carries_dep and ok
            by_last[last_on_board][0] += carries_dep and ok
            by_last[last_on_board][1] += carries_dep
    print(f"   {name}: tasks {tasks}; rule gives a value in {frac(with_value, tasks)}, a right value in {frac(value_right, tasks)}")
    print(f"        cards passing the rule {verified}, of which carry the fact of the hop before the last {frac(right, verified)};"
          f" of the cards that carry it, passing {frac(carrying_verified, carrying)}"
          f" (last hop on the board: {frac(*by_last[True])}; not on the board: {frac(*by_last[False])})")


def a28():
    seed = ROOT / "results/pilot/seed/qwen35_9b"
    for ds, name in (("arxivmath_training", "I1-tok"), ("arxivmath_training", "I1"), ("musique", "I1"), ("musique", "I1-tok")):
        path = seed / ds / f"{name}.json"
        if not path.is_file():
            print(f"   {ds} {name}: not saved")
            continue
        data = json.loads(path.read_text())
        bins = defaultdict(list)
        sizes = Counter()
        for ep in data["episodes"]:
            n = len(ep["calls"])
            sizes[n] += 1
            distinct = ep.get("distinct_vote_outputs")
            if n < 2 or not distinct:
                continue
            key = "all samples give one answer" if distinct == 1 else f"{distinct} distinct answers" if distinct <= 3 else "4 or more distinct answers"
            bins[key].append(int(ep["em"]))
        em = [int(ep["em"]) for ep in data["episodes"]]
        print(f"   {ds} {name}: episodes {len(em)}, calls per episode {dict(sizes)}, voted answer right {mean(em):.3f}")
        for key in sorted(bins, key=lambda k: (k[0].isdigit(), k)):
            v = bins[key]
            print(f"        {key:<28}: episodes {len(v):>4}, voted answer right {frac(sum(v), len(v))}")


def a28_math():
    from swarm.scoring import canonical, parse

    path = ROOT / "results/pilot/seed/qwen35_9b" / "arxivmath_training" / "I1-tok.json"
    data = json.loads(path.read_text())
    bins = defaultdict(list)
    unparsed = 0
    for ep in data["episodes"]:
        answers = []
        for call in ep["calls"]:
            try:
                a = parse(call["text"], "T2")
                answers.append(str(canonical(a, "T2")) if a is not None else None)
            except Exception:  # noqa: BLE001
                answers.append(None)
        parsed = [a for a in answers if a is not None]
        unparsed += len(answers) - len(parsed)
        top = max(Counter(parsed).values()) if parsed else 0
        bins[top].append(int(ep["em"]))
    total = sum(len(v) for v in bins.values())
    print(f"   arxivmath_training I1-tok, answers parsed from the 4 samples of each problem ({unparsed} of {4 * total} samples gave no parsable answer)")
    for top in sorted(bins, reverse=True):
        v = bins[top]
        print(f"        largest group of identical answers has {top} of 4 samples: problems {len(v):>4}, voted answer right {frac(sum(v), len(v))}")


def main():
    print("A26  hindsight value in the raw data")
    a26()
    print("A27  hindsight value as a check on saved cards")
    items = {item.id: item for item in problems()}
    labels = gold_labels("dev", set(items))
    raws = raw_records("dev", set(items))
    if len(raws) < len(items):
        raws.update(raw_records("train", set(items) - set(raws)))
    for base in ("qwen35_9b", "gemma4_12b"):
        rows = [read(SMOKE / base / "b16" / f"{key.replace(':', '_')}.json") for key in items]
        a27(f"{base} B=16 (development)", rows, items, labels, raws)
    train = read(CREDIT / "qwen35_9b" / "C1" / "update_1" / "rollout.json")["rows"]
    ids = {row["problem"] for row in train}
    t_items = {p.id: p for p in load_problems("musique", "train") if p.id in ids}
    a27("qwen35_9b B=16 (training rollouts)", train, t_items, gold_labels("train", ids), raw_records("train", ids))
    print("A28  agreement between samples as evidence")
    a28()
    a28_math()


if __name__ == "__main__":
    main()
