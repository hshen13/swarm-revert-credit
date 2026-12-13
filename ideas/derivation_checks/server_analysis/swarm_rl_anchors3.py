# -*- coding: utf-8 -*-
"""Read-only CPU measurements for DERIVATION_v9, part 3.  No model call, aggregates only.

 A13  what a group baseline can see: groups of 4 rollouts of one training task (cells C1 and C0, update 1,
      untrained adapter): share of groups whose outcomes are all 0, mixed, all 1; within-task share of variance
 A14  how much of the right chain can be built from the question, the evidence and the gold final answer alone
      (train pool, 2-hop; the gold decomposition is used only to score the construction)
"""
import json
import re
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from swarm.ours_v3 import read
from swarm.ours_v3_credit import OUT as CREDIT
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize


def frac(hits, total):
    return f"{hits}/{total} ({hits / total:.2f})" if total else "0/0"


def a13(base):
    for cell in ("C1", "C0"):
        path = CREDIT / base / cell / "update_1" / "rollout.json"
        if not path.is_file():
            print(f"   {base} {cell}: not saved")
            continue
        groups = defaultdict(list)
        for row in read(path)["rows"]:
            groups[row["problem"]].append(int(row["em"]))
        kinds = Counter("all wrong" if sum(g) == 0 else "all right" if sum(g) == len(g) else "mixed" for g in groups.values())
        em = np.asarray([x for g in groups.values() for x in g], dtype=float)
        p = em.mean()
        within = mean(np.var(g) for g in groups.values())
        print(f"   {base} {cell}: {len(groups)} groups of {len(next(iter(groups.values())))};  EM {p:.3f};  groups {dict(kinds)};  "
              f"within-task variance {within:.4f} of total {p * (1 - p):.4f} = {within / (p * (1 - p)):.2f}")


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def a14(limit=5000):
    stats = Counter()
    n_answer_paras, n_answer_sents, n_links, n_chains = [], [], [], []
    with (ROOT / "data/raw/musique_train.jsonl").open() as stream:
        count = 0
        for line in stream:
            rec = json.loads(line)
            if not rec.get("answerable", True) or len(rec["question_decomposition"]) != 2:
                continue
            count += 1
            if count > limit:
                break
            paragraphs = {p["idx"]: p for p in rec["paragraphs"]}
            norm = {i: f" {qa_normalize(p['title'] + ' ' + p['paragraph_text'])} " for i, p in paragraphs.items()}
            title = {i: qa_normalize(p["title"]) for i, p in paragraphs.items()}
            final = {a for a in map(qa_normalize, [rec["answer"], *rec.get("answer_aliases", [])]) if a}
            g1, g2 = (hop["paragraph_support_idx"] for hop in rec["question_decomposition"])
            q = f" {qa_normalize(rec['question'])} "
            # step 1: paragraphs that contain the gold final answer
            with_answer = [i for i, text in norm.items() if any(f" {a} " in text for a in final)]
            stats["tasks"] += 1
            stats["last-hop gold paragraph among those containing the answer"] += g2 in with_answer
            stats["exactly one paragraph contains the answer"] += len(with_answer) == 1
            n_answer_paras.append(len(with_answer))
            if g2 in with_answer:
                sents = [s for s in sentences(paragraphs[g2]["paragraph_text"]) if any(f" {a} " in f" {qa_normalize(s)} " for a in final)]
                n_answer_sents.append(len(sents))
            # step 2: title links between an answer paragraph and another paragraph
            chains = []
            for last in with_answer:
                for first in norm:
                    if first == last:
                        continue
                    linked = (len(title[first]) >= 3 and f" {title[first]} " in norm[last]) or \
                             (len(title[last]) >= 3 and f" {title[last]} " in f" {qa_normalize(paragraphs[first]['paragraph_text'])} ")
                    if linked:
                        anchored = len(title[first]) >= 3 and f" {title[first]} " in q
                        chains.append((first, last, anchored))
            n_chains.append(len(chains))
            stats["gold pair among title-linked chains"] += (g1, g2) in {(a, b) for a, b, _ in chains}
            stats["gold pair is the only title-linked chain"] += {(a, b) for a, b, _ in chains} == {(g1, g2)}
            anchored = {(a, b) for a, b, flag in chains if flag}
            stats["gold pair among chains whose first title is in the question"] += (g1, g2) in anchored
            stats["gold pair is the only such anchored chain"] += anchored == {(g1, g2)}
            n_links.append(len(anchored))
    n = stats["tasks"]
    print(f"   train, first {n} answerable 2-hop questions; inputs of the construction: question, paragraphs, gold final answer")
    for key in ("last-hop gold paragraph among those containing the answer", "exactly one paragraph contains the answer",
                "gold pair among title-linked chains", "gold pair is the only title-linked chain",
                "gold pair among chains whose first title is in the question", "gold pair is the only such anchored chain"):
        print(f"        {key:<62} {frac(stats[key], n)}")
    print(f"        paragraphs containing the answer: mean {mean(n_answer_paras):.2f};  answer sentences in the gold last paragraph: mean {mean(n_answer_sents):.2f}, "
          f"exactly one in {frac(sum(x == 1 for x in n_answer_sents), len(n_answer_sents))}")
    print(f"        title-linked chains per task: mean {mean(n_chains):.2f};  anchored chains per task: mean {mean(n_links):.2f}")


print("A13. what a group baseline can see")
for base in ("qwen35_9b", "gemma4_12b"):
    a13(base)
print("A14. building the chain from the gold final answer alone")
a14()
