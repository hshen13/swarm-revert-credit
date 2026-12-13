# -*- coding: utf-8 -*-
"""Prediction P4 (read-only, CPU, aggregates only): can the last-hop target be built from the gold answer alone?
Three ratios per hop count, on answerable training questions: the last hop's supporting paragraph contains the gold
answer; exactly one paragraph contains it; exactly one sentence of the last hop's paragraph contains it.
Two-hop questions are counted on the 5000 after the first 5000 (which A14 used); three- and four-hop on all.
Thresholds registered in the derivation: 0.92, 0.73, 0.86."""
import json
import re
from collections import Counter

from swarm.runtime import ROOT
from swarm.scoring import qa_normalize


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def main():
    stats = {}
    seen = Counter()
    with (ROOT / "data/raw/musique_train.jsonl").open() as stream:
        for line in stream:
            rec = json.loads(line)
            if not rec.get("answerable", True):
                continue
            H = len(rec["question_decomposition"])
            seen[H] += 1
            if H == 2 and not 5000 < seen[H] <= 10000:
                continue
            final = {a for a in map(qa_normalize, [rec["answer"], *rec.get("answer_aliases", [])]) if a}
            paras = {p["idx"]: p for p in rec["paragraphs"]}
            has = {i: any(f" {a} " in f" {qa_normalize(p['title'] + ' ' + p['paragraph_text'])} " for a in final) for i, p in paras.items()}
            last = rec["question_decomposition"][-1]["paragraph_support_idx"]
            st = stats.setdefault(H, Counter())
            st["n"] += 1
            st["last paragraph contains the answer"] += has[last]
            st["exactly one paragraph contains it"] += sum(has.values()) == 1
            if has[last]:
                k = sum(any(f" {a} " in f" {qa_normalize(s)} " for a in final) for s in sentences(paras[last]["paragraph_text"]))
                st["exactly one sentence of the last paragraph contains it"] += k == 1
                st["both unique (target determined)"] += (k == 1) and sum(has.values()) == 1
    thresholds = {"last paragraph contains the answer": 0.92, "exactly one paragraph contains it": 0.73,
                  "exactly one sentence of the last paragraph contains it": 0.86}
    for H in sorted(stats):
        st = stats[H]
        n = st["n"]
        print(f"   {H}-hop, {n} answerable training questions" + (" (two-hop: questions 5001-10000)" if H == 2 else ""))
        for key in ("last paragraph contains the answer", "exactly one paragraph contains it",
                    "exactly one sentence of the last paragraph contains it", "both unique (target determined)"):
            thr = thresholds.get(key)
            verdict = "" if thr is None else ("  >= %.2f pass" % thr if st[key] / n >= thr else "  < %.2f FAIL" % thr)
            print(f"        {key:<58} {st[key]}/{n} ({st[key] / n:.3f}){verdict}")


if __name__ == "__main__":
    print("P4  construction of the last-hop target from the gold answer")
    main()
