"""Post hoc sensitivity only. The frozen Monte Carlo analysis remains primary.

Run python -B test_posthoc.py to print the six exact sign-flip comparisons,
matched run counts, and timing of exact board coverage. Only observations.json
is required. The parent verifier discovers the accompanying tests automatically.
"""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import unittest

PAIRS = [("S",m) for m in ("F-CS","F-GS","BL-SHARP","BL-CCPO","BL-LEAD-8")]
PAIRS += [("default-8192","default-1024")]

def exact(d):
    """One independent sign per question. Count ties in both tails."""
    counts = Counter({0:1})
    for x in d:
        step = Counter()
        for value,n in counts.items():
            step[value+x] += n
            step[value-x] += n
        counts = step
    threshold = abs(sum(d))
    return Fraction(sum(n for value,n in counts.items() if abs(value)>=threshold), 2**len(d))

def report():
    runs = json.loads(Path(__file__).with_name("observations.json").read_bytes())["runs"]
    def rows(m):
        return [runs[m]]*3 if m in runs else [runs[f"{m}-s{i}"] for i in (1,2,3)]
    def totals(m):
        return [sum(r["em"] for r in q) for q in zip(*rows(m),strict=True)]
    # Each difference is three times the question-level mean EM difference.
    raw = {}
    for m,b in PAIRS:
        d = [a-y for a,y in zip(totals(m),totals(b),strict=True)]
        if len(d)!=300 or not set(d)<=set(range(-3,4)):
            raise ValueError("expected 300 paired questions and binary outcomes")
        raw[m+" vs "+b] = exact(d)
    tests = {}
    adjusted = Fraction(0)
    for i,name in enumerate(sorted(raw,key=raw.get)):
        adjusted = min(1,max(adjusted,(len(raw)-i)*raw[name]))
        tests[name] = dict(p_exact=float(raw[name]),p_exact_holm=float(adjusted))

    # Descriptive counts only. The 900 matches reuse questions across offsets.
    paired = Counter()
    for a,b in zip(rows("S"),rows("F-CS"),strict=True):
        for x,y in zip(a,b,strict=True):
            paired[("neither","F-CS_only","S_only","both")[2*int(x["em"])+int(y["em"])]] += 1
    board = {}
    for m in ("S","F-CS","F-GS"):
        timing = {k:dict(n=0,correct=0) for k in ("first","later","absent")}
        for group in rows(m):
            for row in group:
                w = row["exact_first_wave"]
                bucket = timing["first" if w==1 else "later" if w>1 else "absent"]
                bucket["n"] += 1
                bucket["correct"] += int(row["em"])
        board[m] = timing
    return dict(post_hoc_exact_sign_flip=tests,matched_S_and_F_CS=paired,board_counts=board)

class PostHoc(unittest.TestCase):
    def test_inclusive_tails(self):
        self.assertEqual(exact([0,0]),1)
        self.assertEqual(exact([1,-1]),1)
        self.assertEqual(exact([1,1,1,0]),Fraction(1,4))

    def test_observed(self):
        result = report()
        self.assertAlmostEqual(result["post_hoc_exact_sign_flip"]["S vs BL-SHARP"]["p_exact_holm"],
                               0.049313358738149404,places=14)
        self.assertEqual(result["matched_S_and_F_CS"],dict(S_only=44,both=373,neither=431,**{"F-CS_only":52}))
        for m,expected in {"S":[(456,338),(80,48),(364,31)],"F-CS":[(476,352),(71,40),(353,33)],
                           "F-GS":[(194,148),(19,13),(687,142)]}.items():
            self.assertEqual([(v["n"],v["correct"]) for v in result["board_counts"][m].values()],expected)

if __name__=="__main__":
    print(json.dumps(report(),indent=2))
