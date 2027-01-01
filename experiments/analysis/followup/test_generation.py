"""Descriptive checks of generation and reward rules on saved observations.

Run python -B test_generation.py from followup to print all unrounded results.
These checks were added after scoring. They do not change the six planned tests.
"""
from pathlib import Path
import json
from statistics import mean
import unittest
from summarize import ci

SWARM = [f"S-s{i}" for i in (1, 2, 3)]
LONG = ["default-8192", "thinking-8192"]

def training(data):
    """Average seeds for a question before resampling. No new primary tests."""
    methods = {"Untrained":"base", "Group":"F-GS", "Card only":"F-CS", "Revert Credit":"S"}
    em, outputs, first = {}, {}, {}
    for m, tag in methods.items():
        seeds = ["base"] if tag=="base" else [f"{tag}-s{i}" for i in (1,2,3)]
        paired = list(zip(*(data[s] for s in seeds), strict=True))
        if len(paired)!=300:
            raise ValueError("expected 300 questions per method")
        em[m] = [mean(r["em"] for r in q) for q in paired]
        # The stored value is a wave index, with zero denoting absence.
        first[m] = mean(mean(r["exact_first_wave"] == 1 for r in q) for q in paired)
        outputs[m] = mean(mean(r["completion_tokens"] for r in q) for q in paired)
    def delta(a,b):
        diff = [x-y for x,y in zip(em[a],em[b],strict=True)]
        return dict(pp=100*mean(diff), ci95_pp=[100*x for x in ci(diff)])
    pairs = [(k,"Untrained") for k in list(methods)[1:]]
    pairs += [("Card only","Group"),("Revert Credit","Group"),("Revert Credit","Card only")]
    return dict(em_pct={m:100*mean(x) for m,x in em.items()}, mean_output=outputs,
                first_wave_pct={m:100*x for m,x in first.items()},
                contrasts={a+" vs "+b:delta(a,b) for a,b in pairs})

def report():
    data = json.loads(Path(__file__).with_name("observations.json").read_bytes())["runs"]
    keys = SWARM + LONG
    joined = list(zip(*(data[k] for k in keys), strict=True))
    if len(joined) != 300:
        raise ValueError("expected 300 paired questions")
    def out(row):
        return row["completion_tokens"]
    def correct(row):
        return row["em"] == 1
    def lengths(items):
        return [mean(mean(map(out,q[:3])) for q in items),
                mean(out(q[3]) for q in items), mean(out(q[4]) for q in items)]
    full = lengths(joined)
    shared = [q for q in joined if all(map(correct,q))]
    def summary(k):
        rows = data[k]
        return dict(questions=len(rows), exact=sum(map(correct,rows)),
                    input=mean(t["prompt_tokens"] for t in rows),
                    output=mean(map(out,rows)), total_output=sum(map(out,rows)),
                    mean_calls=mean(t["calls"] for t in rows),
                    mean_batch_seconds_per_question=mean(t["wall_seconds_per_item"] for t in rows))
    def all_right(q):
        return all(map(correct,q))
    def all_wrong(q):
        return not any(map(correct,q))
    return dict(
        order=["Revert mean of three seeds",*LONG],
        all_question_means=full, reduction_pct=[100*(1-full[0]/x) for x in full[1:]],
        every_seed_shorter=[sum(max(map(out,q[:3]))<out(q[j]) for q in joined) for j in [3,4]],
        all_five_correct=len(shared), output_when_all_five_correct=lengths(shared),
        three_swarm_correct_both_long_wrong=sum(all_right(q[:3]) and all_wrong(q[3:]) for q in joined),
        three_swarm_wrong_both_long_correct=sum(all_wrong(q[:3]) and all_right(q[3:]) for q in joined),
        training=training(data), configs={k:summary(k) for k in keys+["base","direct-8192"]})

class OutputLength(unittest.TestCase):
    def test_training(self):
        d = report()["training"]
        self.assertEqual([round(x,2) for x in d["em_pct"].values()],[29,33.67,47.22,46.33])
        self.assertEqual([round(x) for x in d["mean_output"].values()],[138,125,144,137])
        self.assertEqual([round(x,2) for x in d["first_wave_pct"].values()],[14,21.56,52.89,50.67])
        checks = [[round(x,2) for x in [v["pp"],*v["ci95_pp"]]] for v in d["contrasts"].values()]
        self.assertEqual(checks, [[4.67,1,8.56],[18.22,12.67,24],[17.33,12,22.89],
                                  [13.56,8.56,18.67],[12.67,7.78,17.67],[-.89,-3,1.11]])

    def test_all(self):
        d = report()
        self.assertEqual([d["configs"][k]["total_output"] for k in SWARM+LONG],
                         [38678,39503,44777,331187,1394409])
        self.assertEqual([round(x,1) for x in d["reduction_pct"]],[87.6,97.1])
        self.assertEqual(d["every_seed_shorter"],[230,300])
        self.assertEqual([d["configs"][k]["exact"] for k in SWARM+LONG],[137,140,140,168,181])
        self.assertEqual([round(x,1) for x in d["all_question_means"]],[136.6,1104.0,4648.0])
    def test_shared(self):
        d = report()
        self.assertEqual(d["all_five_correct"],78)
        self.assertEqual([round(x,1) for x in d["output_when_all_five_correct"]],[136.5,748.0,3720.8])
        self.assertEqual(d["three_swarm_correct_both_long_wrong"],11)
        self.assertEqual(d["three_swarm_wrong_both_long_correct"],42)

if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
