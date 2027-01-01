"""python -B -I -S audit77/test_mini77.py -v"""
from pathlib import Path
import importlib.util
import json
import unittest

spec = importlib.util.spec_from_file_location("mini77", Path(__file__).with_name("mini77.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def clone(data):
    # Disk encoding does not preserve references across union_calls and trainer_calls.
    return json.loads(json.dumps(data))


def resign(data):
    data["union_sha256"] = m.digest([data[k] for k in ("union_calls", "union_index", "microbatches")])


class Contract(unittest.TestCase):
    def setUp(self):
        self.t = m.Trial()

    def test_schedule(self):
        result = m.run()
        self.assertEqual(result["groups"], {"D": 17, "H": 17, "P": 22, "G": 5})
        self.assertEqual((result["physical_calls"], result["microbatches"]), (52, 7))
        self.assertEqual(result["union_sha256"],
                         "119ab318e7297bffa5270a36b9f41585eb492fc3c62d56913aa52b22f194f397")

    def test_projection_and_duplicates(self):
        for arm, key in m.ARMS.items():
            with self.subTest(arm=arm):
                plan, data = self.t.score(arm)
                self.t.verify(arm, clone(data))
                index = data["union_index"]
                calls = data["union_calls"]
                self.assertEqual(len(plan[0]), len(index[key]))
                self.assertEqual(len({c["inputs_sha256"] for c in calls}), len(calls))
                self.assertEqual(len({tuple(g[0]) for g in index.values()}), 1)  # empty board
                for ids, logical in zip(index[key], data["trainer_calls"], strict=True):
                    self.assertEqual(ids[0], ids[2])
                    self.assertNotEqual(ids[0], ids[1])
                    self.assertEqual([calls[i] for i in ids], logical)

    def test_dependents_and_repairs(self):
        plan, _ = self.t.score("RD")
        traces, extra = plan[4:]
        for name, lost, inserted in (("shared", [0], []), ("rescue", [0], [[1, 3]]),
                                     ("self", [0, 1, 2], [[1, 1]]), ("chain", [0, 1, 2], [])):
            key = "ep-" + name, 1, 0
            self.assertEqual(traces[key]["rd"]["removed"], lost)
            self.assertEqual(traces[key]["rd"]["inserted"], inserted)
            self.assertEqual(traces[key]["r0"]["removed"], [0])
            self.assertEqual(key in extra, len(lost) > 1)
        self.assertEqual(sorted(extra.values()), list(range(17, 22)))

    def test_teacher_forbids_generation_parameters(self):
        original = self.t.scorer.union_score.__globals__["board_queries"]
        for bad in ({"terminal_token_ids": m.STOPS}, {"temperature": .7},
                    {"completion_ids": []}, {"prompt_ids": []}):
            def altered(*args, **kwargs):
                plan = original(*args, **kwargs)
                plan[0][0][0].update(bad)
                return plan
            with self.subTest(keys=list(bad)), self.assertRaisesRegex(ValueError, "invalid teacher input"):
                self.t.scorer.union_score.__globals__["board_queries"] = altered
                self.t.score("RD")

    def test_length_and_pad(self):
        scorer = self.t.teacher.score_board_queries
        policy = self.t.policy
        request = dict(prompt_ids=[0] * 40959, completion_ids=[2], temperature=1.)
        scorer((policy, None, None, 1), None, [[request]], None)
        request["completion_ids"].append(3)
        with self.assertRaisesRegex(ValueError, "invalid teacher-forced"):
            scorer((policy, None, None, 1), None, [[request]], None)
        request["prompt_ids"] = [0, 1, 130073]
        with self.assertRaisesRegex(ValueError, "fixture mode or pad"):
            scorer((policy, None, None, 0), None, [[request]], None)
        self.assertTrue(policy.training)
        policy.eval()
        scorer((policy, None, None, 1), None, [[request]], None)
        self.assertFalse(policy.training)

    def test_hint_and_repeated_episode(self):
        self.t.rows.append(self.t.rows[0])
        with self.assertRaisesRegex(ValueError, "hints or repeated"):
            self.t.score("RD")
        self.t.rows.pop()
        self.t.items["chain"].policy_input().supporting = ("fixture",)
        with self.assertRaisesRegex(ValueError, "hints or repeated"):
            self.t.score("RD")

    def test_forged_receipts(self):
        _, data = self.t.score("RD")
        for case, message in (("index", "incorrect scoring union"), ("logical", "arm projection"),
                              ("hash", "invalid union fingerprint"), ("identity", "inputs_sha256"),
                              ("positive", "invalid physical likelihood"), ("batch", "wrong teacher batch"),
                              ("base", "incorrect base"), ("missing", "unscored training answers")):
            x = clone(data)
            first = x["union_calls"][0]
            if case == "index":
                x["union_index"]["P"][-1][0] += 1
            elif case == "logical":
                x["trainer_calls"][0][0]["tokens"][0] -= .25
            elif case == "identity":
                first["inputs_sha256"] = "0" * 64
            elif case == "positive":
                first["tokens"][0] = 1.
            elif case == "batch":
                x["microbatches"][0].reverse()
            elif case == "missing":
                x["microbatches"].pop()
            elif case == "base":
                x["scorer_stack"]["base"] = "qwen35_9b"
            if case == "hash":
                x["union_sha256"] = "0" * 64
            else:
                resign(x)
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, message):
                self.t.verify("RD", x)


if __name__ == "__main__":
    unittest.main()
