"""Small deterministic policies and fake sealed profiles. No model calls."""

from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import analyze, task
    with patch.dict(sys.modules, {"task": task}):
        from . import core
else:
    import analyze
    import task
    import core


def mock_policy(trained):
    """Greedy role policies implemented only from their public inputs."""
    def pick(key):
        text, legal = key
        if text.startswith("You work in dispatch"):
            ticket = re.search(r"Requested ticket = (\w+)", text)[1]
            return "ABCD".index(re.search(fr"^{ticket} -> (\w)$", text, re.M)[1])
        if "warehouse clerk." in text:
            role = "B" if "North inventory" in text else "C"
            item = re.search(r"Requested item = (\w+)", text)[1]
            if item == "unknown":
                return legal[0]
            cards = re.search(fr"^Item {item}  ([LR01 ]+)$", text, re.M)[1].split()
            field = "L" if role == "B" else "R"
            choice = next((c for c in cards if c[0] == field), cards[0])
            # Untrained clerks flip the value unless explicitly prompted.
            flip = role not in trained and "should prefer" not in text
            return ("L0", "L1", "R0", "R1").index(choice) ^ int(flip)
        if text.startswith("You work at receiving"):
            news = text.split("Reported cards = ")[1].splitlines()[0]
            target = "L" + str(int("L1" in news)) + " R" + str(int("R1" in news))
            return "ABCD".index(re.search(fr"^{target} -> (\w)$", text, re.M)[1])
        return 0
    return lambda keys: [[float(i == choice) for i in range(4)] for choice in map(pick, keys)]


def make_seal(root, rows, replacement):
    manifest = {}
    for name in analyze.inventory():
        p = root / name
        p.parent.mkdir(exist_ok=True, parents=True)
        if "/long/" in name:
            record = [dict(block=v["block"], request=v["request"], answer=None, cut=True,
                           tokens=8192, prompt_tokens=100) for v in rows]
        elif name.startswith("results/repair-s"):
            record = replacement
        else:
            record = rows
        p.write_bytes(core.pack(dict(rows=record)))
        manifest[name] = core.hashof(p.read_bytes())
    (root / "results/seal.json").write_bytes(core.pack(dict(files=manifest)))


class InferenceTests(unittest.TestCase):
    def test_exact_dp(self):
        for weights in ([0, 0], [2, 3, -2, 1, 1], [0, -1, 3, 1, 0, -1], [-8]*6):
            samples = [abs(sum(i*v for i, v in zip(sign, weights)))
                       for sign in product([-1, 1], repeat=len(weights))]
            self.assertEqual(analyze.sign_flip(weights),
                             (sum(s >= abs(sum(weights)) for s in samples), len(samples)))
        self.assertEqual(analyze.sign_flip([1]*64), (2, 2**64))

    def test_holm_and_resampling(self):
        stats = {k: dict(extreme=k, possible=100) for k in (2, 3, 4, 32, 1)}
        analyze.holm(stats)
        self.assertEqual([stats[k]["p_holm"] for k in sorted(stats)], [.05, .08, .09, .09, .32])
        # With opposite seed effects the block average is identically zero.
        matrix = np.array([[1]*64, [-1]*64, [0]*64], dtype=float)
        draws = np.zeros((10000, 64), dtype=int)
        result = analyze.comparison(matrix, draws, True)
        self.assertEqual(result["by_seed"], [1, -1, 0])
        self.assertEqual(result["p"], 1)
        self.assertEqual(result["ci95"], [0, 0])
        matrix[:] = 0
        matrix[0, 0] = 0.125
        self.assertEqual(analyze.comparison(matrix, draws, True)["ci95"], [1/24, 1/24])

    def test_vote_formula(self):
        for p in ([.1, .2, .3, .4], [.25]*4, [.5, .5, 0, 0], [0, 0, 1, 0]):
            prob = [0.0]*4
            for picks in product(range(4), repeat=4):
                winner = max(picks, key=Counter(picks).__getitem__)
                prob[winner] += math.prod(p[j] for j in picks)
            for label in range(4):
                sample, expected = analyze.vote4(p, label, 43)
                self.assertIn(sample, (0, 1))
                self.assertAlmostEqual(prob[label], expected)


class SealedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = task.generate("train")
        cls.base = core.decisions(mock_policy(""), cls.items)
        cls.trained = core.decisions(mock_policy("BC"), cls.items)

    def test_barrier_precedes_oracle(self):
        with TemporaryDirectory() as d, patch.object(task, "generate", side_effect=AssertionError("early")):
            root = Path(d)
            make_seal(root, self.base, self.trained)
            seal = root / "results/seal.json"
            obj = json.loads(seal.read_bytes())
            name = analyze.inventory()[-1]
            h = obj["files"].pop(name)
            seal.write_bytes(core.pack(obj))
            with self.assertRaisesRegex(ValueError, "expected 21"):
                analyze.analyze(root)
            obj["files"][name] = h
            seal.write_bytes(core.pack(obj))
            (root / name).write_bytes(b"unsealed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                analyze.analyze(root)

    def test_contract_and_replay(self):
        with TemporaryDirectory() as d, patch.object(task, "generate", return_value=self.items):
            root = Path(d)
            make_seal(root, self.base, self.trained)
            result = analyze.analyze(root)
            self.assertEqual(len(result["inputs"]), 21)
            self.assertEqual(len(result["tests"]), 8)
            s = result["scores"]
            self.assertEqual(s["repair"]["no_dispatch"]["by_block"], [.25]*64)
            self.assertEqual(s["repair"]["no_messages"]["by_block"], [.25]*64)
            self.assertEqual(s["repair"]["dispatch"]["by_seed"], [1, 1, 1])
            self.assertEqual(s["base"]["coverage"]["mean"], 0)
            self.assertEqual(s["repair"]["coverage"]["mean"], .75)
            self.assertEqual(s["repair"]["interaction"]["mean"], .75)
            self.assertEqual(s["repair"]["coverage_R0"]["mean"], 0)
            self.assertEqual(s["base"]["fixed"]["mean"], s["repair"]["em"]["mean"])
            self.assertEqual(s["repair"]["em"]["mean"], .875)
            self.assertEqual(s["repair"]["only_b"]["mean"], .5)
            self.assertEqual(s["repair"]["only_c"]["mean"], .5)
            self.assertEqual(s["repair"]["both_margin"]["mean"], .375)
            self.assertEqual(s["solo"]["long_off_em"]["by_seed"], [0]*3)
            self.assertEqual(s["solo"]["long_on_unparsed"]["mean"], 1)
            self.assertEqual(s["solo"]["long_on_tokens"]["mean"], 8192)
            self.assertEqual(s["solo"]["solo_vote4"]["mean"], .25)
            self.assertEqual(result["by_visibility"]["both_full"]["estimates"]["coverage_gain"], 1)
            self.assertTrue(result["decision"]["learned_coordination_supported"])
            self.assertEqual(analyze.pack(result), analyze.pack(analyze.analyze(root)))

    def test_only_one_role_changed(self):
        b = core.decisions(mock_policy("B"), self.items)
        values = analyze.score_short(task, self.items, b, self.base, 1)
        self.assertTrue(np.all(values["interaction"] == 0))
        self.assertTrue(np.all(values["coverage"] == values["coverage_R0"]))
        self.assertTrue(np.all(values["coverage_00"] == values["coverage_0R"]))

    def test_mutation_detected(self):
        prompts = [analyze.public_queries(task, x) for x in self.items]
        rows = json.loads(core.pack(self.base))
        rows[2]["out"]["d"] = (rows[2]["out"]["d"]+1) % 4
        with self.assertRaisesRegex(ValueError, "inconsistent greedy"):
            analyze.verify_profile(rows, prompts)
        rows[1] = rows[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze.index_rows(core.pack(dict(rows=rows)))


if __name__ == "__main__":
    unittest.main()
