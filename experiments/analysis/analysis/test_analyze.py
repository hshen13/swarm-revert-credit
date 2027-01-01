"""Only synthetic responses and the archived, label-free component numbers."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import csv
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a


def fake():
    rows = []
    for p in a.ALL:
        for m in a.MEMORIES:
            for j in range(a.N):
                n = int(p[-1]) if p != "base" else 1
                trained = p.startswith("S-")
                card = p.startswith("F-CS-")
                success = {"full": card and j < 4,
                           "recent": j < ((3 + 3*n) if trained else (5 if card else 1)),
                           "bm25": j >= 10, "scale": True, "clean": j % 2 == 0}[m]
                cleaner = int(m == "clean")
                rows.append(dict(policy=p, memory=m, item=j, em=int(success), f1=.5 + .5*success,
                                 calls=17+n, prompt_tokens=500+j, completion_tokens=52,
                                 cut=int(j % 10 == 0), cleaner_calls=cleaner,
                                 invalid_cleaner=int(cleaner and j == 0), board_drop=cleaner*(j % 2),
                                 read_changes=int(m != "full"), reads=17, reranked=int(m == "scale")))
    random.Random(19).shuffle(rows)
    return rows


class Statistics(unittest.TestCase):
    def test_groups(self):
        groups = a.clusters(a.HELD_SHA)
        counts = Counter(groups)
        self.assertEqual((len(groups), len(counts), max(counts.values())), (300, 164, 14))
        self.assertEqual(sum(x == 1 for x in counts.values()), 121)
        with self.assertRaises(ValueError):
            a.clusters("0"*64)
        ids = [f"id_{j}" for j in range(a.N)]
        self.assertEqual(a.order_sha({"held": ids}), sha256("\n".join(ids).encode()).hexdigest())
        with self.assertRaises(ValueError):
            a.clusters(a.order_sha({"held": ids}))
        with self.assertRaises(ValueError):
            a.order_sha({"held": ids[:-1] + [ids[0]]})

    def test_sign_flip_with_ties_and_zeros(self):
        for v in [[0, 0], [3, -3, 0], [2, 1], [-4, 3, 2, -1, 0, -4],
                  [-16, 4, 2, 1, 0, 0, 3, -12]]:
            extreme = sum(abs(sum(x*y for x, y in zip(v, signs))) >= abs(sum(v))
                          for signs in product((-1, 1), repeat=len(v)))
            p, k = a.exact(v)
            self.assertEqual(p, Fraction(extreme, 2**len(v)))
            self.assertEqual(k, sum(x != 0 for x in v))
        self.assertEqual(a.exact([1]*164), (Fraction(1, 2**163), 164))
        with self.assertRaises(ValueError):
            a.exact([0.5])

    def test_holm(self):
        ps = [Fraction(i, 100) for i in (7, 1, 1, 8, 99)]
        self.assertEqual(a.holm(ps), [Fraction(i, 100) for i in (21, 5, 5, 21, 99)])
        self.assertEqual(a.holm([Fraction(99, 100)]*2), [Fraction(1)]*2)

    def test_resampling(self):
        # Independent direct indexing on unequal-size components, including tied votes.
        labels = a.clusters(a.HELD_SHA)
        bootstrap = a.resampling(labels)
        x = np.array([[1 if g == 10 else (-1 if g in (23, 12) else 0) for g in labels],
                      [1 if j % 13 == 0 else 0 for j in range(300)],
                      [0 if j % 13 == 0 else -1 for j in range(300)]])
        result, p = a.compare("S", "recent", "full", x, x * .5, labels, bootstrap)
        draws = np.random.Generator(np.random.PCG64(20261221)).integers(164, size=(10000, 164))
        sizes = np.array([sum(labels == j) for j in range(164)])
        sums = np.array([x[:, labels == j].sum() for j in range(164)])
        y = 100 * sums[draws].sum(axis=1) / (3 * sizes[draws].sum(axis=1))
        np.testing.assert_allclose([result["ci_low"], result["ci_high"]], np.percentile(y, [2.5, 97.5]))
        self.assertAlmostEqual(result["em_delta_pp"], 100*x.sum()/900)
        self.assertEqual(p, a.exact(sums)[0])
        self.assertAlmostEqual(result["f1_delta_pp"], .5*result["em_delta_pp"])


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fake()
        cls.result = a.analyze(cls.rows, a.HELD_SHA)

    def test_keys_and_totals(self):
        r = self.result
        self.assertEqual([len(r[k]) for k in ("means", "contrasts", "interactions")], [15, 15, 4])
        self.assertEqual(sum(m["episodes"] for m in r["means"]), 10500)
        rates = {(m["family"], m["memory"]): m for m in r["means"]}
        self.assertEqual(rates["base", "full"]["episodes"], 300)
        self.assertEqual(rates["S", "recent"]["successes_per_seed"], [6, 9, 12])
        self.assertEqual(rates["S", "recent"]["em_pct_per_seed"], [2, 3, 4])
        self.assertEqual(rates["S", "recent"]["calls"], 19)
        self.assertEqual(rates["S", "recent"]["prompt_tokens"], 649.5)
        self.assertEqual(rates["S", "clean"]["totals"]["invalid_cleaner"], 3)
        self.assertEqual(rates["S", "clean"]["cut_pct"], 10)
        self.assertEqual(rates["S", "scale"]["reranked"], 1)
        self.assertAlmostEqual(rates["S", "clean"]["invalid_cleaner_pct"], 1/3)
        self.assertIsNone(rates["S", "full"]["invalid_cleaner_pct"])

    def test_signed_effects_and_multiplicity(self):
        primary = self.result["contrasts"]
        interactions = self.result["interactions"]
        differences = {(d["family"], d["memory"], d["reference"]): d for d in primary}
        self.assertEqual(differences["S", "recent", "full"]["em_delta_pp"], 3)
        self.assertAlmostEqual(differences["base", "scale", "bm25"]["em_delta_pp"], 100/30)
        self.assertEqual(differences["base", "scale", "full"]["exact_p"], f"1/{2**163}")
        self.assertEqual(differences["base", "scale", "full"]["ci_low"], 100.)
        recent = next(x for x in interactions if x["memory"] == "recent")
        self.assertAlmostEqual(recent["em_delta_pp"], 100*8/300)
        self.assertEqual([recent[k] for k in ("wins", "ties", "losses")], [11, 289, 0])
        for family in (primary, interactions):
            p = [Fraction(x["exact_p"]) for x in family]
            self.assertEqual(a.holm(p), [Fraction(x["exact_holm"]) for x in family])

    def test_invalid_metrics(self):
        for edit in [dict(policy="S-s4"), dict(memory="new"), dict(item=300), dict(item=True),
                     dict(f1=float("nan")), dict(em=.5), dict(cut=-1), dict(calls=1.5),
                     dict(invalid_cleaner=2), dict(read_changes=-1)]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                a.index([self.rows[0] | edit, *self.rows[1:]])
        for rows in (self.rows[:-1], [self.rows[1], *self.rows[1:]],
                     [{k:v for k,v in self.rows[0].items() if k != "reads"}, *self.rows[1:]]):
            with self.assertRaises(ValueError):
                a.index(rows)

    def test_export(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
            out = Path(d)
            a.write(out, self.result)
            a.write(out, self.result)
            self.assertEqual(len(json.loads((out / "analysis.json").read_bytes())["means"]), 15)
            for name, expected in [("contrasts", 15), ("means", 15), ("interactions", 4)]:
                with (out / (name + ".csv")).open(encoding="utf8") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), expected)
            path = out / "REPORT.md"
            self.assertIn("10,000", path.read_text(encoding="utf8"))
            path.write_text("different", encoding="utf8")
            with self.assertRaises(ValueError):
                a.write(out, self.result)


if __name__ == "__main__":
    unittest.main()
