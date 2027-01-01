"""Offline synthetic checks. No original questions, answers, or trajectories."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a
import verify as v


def synthetic(extra=False):
    # Unequal support components. Neither the grouping nor the board counts are real.
    group = np.repeat(np.arange(164), [1]*121+[4]*39+[3]*3+[14]).tolist()
    full = np.broadcast_to(np.array([4, 6, 8, 3])[:, None, None], (4, 3, 300)).copy()
    full[3, :, 0::2] = 4
    full[0, :, 0] = 0
    full[0, :, 1] = 1
    rows = []
    for j in range(a.N):
        for s in a.SEEDS:
            cap = int(full[:, s-1, j].min())
            for t, k in (a.BASIC if extra else a.BASIC+a.REVERSE):
                for h, arm in enumerate(a.ARMS):
                    n = 5 if t == "head" else int(full[h, s-1, j])
                    if k:
                        c = min(k, cap)
                    elif t == "empty":
                        c = 0
                    elif t == "firstwave":
                        c = min(1, n)
                    else:
                        c = n
                    threshold = ([1, 3, 5, 2] if extra else [1, 2, 2, 4])[h]
                    ok = int(c >= threshold)
                    rows.append(dict(arm=arm, rule=t, item=j, k=k, seed=s, cards=c, available=n,
                                     em=ok, f1=1. if ok else .25, parsable=True,
                                     cut=c >= 6, prompt_tokens=26+c*8, completion_tokens=16 if c >= 6 else 3))
    return dict(rows=rows, clusters=group), full


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.full = synthetic()
        cls.second = synthetic(True)[0]
        strict = np.array([True]*73+[False]*48+[True]*22+[False]*157)
        changes = patch.multiple(a, CLUSTER_SHA=a.digest(cls.first["clusters"]),
                                 FULL_SHA=a.digest(cls.full.tolist()), BASE_SHA=a.digest([5]*300),
                                 strict_mask=lambda:strict)
        changes.start()
        cls.addClassCleanup(changes.stop)

    def test_exact(self):
        for v in ([0,0], [0,-1,2], [3,1,2,0], [0,-3,5,2,-4,4]):
            hits = sum(abs(sum(x*y for x,y in zip(signs,v))) >= abs(sum(v))
                       for signs in product((-1,1), repeat=len(v)))
            self.assertEqual(a.exact(v)[0], Fraction(hits, 2**len(v)))
        self.assertEqual(a.exact([1]*164), (Fraction(1, 2**163), 164))
        p = [Fraction(k,100) for k in (90,1,3,1)]
        self.assertEqual(a.holm(p), [Fraction(k,100) for k in (90,4,6,4)])

    def test_cluster_bootstrap(self):
        v = np.array([0,0,1,2,2,2])
        mask = np.ones(len(v),dtype=bool)
        with patch.object(a, "N", 6):
            d = a.Design(v, mask)
            x = np.arange(36).reshape(2,3,6) - 16
            stats = d.estimate(x)
        means = []
        for row in np.random.default_rng(20261221).integers(3,size=(10000,3)):
            select = np.concatenate([np.nonzero(v == q)[0] for q in row])
            means.append(x[:,:,select].mean()*100)
        np.testing.assert_allclose(stats["ci95"],np.percentile(means,[2.5,97.5]))

    def test_both(self):
        shuffled = list(self.first["rows"])
        random.Random(37).shuffle(shuffled)
        report = a.analyze(dict(self.first, rows=shuffled), self.second)
        self.assertEqual(report["design"]["holm_families"],
                         dict(primary=48, by_cap=48, grid=192, interaction=18))
        self.assertEqual(report["design"]["strict"]["n_clusters"], 79)
        self.assertEqual(len(report["means"]), (21+18+10)*4)
        self.assertEqual(report["capacity"][-1]["changed"], 149*3)
        self.assertEqual(report["capacity"][-1]["cards"], 3*(1+149*3+149*4))
        self.assertAlmostEqual(report["capacity"][1]["retention_pct"]["S"], 100*597/(300*8))
        pairs = {(v["answerer"],v["rule"],v["k"]):v for family in ("by_cap","primary","interaction")
                 for v in report[family] if (v["left"],v["right"])==("S","Posted")}
        self.assertEqual(pairs["main","by_cap",1]["em_pp"], 0)
        self.assertAlmostEqual(pairs["main","by_cap",2]["em_pp"], 100*298/300)
        self.assertAlmostEqual(pairs["main","by_cap",4]["em_pp"], 100*149/300)
        self.assertAlmostEqual(pairs["main","average",None]["em_pp"], 100*149/300)
        self.assertAlmostEqual(pairs["main","attenuation",None]["em_pp"], 100/300)
        self.assertAlmostEqual(pairs["main","transfer",None]["em_pp"], 50)
        self.assertEqual(pairs["extra_minus_main","full",0]["em_pp"], -50)
        self.assertEqual(v.verify(report),(196,330,306))
        self.assertNotIn('"item"', json.dumps(report, allow_nan=False))
        self.assertFalse(any("p_holm" in r for r in report["controls"]))
        self.assertEqual(next(r["cut"] for r in report["means"] if r["arm"]=="S" and r["rule"]=="full"), 900)


    def test_fixed_only(self):
        result = a.analyze(self.second, fixed_only=True)
        self.assertEqual(result["design"]["holm_families"], dict(primary=18,by_cap=24,grid=96))
        self.assertNotIn("head", [r["rule"] for r in result["means"]])

    def test_invalid(self):
        rows = self.first["rows"]
        with self.assertRaises(ValueError):
            a.index(rows[:-1], True)
        for first in [rows[1], dict(rows[0], item=True), dict(rows[0], em=2),
                      dict(rows[0], f1=float("nan")), dict(rows[0], private="forbidden")]:
            with self.assertRaises(ValueError):
                a.index([first]+rows[1:], True)
        bad = rows.copy()
        i = next(i for i,r in enumerate(rows) if r["k"]==4 and r["cards"]==3)
        bad[i] = dict(rows[i], cards=2)
        with self.assertRaisesRegex(ValueError, "wrong count"):
            a.index(bad, True)


if __name__ == "__main__":
    unittest.main()
