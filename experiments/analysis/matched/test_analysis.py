"""Synthetic CPU tests for the numerical matched-board analysis. No study inputs."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze as a


def synthetic():
    # Mimic unequal component sizes. The test fixture has no actual question labels.
    groups = np.repeat(np.arange(164), [1]*121+[4]*39+[3]*3+[14]).tolist()
    rows = []
    for j in range(a.N):
        for seed in a.SEEDS:
            avail = [0 if j==0 else (j+seed)%8+1+h for h in (3,2,0)]
            for rule,k in a.CELLS:
                for h,arm in enumerate(a.ARMS):
                    if rule=="full":
                        cards = avail[h]
                        correct = (True,seed!=1,False)[h]
                    elif rule=="empty":
                        cards,correct = 0,False
                    else:
                        cards = min(k,*avail)
                        correct = (k<=2,rule=="recent",False)[h]
                    rows.append(dict(rule=rule,k=k,arm=arm,seed=seed,item=j,cards=cards,
                                     available=avail[h],em=int(correct),f1=1. if correct else .25,
                                     prompt_tokens=50+seed+cards+2*h,completion_tokens=6,
                                     cut=0,parsable=1))
    return dict(rows=rows,clusters=groups)


class Methods(unittest.TestCase):
    def test_exact_against_all_assignments(self):
        for v in ([0,0,0],[3,1,-2,0],[1,-1],[2,2,4,0],[0,1,-3,2,8,-1]):
            hits = sum(abs(sum(s*x for s,x in zip(signs,v)))>=abs(sum(v))
                       for signs in product((-1,1),repeat=len(v)))
            self.assertEqual(a.exact(v),(Fraction(hits,2**len(v)),sum(x!=0 for x in v)))
        self.assertEqual(a.exact([1]*164),(Fraction(1,2**163),164))
        with self.assertRaises(ValueError):
            a.exact([1.0])

    def test_holm_ties_and_unsorted(self):
        p = [Fraction(x,100) for x in (90,1,3,1)]
        self.assertEqual(a.holm(p),[Fraction(x,100) for x in (90,4,6,4)])

    def test_cluster_bootstrap_matches_literal_draws(self):
        labels = np.array([0,0,0,1,2,2])
        d = np.arange(36,dtype=np.int64).reshape(2,3,6)-14
        w,den = a.resampling(labels,83)
        result,group = a.estimate(d,labels,(w,den),100)
        rng = np.random.Generator(np.random.PCG64(20261221))
        samples = []
        for i,draw in enumerate(rng.integers(3,size=(83,3))):
            ids = np.concatenate([np.flatnonzero(labels==x) for x in draw])
            self.assertEqual(len(ids),den[i])
            samples.append(100*d[:,:,ids].mean())
        np.testing.assert_array_equal(group,[d[:,:,labels==i].sum() for i in range(3)])
        np.testing.assert_allclose(result["ci95"],np.quantile(samples,[.025,.975]))
        self.assertGreater(len(set(den)),1)


class FullGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = synthetic()

    def test_order_units_matching_and_controls(self):
        data = self.fixture
        digest = sha256(json.dumps(data["clusters"],separators=(",",":")).encode()).hexdigest()
        shuffled = data["rows"].copy()
        random.Random(17).shuffle(shuffled)
        # Only the synthetic test replaces the published cluster digest.
        with patch.object(a,"CLUSTER_SHA",digest):
            out = a.analyze(dict(clusters=data["clusters"],rows=shuffled))
            original = a.index(data["rows"])
            permuted = a.index(shuffled)
            for name in original:
                np.testing.assert_array_equal(original[name],permuted[name])
        self.assertEqual([len(out[k]) for k in ("means","pooled_means","primary","grid","controls")],
                         [54,3,6,48,6])
        self.assertNotIn('"item":',json.dumps(out,allow_nan=False))
        self.assertNotIn('"clusters":',json.dumps(out))
        self.assertNotIn("p_holm",out["controls"][0])
        self.assertEqual(out["controls"][0]["em_pp"]["per_seed"],[100.]*3)
        self.assertEqual(out["controls"][1]["em_pp"]["per_seed"],[0.,100.,100.])
        self.assertEqual(out["controls"][3]["em_pp"]["delta"],0)
        np.testing.assert_allclose([r["em_pp"]["delta"] for r in out["primary"]],
                                   [50,25,25,50,125/3,25/3])
        p = out["primary"][0]
        self.assertEqual(p["em_numerator"],7200)
        self.assertEqual(p["em_denominator"],14400)
        self.assertEqual(p["f1_pp"]["delta"],37.5)
        self.assertEqual(p["prompt_tokens"]["delta"],-4)
        self.assertEqual(p["em_pp"]["ci95"],[50.,50.])
        self.assertEqual(Fraction(p["exact_holm"]),Fraction(6,2**163))
        self.assertEqual(Fraction(out["grid"][0]["exact_holm"]),Fraction(48,2**163))
        self.assertEqual(out["pooled_means"][0]["n"],14400)
        for row in out["means"]:
            if row["k"]:
                self.assertEqual(row["cards_total"]+row["shortfall_total"],900*row["k"])
                self.assertEqual(row["own_shortfall_total"]+row["matching_shortfall_total"],
                                 row["shortfall_total"])
        first = [r for r in out["means"] if r["rule"]=="first" and r["k"]==8]
        self.assertEqual(len({r["cards_total"] for r in first}),1)
        self.assertGreater(first[0]["matching_shortfall_total"],0)

    def test_fail_closed(self):
        rows=self.fixture["rows"]
        with self.assertRaises(ValueError):
            a.clusters(self.fixture["clusters"])
        with self.assertRaises(ValueError):
            a.index(rows[:-1])
        for first in [dict(rows[1]),dict(rows[0],em=2),dict(rows[0],f1=float("nan")),
                      dict(rows[0],prompt_tokens=-1),dict(rows[0],seed=False)]:
            with self.assertRaises(ValueError):
                a.index([first]+rows[1:])
        broken = list(rows)
        i = next(i for i,r in enumerate(rows) if r["k"]==8 and r["cards"]>1)
        broken[i] = dict(rows[i], cards=rows[i]["cards"]-1)
        with self.assertRaisesRegex(ValueError,"cardinality"):
            a.index(broken)


if __name__=="__main__":
    unittest.main()
