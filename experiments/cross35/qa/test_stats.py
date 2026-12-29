"""Synthetic tests for cross-dataset comparison. No model, external data or network."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import random
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze as a
import verify as v


def fixture(alternate=False,solo=True):
    labels=[i//(2 if alternate else 3) if i<240 else i-240+(120 if alternate else 80)
            for i in range(300)]
    rows,base=[],[]
    def record(arm,j,seed,rule,k,count,avail,ok):
        return dict(arm=arm,item=j,seed=seed,rule=rule,k=k,cards=count,available=avail,em=bool(ok),
                    f1=1. if ok else .25,cut=False,parsable=True,prompt_tokens=10+count,
                    completion_tokens=2+int(rule=="live"))
    for j in range(300):
        orig=j%5
        for rule in ("live","full"):
            base.append(record("base",j,0,rule,0,orig,orig,j%4==0))
        for seed in (1,2,3):
            if solo:
                base.append(record("Solo",j,seed,"long",0,0,0,(j+seed)%2==0))
            avail=[0 if j==0 else (j+seed)%9+extra for extra in (3,1,0)]
            for rule,k in a.CELLS:
                for h,arm in enumerate(a.ARMS):
                    n=orig if rule=="head" else avail[h]
                    count=min(k,*avail) if k else (0 if rule=="empty" else min(1,n) if rule=="firstwave" else n)
                    if rule=="full":
                        ok=(True,seed!=1,False)[h]
                    elif rule=="head":
                        ok=(seed==1,False,False)[h]
                    elif k:
                        ok=(k<=2,rule=="recent",False)[h]
                    elif rule=="empty":
                        ok=False
                    else:
                        ok=(j+seed+int(alternate)+h)%(2+h)==0
                    rows.append(record(arm,j,seed,rule,k,count,n,ok))
    random.Random(22).shuffle(rows)
    random.Random(23).shuffle(base)
    return dict(rows=rows,clusters=labels,baselines=base)


class Tests(unittest.TestCase):
    def test_exact_ties(self):
        for x in ([0,0],[1,1,-2,1],[1,-1,3,4,0],[3,2,-3,-4,-1]):
            count=sum(abs(sum(w*s for w,s in zip(x,signs)))>=abs(sum(x))
                      for signs in product((-1,1),repeat=len(x)))
            p=Fraction(count,2**len(x))
            self.assertEqual(a.exact(x)[0],p)
            hist={str(k):sum(abs(z)==k for z in x) for k in set(map(abs,x))}
            self.assertEqual(v.convolution(hist,sum(x),len(x),900),p)
        self.assertEqual(a.exact([1]*300)[0], Fraction(1,2**299))
        with self.assertRaises(ValueError):
            v.convolution({"2":3},1,3,900)
        with self.assertRaises(ValueError):
            a.exact([1.,0.])

    def test_cluster_draws(self):
        labels=np.array([0,0,0,1,2,3,3])
        x=np.arange(42).reshape(2,3,7)-11
        boot=a.resampling(labels,101)
        report,sums=a.estimate(x,labels,boot,100)
        expected=[]
        for draw in np.random.default_rng(20261221).integers(4,size=(101,4)):
            ids=np.concatenate([np.flatnonzero(labels==i) for i in draw])
            expected.append(100*x[:,:,ids].mean())
        np.testing.assert_allclose(report["ci95"],np.percentile(expected,[2.5,97.5]))
        np.testing.assert_array_equal(sums,[x[:,:,labels==i].sum() for i in range(4)])

    def test_full_and_public_checks(self):
        result=a.analyze(fixture(),fixture(True,False))
        wire=json.dumps(result,allow_nan=False)
        self.assertNotIn('"item":',wire)
        self.assertNotIn('"clusters":',wire)
        v.verify(json.loads(wire))
        hot,wiki=result["datasets"].values()
        self.assertEqual((hot["n_clusters"],wiki["n_clusters"]),(140,180))
        self.assertEqual((hot["n_baseline_rows"],wiki["n_baseline_rows"]),(1500,600))
        s=[r for r in hot["primary"] if r["left"]=="S" and r["right"]=="F-GS"]
        np.testing.assert_allclose([r["em_pp"]["delta"] for r in s],[100,200/3,50,50])
        self.assertEqual(s[1]["em_numerator_per_seed"],[0,300,300])
        self.assertEqual(s[2]["em_pp"]["ci95"],[50.,50.])
        self.assertEqual(s[2]["em_denominator"],14400)
        self.assertEqual(s[2]["f1_pp"]["delta"],37.5)
        self.assertEqual(s[2]["prompt_tokens"]["delta"],0)
        self.assertEqual(Fraction(wiki["grid"][0]["exact_holm"]),Fraction(96,2**179))
        for field in ("em_numerator","p_holm","exact_p","absolute_cluster_counts"):
            corrupted=deepcopy(result)
            corrupted["datasets"]["wiki"]["primary"][0][field]={"0":180} if field=="absolute_cluster_counts" else 0
            with self.assertRaises(ValueError):
                v.verify(corrupted)

    def test_fail_closed(self):
        data=fixture()
        base,_=a.baseline_rows(data["baselines"])
        rows=data["rows"]
        for bad in [rows[1:], [rows[1]]+rows[1:], [dict(rows[0],f1=float("nan"))]+rows[1:]]:
            with self.assertRaises(ValueError):
                a.index(bad,base)
        for rule in ("head","first","firstwave"):
            i=next(i for i,r in enumerate(rows) if r["rule"]==rule)
            broken=rows.copy()
            broken[i]=dict(rows[i],available=rows[i]["available"]+1)
            with self.assertRaises(ValueError):
                a.index(broken,base)
        with self.assertRaises(ValueError):
            a.baseline_rows(data["baselines"][:-1])
        with self.assertRaises(ValueError):
            a.clusters([1]*300)


if __name__=="__main__":
    unittest.main()
