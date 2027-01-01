"""Synthetic, CPU-only tests for paired source-to-target contrasts."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
import random
import unittest
from unittest.mock import patch

import numpy as np
import compare as c


def labels(name):
    width=2 if name=="hotpot" else 3
    return [i//width for i in range(300)]


def mock_pins():
    return {n:sha256(json.dumps(labels(n),separators=(",",":")).encode()).hexdigest()
            for n in ("hotpot","wiki")}


def fixture(name,target):
    rows=[]
    for j in range(300):
        for seed in (1,2,3):
            avail=[(j+seed)%9+d+int(target) for d in (1,2,0)]
            for rule,k in c.qa.CELLS:
                for h,arm in enumerate(c.qa.ARMS):
                    n=(j%5 if rule=="head" else avail[h])
                    cards=min(k,*avail) if k else 0 if rule=="empty" else min(2,n) if rule=="firstwave" else n
                    if rule=="live":
                        success=target  # A common improvement gives no method interaction.
                    elif rule in ("own","firstwave","full"):
                        success=target and arm!="F-GS"
                    elif rule=="head":
                        success=target and arm=="S" and seed==1
                    elif rule=="empty":
                        success=False
                    else:
                        success=target and (k<=2,rule=="recent",False)[h]
                    rows.append(dict(rule=rule,k=k,arm=arm,item=j,seed=seed,cards=cards,available=n,
                                     prompt_tokens=500+cards,completion_tokens=8,cut=False,parsable=True,
                                     em=int(success),f1=1. if success else 0.25))
    random.Random(7+int(target)).shuffle(rows)
    return dict(rows=rows,clusters=labels(name))


class TrainingChange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch=patch.dict(c.PINS,mock_pins())
        cls.patch.start()
        cls.addClassCleanup(cls.patch.stop)
        cls.source=fixture("hotpot",False)
        cls.target=fixture("hotpot",True)
        cls.result=c.analyze(cls.source,cls.target,fixture("wiki",False),fixture("wiki",True))

    def test_interaction_and_direct_change(self):
        hot=self.result["datasets"]["hotpot"]
        rows=[r for r in hot["interaction"] if (r["left"],r["right"])==("S","F-GS")]
        self.assertEqual([r["rule"] for r in rows],list(c.ENDPOINTS))
        np.testing.assert_allclose([r["em_pp"]["delta"] for r in rows],[100,50,50,0,200/3])
        self.assertEqual(rows[-1]["em_numerator_per_seed"],[0,300,300])
        self.assertEqual(rows[1]["em_numerator"],7200)
        self.assertEqual(rows[1]["em_denominator"],14400)
        self.assertEqual(rows[1]["f1_pp"]["delta"],37.5)
        self.assertEqual(rows[1]["prompt_tokens"]["delta"],0.)
        self.assertEqual(rows[3]["p_two_sided"],1.)
        self.assertEqual(rows[3]["em_pp"]["ci95"],[0.,0.])
        for r in hot["direct"]:
            if r["rule"]=="live":
                self.assertEqual(r["em_pp"]["delta"],100.)
                self.assertEqual(Fraction(r["exact_holm"]),Fraction(6,2**149))
                self.assertEqual(Fraction(r["exact_holm_30"]),Fraction(30,2**149))
        self.assertTrue(all(row["target_more"]>0 for row in hot["card_match"]))

    def test_paired_before_resampling(self):
        # Identical, nonconstant source and target gaps cancel on every draw.
        x=deepcopy(self.target)
        for r in x["rows"]:
            if r["rule"]=="full" and r["arm"]=="S":
                r["em"]=int(r["item"]%11<6)
        out=c.dataset("hotpot",x,x)
        self.assertGreater(out["interaction"][0]["source_em_pp"],0.)
        for r in out["interaction"]+out["direct"]:
            self.assertEqual(r["em_pp"]["ci95"],[0.,0.])
            self.assertEqual(r["absolute_cluster_counts"],{"0":150})
            self.assertEqual(r["p_two_sided"],1.)

    def test_literal_cluster_draw(self):
        labels=np.array([0,0,0,1,2,2,3])
        boot=c.qa.resampling(labels,151)
        rng=np.random.default_rng(17)
        effects=rng.integers(-1,2,size=(2,16,3,3,7))
        s,t=({key:arr for key in c.METRICS} for arr in effects)
        item=c.contrast(s,t,"average","S","F-GS",labels,boot)
        interaction=(effects[1,:,0]-effects[0,:,0])-(effects[1,:,2]-effects[0,:,2])
        direct=[]
        for draw in np.random.default_rng(20261221).integers(4,size=(151,4)):
            ids=np.concatenate([np.flatnonzero(labels==x) for x in draw])
            direct.append(100*interaction[:,:,ids].mean())
        np.testing.assert_allclose(item["em_pp"]["ci95"],np.percentile(direct,[2.5,97.5]))
        self.assertEqual(item["em_numerator"],int(interaction.sum()))

    def test_public_roundtrip(self):
        wire=json.dumps(self.result,allow_nan=False)
        self.assertNotIn('"item":',wire)
        self.assertNotIn('"clusters":',wire)
        c.audit(json.loads(wire))
        for key,value in [("exact_p","1"),("exact_holm_30","1"),("em_numerator",0),
                          ("absolute_cluster_counts",{"0":150})]:
            bad=json.loads(wire)
            bad["datasets"]["hotpot"]["interaction"][0][key]=value
            with self.assertRaises(ValueError):
                c.audit(bad)

    def test_input_errors(self):
        rows=self.target["rows"]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            c.get_table(dict(self.target,rows=[rows[1]]+rows[1:]))
        with self.assertRaises(ValueError):
            c.get_table(dict(self.target,rows=rows[:-1]))
        with self.assertRaisesRegex(ValueError,"components differ"):
            c.dataset("hotpot",self.source,dict(self.target,clusters=labels("wiki")))
        with self.assertRaisesRegex(ValueError,"index"):
            c.dataset("wiki",self.source,self.target)
        wrong=[dict(r,cards=r["cards"]+1,available=r["available"]+1) if r["rule"]=="head" else r for r in rows]
        with self.assertRaisesRegex(ValueError,"initial board counts differ"):
            c.dataset("hotpot",self.source,dict(self.target,rows=wrong))


if __name__=="__main__":
    unittest.main()
