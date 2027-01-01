"""Immutable two-seed regression and synthetic anonymous histograms only."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from unittest.mock import patch
import unittest

if __package__:
    from . import checkprefix72 as m
else:
    import checkprefix72 as m


def synthetic(rows):
    """Rows are generated bitmasks in memory. No use of actual identifiers."""
    masks=[dict(Counter(format(x,"04b") for x in row)) for row in rows]
    history=[]
    for k in range(2,len(rows)+1):
        seed_counts=[0]*(k+1)
        run_counts=[0]*(4*k+1)
        same=0
        for events in zip(*rows[:k],strict=True):
            seed_counts[sum(bool(x) for x in events)]+=1
            run_counts[sum(bin(x).count("1") for x in events)]+=1
            shared=15
            for event in events:
                shared&=event
            same+=bool(shared)
        history.append(dict(number_of_seeds=seed_counts,number_of_runs=run_counts,
                            every_seed=seed_counts[-1],every_seed_same_arm=same,
                            per_seed=[m.histogram(mask) for mask in masks[:k]]))
    return masks,history


class PrefixTests(unittest.TestCase):
    def test_immutable_summary(self):
        report=m.verify(2)
        prior=m.old.verify()
        self.assertEqual(report["status"],"checked")
        self.assertEqual(report["per_seed"],prior["per_seed"])
        self.assertEqual(report["first"],prior["first"])
        for label,v in prior["questions"].items():
            q=report["questions"][label]
            self.assertEqual(q["per_seed"],[v["seed1"],v["seed2"]])
            self.assertEqual((q["union"],q["every_seed"],q["every_seed_same_arm"]),
                             (v["either"],v["both"],v["same_arm"]))
        self.assertEqual(report["questions"]["deep"]["moved_from_each_prior_bin"],[6,4])

    def test_five_prefixes(self):
        rows=[[0]*80+[15]*16+[1<<((x+i)%4) if x%(i+2) else 0 for x in range(32)] for i in range(5)]
        masks,s=synthetic(rows)
        for k in range(2,6):
            q=m.moments(s[k-2],[m.histogram(z) for z in masks[:k]],s[k-3] if k>2 else None)
            self.assertEqual(q["every_seed_same_arm"],16)
            self.assertEqual(q["union"],128-s[k-2]["number_of_seeds"][0])
            self.assertTrue(m.feasible(masks[:k],s[:k-1]))

    def test_same_margins_but_impossible_shared_arm(self):
        # All observed events use just arm 1 in each seed. Every common
        # question must therefore have a common arm, despite coarse bounds.
        rows=[[1]*20+[0]*108,[1]*15+[0]*113]
        masks,s=synthetic(rows)
        s[0]["every_seed_same_arm"]=10
        m.moments(s[0],[m.histogram(z) for z in masks],None)
        with self.assertRaises(ValueError):
            m.feasible(masks,s)

    def test_prefix_constraints_survive_extra_seed(self):
        # A final count compatible with one pair of marginals can still
        # violate a cumulative report once the earlier prefix is fixed.
        masks,s=synthetic([[1]*30+[0]*98,[1]*30+[0]*98,[0]*30+[1]*30+[0]*68])
        self.assertTrue(m.feasible(masks,s))
        self.assertEqual(m.transition([98,0,30],[68,30,30,0]),[30,0,0])
        self.assertRaises(ValueError,m.transition,[98,0,30],[68,10,50,0])
        s[0]["every_seed_same_arm"]=29
        self.assertRaises(ValueError,m.feasible,masks,s)

    def test_reject_bad_first_batch(self):
        raw=m.v.fetch("evidence/audit69/across-musique-through-s2.json")
        pair=m.pairs.one(2)
        ov=m.v.fetch("evidence/audit62/overlap-musique-4-s2.json")
        base=raw["first"][1]
        for key in ("changed_both","different_with_restoration","opposite","different","roots"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                m.first_checks(dict(base,**{key:base[key]+1}),pair,ov)
        ov["runs"]["RD-s2"]["counts"]["recursive"]["first"]+=1
        self.assertRaises(ValueError,m.first_checks,base,pair,ov)

    def test_bad_coverage(self):
        raw=m.v.fetch("evidence/audit69/across-musique-through-s2.json")["questions"]["deep"]
        for key in ("number_of_seeds","number_of_runs"):
            for value in (True,-1,128):
                wrong=deepcopy(raw)
                wrong[key][0]=value
                self.assertRaises(ValueError,m.moments,wrong,raw["per_seed"],None)
        for mask in ({"0000":127},{"0020":128},{"0000":128,"1010":False}):
            self.assertRaises(ValueError,m.histogram,mask)

    def test_packet_commitment(self):
        original=m.v.fetch("audit69/seed2.json")
        with patch.object(m.v,"attest",return_value=original["summary"]):
            m.seed_release(2,original,original["files"])
            for field,value in (("seed",3),("status","waiting"),("missing",["x"]),
                                ("commitment","0"*64),("files",{}),("summary",{})):
                with self.subTest(field=field),self.assertRaises(ValueError):
                    m.seed_release(2,dict(original,**{field:value}),original["files"])

    def test_incomplete_and_alternate_directory(self):
        with patch.object(m.v,"attest",side_effect=AssertionError):
            s=m.verify(5,release_dir="audit72/test",releases={4:"audit72/other/seed4.json"},preflight=True)
            self.assertEqual(s["status"],"incomplete")
            self.assertIn("audit72/other/seed4.json",s["missing"])
            self.assertIn("audit72/test/seed5.json",s["missing"])
            out=io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(m.cli(["3","--release","3=audit72/test/seed3.json","--preflight"]),2)
            self.assertEqual(json.loads(out.getvalue())["status"],"incomplete")
        for bad in (True,1,6):
            self.assertRaises(ValueError,m.verify,bad)


if __name__=="__main__":
    unittest.main()
