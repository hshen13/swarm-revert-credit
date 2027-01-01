"""Synthetic checks and immutable anonymous release checks. No model data."""
import importlib.util
import json
from fractions import Fraction as F
from itertools import product,combinations
import unittest

if __package__:
    from . import bounds70 as b
else:
    import bounds70 as b


class Bounds(unittest.TestCase):
    def test_aggregates(self):
        r = b.report()
        self.assertEqual(r["shared_deep_questions_across_seeds"],4)
        json.dumps(r,allow_nan=False)
        self.assertIsNone(r["actual_sampling_probability"])
        self.assertIsNone(r["observed_reanswer_mae_difference"])
        self.assertIsNone(r["fixed_schedule_deep_count"])
        for name,d in (("hard",30),("rd",28)):
            a = r["comparisons"][name]
            p = a["pooled"]
            self.assertEqual((p["deep"],p["posts"],p["affected_questions"]),(d,43651,13))
            self.assertEqual(p["absolute_gap_max_by_root"],d/43651)
            self.assertLessEqual(p["equal_supported_questions_pooled_posts_max"],13/118)
            s = a["sampling"]
            self.assertEqual(s["distinct_marked_positions_lower_by_seed"],[8,10])
            self.assertEqual(s["rows"][-1]["ideal_independent_frames"],[1.,1.])
            self.assertEqual(s["rows"][0]["uniform_marginals_only"],[1/16,1.])

    def test_sample_design_on_synthetic_frame(self):
        path = "answer57/design.py"
        b.checked(path,b.CODE[path])
        spec=importlib.util.spec_from_file_location("_synthetic70",b.J/path)
        design=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(design)
        frame=[dict(question=q,cluster=q//2) for q in (0,1)]
        for m in range(1,17):
            args=dict(salt="01"*32,seeds=[1,2],ordinals=[0,1],readers_per_wave=m)
            result=design.design(frame,**args)
            p=result["plans"]
            self.assertEqual(p["fixed"],[x for x in p["natural"] if x["wave"]<4])
            self.assertEqual(result,design.design(frame[::-1],**args))
            self.assertEqual(len(p["natural"]),8*4*m)
            for i in range(0,len(p["natural"]),m):
                rows=p["natural"][i:i+m]
                self.assertEqual(len({x["reader"] for x in rows}),m)
                self.assertTrue(all(x["reader"] in range(16) for x in rows))
            inc=result["metadata"]["inclusion"]
            self.assertEqual(F(*inc["same_slot_across_arms_or_common_waves"]),F(m,16))
            self.assertEqual(F(*inc["distinct_pair_same_board_wave"]),F(m*(m-1),16*15))

    def test_em_gap_and_gate_counterexample(self):
        for f,s,a,x,y in product((0,1),repeat=5):
            for t in (f-a,s-a):
                diff=abs(f-x-t)-abs(f-y-t)
                self.assertLessEqual(abs(diff),int(x!=y))
        # Identical boards cannot differ under the required reused readout.
        # Separate stochastic samples would invalidate the deep-only bound.
        self.assertGreater(abs(abs(1-1)-abs(1-0)),0)

    def test_miss_and_slot_dependence(self):
        for m in (1,2,4):
            subsets=list(combinations(range(16),m))
            for d in range(17):
                avoided=sum(not any(i<d for i in s) for s in subsets)
                self.assertEqual(b.miss(d,m),F(avoided,len(subsets)))
        for m in range(1,17):
            for a,bn in product(range(17),repeat=2):
                self.assertLessEqual(b.miss(min(16,a+bn),m),b.miss(a,m)*b.miss(bn,m))
        # Four arms may all hit the same question, rollout, wave and reader.
        slots,l,u=b.hit([4],4,4,1)
        self.assertEqual((slots,l,u),(1,F(1,16),F(4,16)))
        self.assertLess(l,1-F(15,16)**4)

    def test_conservative_optimization(self):
        caps=[2,1,1]
        for total in range(3,7):
            states=[ds for ds in product(range(1,7),repeat=3)
                    if sum(ds)==total and sum(max(c,d) for c,d in zip(caps,ds))<=6]
            for m in (1,4,16):
                count,lo,hi=b.hit(caps,total,6,m)
                for ds in states:
                    distinct=sum((d+c-1)//c for c,d in zip(caps,ds))
                    self.assertLessEqual(count,distinct)
                    self.assertLessEqual(lo,1-b.miss(1,m)**distinct)
                    self.assertGreaterEqual(hi,1-b.miss(ds[0],m)*b.miss(ds[1],m)*b.miss(ds[2],m))
            e=b.envelope(caps,total,6,100,10)
            for ds in states:
                gap=sum(F(d,max(d,c)+2*c) for d,c in zip(ds,caps))/10
                self.assertLessEqual(float(gap),e["equal_supported_questions_pooled_posts_max"])

    def test_detect_changes_in_coverage(self):
        for field in ("rd","counts","incidence"):
            a,s,x=b.load()
            if field=="rd":a["depth"]["rd"]["questions"]-=1
            if field=="counts":s["summary"]["depth"]["hard"]["deep"]+=1
            if field=="incidence":x["questions"]["deep"]["per_seed"][0][0]+=1
            with self.assertRaises(ValueError):
                b.verify(a,s,x)
        for m in (0,17,True):
            self.assertRaises(ValueError,b.miss,1,m)


if __name__=="__main__":
    unittest.main()
