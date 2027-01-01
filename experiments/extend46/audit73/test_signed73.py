"""Run from extend46 with python -B -m unittest audit73.test_signed73."""
from itertools import product
from math import fsum
import unittest
try:
    from . import signed73 as s
except ImportError:
    import signed73 as s


def batch(step, deltas):
    values = [v for v in deltas if v]
    n = len(values)
    row = dict(changed=n, affected_questions=n, affected_rollouts=n,
               gt_1em3=sum(abs(v) > .001 for v in values), sum_abs=fsum(map(abs,values)),
               sum_signed=fsum(values))
    s.valid(row, len(deltas))
    return dict(step=step, stats={s.X:row}, counts=dict(hard_sign_flips=0))


class TestSigned(unittest.TestCase):
    def test_boundary(self):
        c = batch(1, [.001, -.001, -.002, .1])
        out = s.contrast([c], s.X)
        self.assertEqual((out["changed"], out["gt_1em3"]), (4,2))
        self.assertAlmostEqual(out["positive_mass"], .101)
        self.assertAlmostEqual(out["negative_mass"], .003)
        self.assertAlmostEqual(out["small_mass_upper"], .002)
        for k,v in (("gt_1em3",5),("gt_1em3",0),("sum_signed",1),
                    ("sum_abs",float("nan")),("changed",True)):
            with self.assertRaises(ValueError):
                s.valid({**c["stats"][s.X],k:v},4)

    def test_empty(self):
        z = s.contrast([batch(3,[0.,0.])],s.X)
        self.assertIsNone(z["root_event"]["max_share_upper"])
        self.assertIsNone(z["gt_1em3_abs_share_lower"])

    def test_duplicate_first(self):
        a = [[batch(i+1,[.5]) for i in range(8)] for _ in range(4)]
        self.assertEqual(len(s.combine(a,True)),29)
        self.assertEqual(len(s.combine(a,False)),32)
        a[2][0] = batch(1,[-.5])
        with self.assertRaises(ValueError):
            s.combine(a,True)

    def test_repeats_and_bounds(self):
        # The same two questions each recur twice with variable signs.
        for vals in product((0.,.001,-.02,.15),repeat=4):
            cells = [batch(1,vals[:2]),batch(1,vals[2:])]
            z = s.contrast(cells,s.X)
            total = fsum(map(abs, vals))
            strict = fsum(abs(v) for v in vals if abs(v)>.001)
            if total:
                self.assertLessEqual(z["gt_1em3_abs_share_lower"], strict/total+1e-12)
                self.assertGreaterEqual(z["root_event"]["max_share_upper"],max(map(abs,vals))/total)
                self.assertEqual(z["question"]["units_needed_for_half_lower"],1)
            lo,hi = z["signed_sum_after_any_one_question_removed"]
            for i in (0,1):
                self.assertTrue(lo <= fsum(vals[i::2]) <= hi)
            m = [{"all":{"questions":{s.X+"_gt_1em3":c["stats"][s.X]["gt_1em3"]}}} for c in cells]
            exact = sum(any(vals[i::2]) for i in (0,1))
            count = sum(any(abs(x)>.001 for x in vals[i::2]) for i in (0,1))
            lo,hi = s.coverage(cells,m,s.X,exact)["gt_1em3_bounds"]
            self.assertTrue(lo <= count <= hi)

    def test_pins(self):
        with self.assertRaises(ValueError):
            s.read(s.SEEDS[0][0],"0"*64)

    def test_accepted_public_summaries(self):
        r = s.report()
        full = r["pooled"]["all_batches"]
        once = r["pooled"]["shared_first_once"]
        self.assertEqual((full["roots"],once["roots"]),(63486,60615))
        for target in ("all_batches","shared_first_once"):
            c = r["pooled"][target]["contrasts"]
            for k in s.LABELS:
                self.assertEqual(c[k]["changed"],sum(t[target]["contrasts"][k]["changed"]
                                                      for t in r["seeds"].values()))
                self.assertGreater(c[k]["gt_1em3_abs_share_lower"],.99)
            self.assertAlmostEqual(c[s.Y]["sum_signed"]-c[s.X]["sum_signed"],c[s.I]["sum_signed"])
            self.assertEqual(c[s.I]["positive"]+c[s.I]["negative"],c[s.I]["changed"])
        self.assertEqual([once["contrasts"][k]["gt_1em3"] for k in s.LABELS],[1321,1309,82])
        self.assertEqual([z["shared_first_once"]["contrasts"][s.I]["sum_signed"]>0
                          for z in r["seeds"].values()],[False,True,True])


if __name__ == "__main__":
    unittest.main()

