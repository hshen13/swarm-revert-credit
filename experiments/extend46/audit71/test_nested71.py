"""Released anonymous summaries, small synthetic frames and memory-only mutations."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
import unittest

if __package__:
    from . import nested71 as n
else:
    import nested71 as n


class TestNested(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = n.load()
        cls.report = n.check(*cls.data)

    def test_census_and_cost_units(self):
        self.assertIsNone(self.report["actual_draw_probability"])
        self.assertIsNone(self.report["observed_EM_MAE_gap"])
        self.assertIsNone(self.report["fixed_stop_exposure"])
        json.dumps(self.report,allow_nan=False)
        for mode,counts in (("hard",[9,7,9,5]),("rd",[8,7,8,5])):
            r = self.report["results"][mode]
            self.assertEqual(r["pooled_deep_questions"],13)
            self.assertEqual(sum(k["posts"] for k in r["arms"].values()),43651)
            for arm,d in zip(n.ARMS,counts):
                item = r["arms"][arm]
                self.assertEqual((item["posted_trajectories"],item["empty_trajectories"]),(1021,3))
                self.assertEqual(item["deep"],d)
                a,b,c = [item[k] for k in ("hypothetical_one_of_64","hypothetical_one_post_if_nonempty",
                                           "answer57_one_per_wave")]
                self.assertEqual(a["expected_deep_choices"],d/64)
                self.assertEqual(c["expected_deep_choices"],d/16)
                self.assertEqual(a["ratio_expected_deep_to_expected_posted"],c["ratio_expected_deep_to_expected_posted"])
                self.assertEqual(b["expected_posted_choices"],1021)
                for z in (a,b):
                    self.assertEqual(z["expected_HT_mass"],item["census_nested_mass"])
                    low,high=z["marginal_any_bounds"]
                    self.assertLessEqual(low,z["independent_any"])
                    self.assertLessEqual(z["independent_any"],high)
                    self.assertLessEqual(z["independent_at_least_two"],z["independent_any"])

    def test_joint_frame_independence(self):
        for mode,u,v in (("hard",19,2),("rd",20,1)):
            stats = self.report["results"][mode]["shared_wave"]
            self.assertEqual(stats["distinct_frames"],u+v)
            self.assertEqual(stats["distinct_positions"],u+2*v)
            first = stats["hypothetical_widths"][0]
            expected = 1-F(15,16)**u*F(14,16)**v
            self.assertEqual(first["independent_frames_any"],float(expected))
            self.assertEqual(first["uniform_frame_any_bounds"],[.125,1.])
            self.assertNotEqual(first["independent_frames_any"],float(1-F(15,16)**(u+2*v)))
            self.assertEqual(stats["hypothetical_widths"][-1]["independent_frames_miss"],0.)

    def test_small_independent_census(self):
        # Exhaust every joint choice in a synthetic population, including
        # one trajectory with no marked posts and unequal post counts.
        data = [(1,2,4,2,1),(1,2,5,1,1),(2,4,3,0,1)]
        out = n.one_choice(data,"posted")
        choices = list(product(range(4),range(5),range(3)))
        hits = [int(a<2)+int(b<1) for a,b,_ in choices]
        probs = [F(h,128*2) for h in hits]
        mean = sum(probs)/len(probs)
        var = sum((v-mean)**2 for v in probs)/len(probs)
        self.assertEqual(F(out["expected_HT_mass"]),mean)
        self.assertEqual(out["independent_HT_structural_variance"],float(var))
        self.assertEqual(out["independent_any"],sum(h>0 for h in hits)/len(hits))
        self.assertEqual(out["independent_at_least_two"],sum(h>=2 for h in hits)/len(hits))

    def test_renormalizing_selected_posts_differs_from_census(self):
        # One question with two supported rollouts. Three and six posts,
        # only one deep root on the shorter board. Discarding empty draws
        # changes the relative probability that the two trajectories enter.
        sampled,ht = [],[]
        for a,b in product(range(64),repeat=2):
            active = int(a<3)+int(b<6)
            if active:
                sampled.append(F(a==0,active))
            ht.append(F(64,2*3) if a==0 else F(0))
        truth = F(1,2*3)
        self.assertNotEqual(sum(sampled)/len(sampled),truth)
        self.assertEqual(sum(ht)/len(ht),truth)

    def test_unavailable_wave_allocation(self):
        # Both placements share an arm histogram but have different hit rates.
        out = n.wave_one([(2,4,15,2,1)])
        self.assertEqual(out["independent_frames_any_bounds"],[1-(15/16)**2,2/16])
        with self.assertRaises(ValueError):
            n.wave_one([(2,4,15,3,1)])

    def test_reject_corruptions(self):
        for kind in ("empty","paired","post","positive","collision","weights","reported","terminal"):
            m,e=deepcopy(self.data)
            hist=m["arms"]["F-CS"]["hist"]
            if kind=="empty":hist[0][1]+=1
            if kind=="paired":hist[-1][4]=2
            if kind=="post":hist[-1][2]-=1
            if kind=="positive":hist[0][-1]=True
            if kind=="collision":m["shared_positions"][0][-1]+=1
            if kind=="weights":e["pooled"]["rd"]["per_arm"]["S"]["posted_nested_mass"]="0"
            if kind=="reported":e["pooled"]["hard"]["ideal_hit"][3]=0
            if kind=="terminal":m["arms"]["R0"]["terminal"]["2"]+=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                n.check(m,e)


if __name__=="__main__":
    unittest.main()
