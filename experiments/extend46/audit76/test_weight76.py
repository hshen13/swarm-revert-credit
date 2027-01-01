"""Independent algebra checks and in-memory negative controls, no model run."""
from copy import deepcopy
from itertools import product
from math import fsum
from pathlib import Path
import sys,unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import weight76 as w


def artificial(expected):
    """A deliberately fictitious report satisfying inequalities only.
    A legal result of verify_server is necessary, not sufficient, for replay.
    """
    def mock(z):
        c={k:z[k] for k in ("episodes","empty","roots",*w.FLAGS)}
        c["contrasts"]={k:dict(root_mean=t["root_mean"],mean=t["signed_sum"]/(12*c["episodes"]),
                  abs_mean=t["absolute_sum"]/(12*c["episodes"])) for k,t in z["contrasts"].items()}
        return c
    return dict(runs={h:dict(stats=mock(v)) for h,v in expected["runs"].items()},
                seeds={s:mock(v) for s,v in expected["seeds"].items()},pooled=mock(expected["pooled"]))


class TestBounds(unittest.TestCase):
    def assertInside(self,x,interval):
        self.assertGreaterEqual(x+1e-12,interval[0])
        self.assertLessEqual(x-1e-12,interval[1])

    def test_all_small_signed_arrangements(self):
        for sizes in product(range(2,7),repeat=3):
            for xs in product((-0.7,-0.125,0,0.4),repeat=3):
                a,b=w.credits(fsum(map(abs,xs)),fsum(xs),max(sizes))
                self.assertInside(fsum(x/n for x,n in zip(xs,sizes)),a)
                self.assertInside(fsum(abs(x)/n for x,n in zip(xs,sizes)),b)

    def test_bad_credit_inputs(self):
        for args in ((1,2,64),(1,0,1),(-1,0,2),(float("nan"),0,3),(1,float("inf"),3)):
            with self.assertRaises(ValueError):w.credits(*args)

    def test_all_small_event_arrangements(self):
        for tail in (1,2):
            options=[(n,k) for n in range(7) for k in range(1+max(0,n-tail))]
            for boards in product(options,repeat=3):
                hits=sum(k for n,k in boards)
                occupied=sum(k>0 for n,k in boards)
                lim=max(n for n,k in boards)
                avg=fsum(k/n for n,k in boards if n)
                self.assertInside(avg,w.event_bound(hits,occupied,lim,tail))
                self.assertInside(avg,w.event_bound(hits,3,lim,tail))

    def test_bad_capacity(self):
        for args in ((1,0,64,2),(2,1,3,2),(9,4,3,1),(0.5,1,3,2)):
            with self.assertRaises(ValueError):w.event_bound(*args)

    def test_example(self):
        v=w.example()
        for k in w.KEYS:
            a,b=v["mean_by_assignment"][k]
            self.assertLess(a*b,0)
        for x,y,z in zip(*(v["changed_root_deltas"][k] for k in w.KEYS)):
            self.assertAlmostEqual(y-x,z)

    def test_intersection(self):
        with self.assertRaises(ValueError):w.intersect([.02,.1],[.12,.14])

    def test_ledger_only(self):
        with self.assertRaises(ValueError):w.store()("audit76/extra")


class TestRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref=w.report()
        cls.fake=artificial(cls.ref)

    def test_full_denominator(self):
        z=self.ref["pooled"]
        self.assertEqual((z["episodes"],z["roots"],z["empty"]),(8192,84061,20))
        self.assertEqual([z[k] for k in w.FLAGS],[66,64,65])
        for k,n in zip(w.KEYS,(1660,1650,171)):
            self.assertEqual(z["contrasts"][k]["fraction_episodes_with_changed_root"]*8192,n)

    def test_shared_first(self):
        v=self.ref["common_once_counts"]
        self.assertEqual([v[k] for k in ("roots","batches","hard_roots","rd_roots","hard_pairs","rescued_pairs",*w.FLAGS)],
                         [80263,116,4182,4123,5020,70,60,58,62])
        self.assertEqual([v["contrasts"][k]["changed"] for k in w.KEYS],[2110,2095,179])
        for k,n in zip(w.KEYS,(152.3696036290475,155.3323295836578,2.9627259546103155)):
            self.assertAlmostEqual(v["contrasts"][k]["sum_signed"],n,places=11)

    def test_histogram(self):
        a=self.ref["exact_first_two_deep"]
        self.assertAlmostEqual(a["S"]["hard_deep"],0.00042320001734457276,places=13)
        self.assertAlmostEqual(a["R0"]["rd_deep"],0.000548196192855938,places=13)
        for v in a.values():self.assertGreaterEqual(v["hard_deep"],v["rd_deep"])

    def test_different_denominators(self):
        a=self.ref["pooled"]["events"]
        self.assertEqual(a["hard_deep"]["episodes_with_event"],[62,62])
        self.assertEqual(a["rd_deep"]["episodes_with_event"],[60,60])
        for k,l in zip(w.FLAGS,(19,19,10)):
            self.assertEqual(self.ref["pooled_by_question"][k]["questions"],l)

    def test_outer_limits(self):
        self.assertTrue(w.verify_server(self.fake,self.ref))
        self.assertTrue(w.verify_server(self.fake,self.ref,cap64=True))
        for entry in self.ref["pooled"]["contrasts"].values():
            for field in ("mean","abs_mean"):
                lo,hi=entry[field]
                a,b=entry[field+"_if_cap64"]
                self.assertTrue(lo-1e-13<=a<=b<=hi+1e-13)

    def test_forged_ledger(self):
        f=deepcopy(self.fake)
        f["seeds"]["2"]["empty"]+=1
        with self.assertRaises(ValueError):w.verify_server(f,self.ref)

    def test_swapped_policies(self):
        f=deepcopy(self.fake)
        f["runs"]["S-s4"],f["runs"]["RD-s4"]=f["runs"]["RD-s4"],f["runs"]["S-s4"]
        with self.assertRaises(ValueError):w.verify_server(f,self.ref)

    def test_impossible_weight(self):
        for field in ("mean","abs_mean","root_mean"):
            f=deepcopy(self.fake)
            f["pooled"]["contrasts"][w.X][field]=100.
            with self.assertRaises(ValueError):w.verify_server(f,self.ref)

    def test_false_pooled_sum(self):
        f=deepcopy(self.fake)
        f["pooled"]["contrasts"][w.Y]["abs_mean"]*=1.01
        with self.assertRaises(ValueError):w.verify_server(f,self.ref)

    def test_bad_interaction(self):
        f=deepcopy(self.fake)
        f["runs"]["RD-s1"]["stats"]["contrasts"][w.I]["mean"]+=1e-6
        with self.assertRaises(ValueError):w.verify_server(f,self.ref)

if __name__=="__main__":unittest.main()
