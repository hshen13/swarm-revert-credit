"""CPU probes for exact gradients, trigger semantics and independent closed forms."""
from itertools import product
import math
import unittest

import fit
import verify


class TestMechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = fit.inventory()

    def test_finite_difference(self):
        # No role-targeted baseline enters this numerical derivative.
        h = 1e-5
        for mode in fit.CONTEXTS:
            for a,b in ((-.675,.21),(.42,.83),(.7,-1.5),(0,0)):
                def value(u,v):
                    table = self.bank[mode,"Card"]
                    return fit.moments(table,fit.sigmoid(u),fit.sigmoid(v))["success"]
                dp = (value(a+h,b)-value(a-h,b))/(2*h)
                dq = (value(a,b+h)-value(a,b-h))/(2*h)
                for arm in fit.ARMS:
                    state = fit.moments(self.bank[mode,arm],fit.sigmoid(a),fit.sigmoid(b))
                    if arm in ("Team","Rerun"):
                        self.assertAlmostEqual(dp,state["g_router"],places=8)
                    self.assertAlmostEqual(dq,state["g_clerk"],places=8)

    def test_patterns(self):
        def r(name,arm,primary=1):
            return fit.pattern(name,arm,primary,1,1)[:3]
        self.assertEqual(r("sole","Card"),(1,.5,0))
        self.assertEqual(r("sole","EWR"),(1,.5,.5))
        self.assertEqual(r("sole","RD",0),(0,.5,-.5))
        self.assertEqual(r("irrelevant","RD"),(.5,.5,0))
        self.assertEqual(r("alias_good","EWR"),(1,1,0))
        self.assertEqual(r("exact_good","EWR"),(1,1,.5))
        self.assertEqual(r("exact_good","RD"),(1,1,0))
        self.assertEqual(r("exact_bad","RD"),(.5,0,.5))
        self.assertEqual(r("switch_good","RD",0),(0,1,0))
        self.assertEqual(r("switch_good","Rerun",0),(0,1,-1))
        self.assertEqual(r("switch_bad","EWR"),(1,0,0))
        self.assertEqual(r("switch_bad","Rerun"),(1,0,1))

    def test_independent_formula(self):
        grid = [0.0,.17,.49,.5,.93,1.]
        for mode,arm,p,q in product(fit.CONTEXTS,fit.ARMS,grid,grid):
            state = fit.moments(self.bank[mode,arm],p,q)
            ref = verify.reference(p,q,mode,arm)
            self.assertEqual(state.keys(),ref.keys())
            for key in state:
                self.assertTrue(math.isclose(state[key],ref[key],abs_tol=1e-12,rel_tol=0))


if __name__=="__main__":
    unittest.main()
