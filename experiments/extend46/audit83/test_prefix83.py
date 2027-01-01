"""Local synthetic tests. Exhaustive prefix tree, no model inputs."""
from pathlib import Path
from itertools import product,permutations
from math import log,isclose
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefix83 import prefixes,filtered,measure

class TestPrefix(unittest.TestCase):
    def test_union(self):
        # Under a fair coin the depth-three code space is finite. Enumerate every leaf.
        paths=((0,),(0,1),(0,1,0),(0,0),(1,0),(1,1,0))
        leaves=list(product(range(2),repeat=3))
        for mask in product((False,True),repeat=len(paths)):
            a,b,meta=filtered(paths,mask,[[-log(2)]*len(p) for p in paths])
            keep=[p for p,on in zip(paths,mask) if on]
            truth=sum(any(x[:len(p)]==p for p in keep) for x in leaves)/len(leaves)
            self.assertAlmostEqual(b[1],truth)
            self.assertAlmostEqual(a[1],sum(2**(-len(p)) for p in keep))
            self.assertLessEqual(b[1],a[1])
            self.assertEqual(meta[1][1],0)
    def test_gate_precedes_filter(self):
        a,b,m=filtered([(4,),(4,1)],[False,True],[[log(.8)],[log(.8),log(.5)]])
        self.assertAlmostEqual(b[1],.4)
        self.assertAlmostEqual(b[0],.8)
        self.assertEqual(a[1],b[1])
        self.assertEqual(m[1],(0,0.))
    def test_order(self):
        paths=((1,),(1,2),(1,2,3))
        for seq in permutations(paths):
            a,b,m=filtered(seq,[True]*3,[[log(.9)]*len(p) for p in seq])
            self.assertEqual(len(prefixes(seq)),3)
            self.assertEqual(m[1][0],2)
            self.assertAlmostEqual(b[1],.9)
            self.assertEqual(measure(1-a[1],1-b[1])['flip'],1)
    def test_drift(self):
        a,b,m=filtered([(7,),(7,9)],[True,True],[[-.02],[-.03,-.004]])
        self.assertAlmostEqual(m[1][1],.01)
        self.assertAlmostEqual(b[1],.9801986733067553)
    def test_zeros(self):
        self.assertEqual(measure(0,1)['gained'],1)
        self.assertEqual(measure(-2,0)['flip'],0)
        self.assertEqual(measure(1,0)['lost'],1)
        self.assertEqual(measure(.3,-.5)['diff'],.8)
    def test_reject_duplicate(self):
        with self.assertRaises(AssertionError):prefixes([(1,),(1,)])
    def test_reject_bad_log(self):
        for e in [float('nan'),float('inf'),float('-inf'),1.]:
            with self.assertRaises(AssertionError):filtered([(1,)],[True],[[e]])
    def test_wrong_length(self):
        with self.assertRaises(AssertionError):filtered([(1,2)],[True],[[0.]])
    def test_empty(self):
        with self.assertRaises(AssertionError):filtered([],[],[])
        self.assertEqual(filtered([(1,)],[False],[[0.]])[1][1],0)
if __name__=='__main__':unittest.main()
