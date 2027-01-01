"""Independent exhaustive checks on short synthetic boards."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ranks82 as r

class Rank(unittest.TestCase):
    def test_no_posts(self):
        a=Counter(r.partition([],[],[]))
        self.assertEqual((a['empty'],a['energy'],a['within'],a['reader_pairs']),(1,0,0,0))
    def test_single_post(self):
        a=Counter(r.partition([0],[2],[0]))
        self.assertEqual((a['within'],a['energy'],a['eligible']),(0,4,0))
    def test_same_reader(self):
        a=Counter(r.partition([-1,1],[1,-1],[3,3]))
        self.assertEqual((a['same_reader_flip'],a['same_reader_within'],a['eligible']),(1,8,0))
    def test_uniform(self):
        a=Counter(r.partition([-1,0],[1,2],[0,1]))
        self.assertEqual((a['uniform'],a['within'],a['reader_stable'],a['sign_flip']),(8,0,1,1))
    def test_near_zero(self):
        a=Counter(r.partition([-.0001,0],[.5,-.5],[1,2]))
        self.assertEqual((a['reader_flip'],a['reader_strict']),(1,0))
    def test_role(self):
        call=dict(prompt_tokens=10,completion_tokens=5)
        t=Counter()
        for val in (0,-.5,1):r.exposure(t,'posted',val,call)
        self.assertEqual(tuple(t[k] for k in ['posted','posted_active','posted_neg','posted_prompt','posted_completion']),
                         (3,2,1,20,10))
    def test_invalid(self):
        with self.assertRaises(AssertionError):r.partition([1],[0],[])
        with self.assertRaises(AssertionError):r.partition([float('nan')],[0],[0])
    def test_exhaustive(self):
        vals=list(product((-1,0,1),repeat=3))
        for before,after in product(vals,vals):
            a=Counter(r.partition(before,after,[1,1,2]))
            delta=[F(b-a) for a,b in zip(before,after)]
            mean=sum(delta)/3
            self.assertAlmostEqual(a['within'],float(sum((d-mean)**2 for d in delta)))
            self.assertAlmostEqual(a['reader_within'],float(sum((delta[i]-delta[2])**2 for i in (0,1))/3))
            ranks=[(before[i]-before[2],after[i]-after[2]) for i in (0,1)]
            self.assertEqual(a['reader_flip'],sum((x>0>y or x<0<y) for x,y in ranks))
            self.assertEqual(a['reader_split'],sum(x==0 and y!=0 for x,y in ranks))
            self.assertEqual(a['reader_tie'],sum(x!=0 and y==0 for x,y in ranks))
    def test_unequal_boards(self):
        vals=r.total([r.partition([-1,1],[1,-1],[0,1]),r.partition([1],[1],[1]),r.partition([],[],[])])
        self.assertEqual((vals['episodes'],vals['within_board'],vals['reader_flip'],vals['energy']),(3,4.,1,8))
if __name__=='__main__':unittest.main()
