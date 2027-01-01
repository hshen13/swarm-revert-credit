"""Scripted fixtures only."""
from collections import Counter
from pathlib import Path
import sys,unittest,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reassign81 as r
import mini81 as m
import native81 as n

def card(d,s,i=0,hit=False):return (d,s,1+i%2,i,20+i,10+i,hit)
def table(vals,src):return Counter(r.tally([card(d,s,i) for i,(d,s) in enumerate(vals)],src))

class Actions(unittest.TestCase):
    def test_empty(self):
        z=table([],[])
        self.assertEqual((z['episodes'],z['empty'],z['l1_per_board']),(1,1,0))
        v=table([(.25,.5)],[0])
        self.assertEqual((v['moved'],v['shifted'],v['nonzero_difference']),(0,0,1))
    def test_direction(self):
        self.assertEqual(r.ring('e',[2,7,1,45]),[3,2,0,1])
        for count in range(2,97):
            p=r.ring('test',list(range(count)))
            seq=set()
            j=0
            for _ in p:seq.add(j);j=p[j]
            self.assertEqual((len(seq),j),(count,0))
    def test_silent_source(self):
        z=table([(.25,.25),(.25,.25)],[1,0])
        self.assertEqual((z['moved'],z['shifted'],z['flips']),(2,0,0))
    def test_cancellation(self):
        z=table([(.5,.5),(.25,.5)],[1,0])
        self.assertEqual((z['cancellation'],z['shift_delta'],z['shifted']),(2,2,0))
        self.assertEqual(z['cross'],-.25)
    def test_only_delta(self):
        z=table([(.25,.5),(.25,-.5)],[1,0])
        self.assertEqual((z['delta_only'],z['flips'],z['unequal']),(2,2,2))
    def test_types(self):
        for first,second,field in [((.25,.25),(-.25,-.25),'two_zero'),((-.125,.125),(-.5,-.25),'equal_nonzero')]:
            z=table([first,second],[1,0])
            self.assertEqual((z[field],z[field+'_flips'],z['support_change']),(2,2,0))
    def test_support_can_change(self):
        z=table([(0,0),(.25,.5)],[1,0])
        self.assertEqual(z['support_change'],2)
        self.assertNotEqual(z['completion'],z['completion_perm'])
    def test_sums(self):
        batches=[]
        for p in itertools.permutations(range(4)):
            z=table([(.5,.125),(.125,-.25),(-.25,.25),(0,0)],p)
            self.assertAlmostEqual(z['square'],z['square_direct']+z['square_delta']+z['cross'])
            self.assertEqual(z['shift_delta'],z['unequal']+z['cancellation'])
            batches.append(z)
        z=r.combine(batches)
        self.assertEqual(z['episodes'],24)
        self.assertEqual(z['flips_per_board']*4,z['flips'])
    def test_bad(self):
        with self.assertRaises(AssertionError):table([(0,0),(0,0)],[1,1])
        with self.assertRaises(AssertionError):table([(1,float('nan'))],[0])

class Shapes(unittest.TestCase):
    def test_cpu(self):
        from math import prod
        names=m.layout()
        self.assertEqual(sum(prod(n.shape(k)) for k in names),25116672)
        self.assertEqual(len(names),588)
        down=next(k for k in names if 'down_proj.lora_A' in k)
        self.assertEqual(n.shape(down),(16,6144))
        self.assertEqual(n.shape(down.replace('lora_A','lora_B')),(2048,16))
        self.assertEqual(len(set(n.scalar(i,3) for i in range(588))),588)

if __name__=='__main__':unittest.main()
