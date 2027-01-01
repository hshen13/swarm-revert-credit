"""Pure CPU, constructed examples. No inference, tokenizer, or corpus."""
import unittest
from itertools import product
from math import fsum
import contrast73 as c
import mass73 as m


class Contrast(unittest.TestCase):
    def test_repeated_alias_is_not_independent(self):
        x=(None,('token-set-1',))
        y=(None,('token-set-2',))
        z=(.25,('measured',))
        self.assertEqual(c.identify([x,z,x,z]),('unresolved','unresolved','zero'))
        self.assertEqual(c.identify([x,z,y,z])[-1],'unresolved')
        self.assertEqual(c.identify([x,z,x,(0,())])[-1],'positive')

    def test_horizon_sign(self):
        z=(0,())
        p=(.5,('observed',))
        self.assertEqual(c.identify([p,z,z,p]),('positive','negative','negative'))
        self.assertEqual(c.identify([z,z,p,z]),('zero','positive','positive'))

    def test_check_all_no_cancel_and_cancel_patterns(self):
        known=[(0,()),(.25,('given',))]
        unknown=[(None,(k,)) for k in ('a','b')]
        for cells in product(known+unknown,repeat=4):
            scores=[]
            for a,b in product((0,.25,.75),repeat=2):
                h1,h,r1,r=(v if v is not None else {'a':a,'b':b}[k[0]] for v,k in cells)
                scores.append((h1-h,r1-r,(r1-r)-(h1-h)))
            for tag,column in zip(c.identify(cells),zip(*scores),strict=True):
                expected='unresolved' if len(set(column))>1 else 'positive' if column[0]>0 else 'negative' if column[0]<0 else 'zero'
                self.assertEqual(expected,tag)

    def test_bad_input(self):
        for value in ((None,()),(float('nan'),('x',)),(-.1,())):
            with self.assertRaises(ValueError):c.contrast([(1,value)])


class Mass(unittest.TestCase):
    def test_questions_not_turns(self):
        x=[(1,.25),(1,-.25),(2,.5),(1,0),(3,.001)]
        a=m.mass(x)
        self.assertEqual((a['affected_questions'],a['material_questions']), (3,2))
        self.assertEqual((a['positive'],a['negative'],a['gt_1em3']),(3,1,3))
        self.assertEqual((a['pos_questions'],a['neg_questions']),(2,0))
        self.assertAlmostEqual(a['leave_one'][0],.001)
        self.assertAlmostEqual(a['leave_one'][1],.501)
        self.assertEqual(a['root_event']['needed_for_half'],2)
        self.assertEqual(a['question']['needed_for_half'],2)

    def test_empty(self):
        a=m.mass([])
        self.assertEqual(a['leave_one'],[0,0])
        self.assertIsNone(a['question'])
        self.assertIsNone(a['abs_share_gt_1em3'])

    def test_exhaustive_leave_one(self):
        for vals in product((-.5,0,.25),repeat=5):
            data=list(zip([0,1,2,0,1],vals))
            actual=m.mass(data)
            totals=[fsum(v for pos,v in data if pos!=i) for i in range(4)]
            self.assertEqual(actual['leave_one'],[min(totals),max(totals)])


if __name__=='__main__':unittest.main()
