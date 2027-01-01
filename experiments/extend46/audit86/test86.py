"""Isolated tests, no stored tasks."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import late86 as l
import sign86 as s
import ancestry86 as gph

def role(i, cue=None, post=True):
    return dict(reader=i,posted=post,triggers=[cue] if cue else [],check='duplicate_pair',call=dict(text='start'))
def card(w,i,val):
    return dict(wave=w,reader=i,value=val,share=i)
def row(backup=False):
    a=card(1,0,'start')
    b=card(2,1,'middle')
    c=card(3,2,'end')
    layer=[role(0)]
    if backup:layer.append(role(3,post=False))
    return dict(answer='end',em=True,waves=[
        dict(wave=1,readers=layer,board=[a]), dict(wave=2,readers=[role(1,'start')],board=[a,b]),
        dict(wave=3,readers=[role(2,'middle')],board=[a,b,c])])

class Fake:
    norm=staticmethod(str.lower)
    @staticmethod
    def hands_for(_):return [None]*4
    @staticmethod
    def card(value,r,*args):return 'posted',dict(value=value,reader=r)
    @staticmethod
    def edit(board,links,i,recursive):
        assert i==0 and recursive
        return [],None
    @staticmethod
    def replay46(data,q,i,recursive):
        assert i==0
        if len(data['waves'][0]['readers'])==2:
            return [card(1,3,'start')]+data['waves'][-1]['board'][1:],None
        return ([] if recursive else data['waves'][-1]['board'][1:]),None

def count(a):
    return l.rowcount(Fake,Fake,a,dict(evidence=[]),['end'])

class Test(unittest.TestCase):
    def test_onehop_keeps_grandchild(self):
        z=count(row())
        self.assertEqual([z[k] for k in ('em','early','late','late_h1','late_ewr','late_rd','deep_position_rd')],[1,0,1,0,1,1,1])
    def test_replacement_matters(self):
        z=count(row(True))
        self.assertEqual([z[k] for k in ('late_ewr','late_rd','late_both','late_r1')],[1,0,0,0])
    def test_absent(self):
        a=row()
        a['waves'][-1]['board'][-1]['value']='off board'
        self.assertEqual(count(a),dict(rows=1,em=1,absent=1))
    def test_first_occurrence(self):
        a=row()
        a['waves'][-1]['board'][0]['value']='End'
        self.assertEqual(count(a),dict(rows=1,em=1,early=1))
    def test_keep_nonmatches(self):
        self.assertEqual(count(dict(answer=None,em=False)),dict(rows=1))
    def test_reject_inconsistency(self):
        with self.assertRaises(AssertionError):count(dict(answer='end',em=False))
    def test_questions(self):
        q=l.spread([{k:z for k in l.CUTS} for z in [2,0,-1]])['em']
        self.assertEqual(q,dict(net=1,up=1,down=1,same=1,plus=2,minus=1,leave_one=[-1,2]))
    def test_every_sign(self):
        for g,x,y in itertools.product([-1.,0.,1.],repeat=3):
            t=s.opposition(g,x,y,True,False,False,False,False)
            self.assertEqual(t['kept']+t['removed'],int(g*x<0))
            self.assertEqual(t['kept']+t['introduced'],int(g*y<0))
            self.assertEqual(sum(t[k] for k in ('kept','introduced','removed','neither')),1)
    def test_strict(self):
        t=s.opposition(.5,.6,-.001,True,False,False,False,False)
        self.assertEqual((t['introduced'],t['introduced_strict']),(1,0))
    def test_activation_is_not_reversal(self):
        t=s.opposition(.5,0.,-.8,True,False,False,False,False)
        self.assertEqual((t['activated'],t['reversed'],t['introduced']),(1,0,1))
    def test_missing_cascade(self):
        with self.assertRaises(AssertionError):s.opposition(-1,.3,.2,False,False,False,False,False)

class Graph(unittest.TestCase):
    def test_common_origin_has_two_paths(self):
        a,b,c,d=(1,0),(2,1),(2,2),(3,3)
        self.assertEqual(gph.roots({a:set(),b:{a},c:{a},d:{b,c}},{d}),({a},2))
    def test_two_independent_origins(self):
        a,b,c=(1,0),(1,1),(2,2)
        self.assertEqual(gph.roots({a:set(),b:set(),c:{a,b}},{c}),({a,b},2))
    def test_repeated_value(self):
        a,b,c,d=(1,0),(1,1),(2,2),(2,3)
        self.assertEqual(gph.roots({a:set(),b:set(),c:{a},d:{b}},{c,d}),({a,b},2))
    def test_unreachable_or_self(self):
        a,b=(1,1),(2,1)
        for prev in [set(),{a}]:
            with self.assertRaises(AssertionError):gph.roots({a:set(),b:prev},{b})

if __name__=='__main__':unittest.main()
