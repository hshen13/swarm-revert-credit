from pathlib import Path
import sys,unittest
from itertools import product
from math import log
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paths84 as x

class Stub:
    @staticmethod
    def hands_for(q):return range(8)
    @staticmethod
    def card(text,r,hand,evid,old,new):
        if any(c['value']==text for c in old+new):return 'duplicate_pair',None
        return 'posted',dict(reader=r,value=text)

def sample(backup=False,dual=False):
    board=[];waves=[]
    for i,(src,value,links) in enumerate([(0,'X',[]),(1 if dual else 2,'Y',['X']),(3,'Z',['Y'])],1):
        c=dict(wave=i,reader=src,value=value,share=src)
        board.append(c)
        actions=[dict(reader=src,triggers=links,posted=True)]
        if i==1 and backup:
            actions.append(dict(reader=1,posted=False,triggers=[],check='duplicate_pair',call={'text':value}))
        waves.append(dict(readers=actions,wave=i,board=board.copy()))
    return x.one(Stub,dict(waves=waves),{'evidence':[]},(1,0))

class Cases(unittest.TestCase):
    def test_all_subsets(self):
        keys=[(1,),(1,3),(2,1),(1,3,1),(1,2),(3,)]
        for mask in product([True,False],repeat=len(keys)):
            old,new=x.score(keys,mask,[len(k)*log(1/3) for k in keys])
            leaves=[z for z in product((1,2,3),repeat=3) if any(z[:len(k)]==k for k,yes in zip(keys,mask) if yes)]
            self.assertAlmostEqual(new,len(leaves)/27)
            self.assertLessEqual(new,old)
    def test_disjoint(self):
        self.assertEqual(x.minimal([(3,),(3,2)],[False,True]),[False,True])
    def test_bad_tokens(self):
        with self.assertRaises(AssertionError):x.minimal([(1,),(1,)],[True,True])
    def test_bad_scores(self):
        with self.assertRaises(AssertionError):x.score([(1,)],[True],[float('nan')])
    def test_identity(self):
        for v in product([-1,0,1],repeat=4):
            d,h,r,z=v
            self.assertEqual(x.contrast(v),(h-d,z-r,z-h-(r-d)))
    def test_sign_and_support(self):
        self.assertEqual(x.classify(4,(0,.5),True,True,False)['activate'],1)
        self.assertEqual(x.classify(4,(-1,.5),True,True,False)['flip'],1)
        self.assertEqual(x.classify(4,(1,0),False,True,False)['deactivate'],1)
        self.assertEqual(x.classify(4,(1,0),False,True,False)['delta'],.25)
    def test_one_hop_stale(self):self.assertEqual([c['value'] for c in sample()],['Z'])
    def test_one_hop_backup(self):self.assertEqual([c['value'] for c in sample(True)],['X','Y','Z'])
    def test_no_self(self):self.assertEqual([c['value'] for c in sample(True,True)],['X','Z'])
    def test_zero_and_question_weight(self):
        def obs(v):
            t=x.classify(1,(v,v),False,False,False)
            return ({'boards':1},[t,t,t])
        q=x.pooled({'a':[obs(2),obs(0)],'b':[({'boards':1,'empty':1},[{},{},{}])]})
        self.assertEqual(q['metrics']['X']['raw']['mean'],.5)
        self.assertEqual(q['metrics']['Y']['new']['leave'],[0.,1.])
if __name__=='__main__':unittest.main()
