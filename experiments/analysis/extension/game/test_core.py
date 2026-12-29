import unittest
from core import *

class Tests(unittest.TestCase):
    def test_deletion(self):
        for b in range(4):
            for c in range(4):
                for k in range(2):
                    p=counterfactual(b,c,k,'repair')
                    q=counterfactual(b,c,k,'card')
                    if b==c:
                        self.assertIsNone(p[1-k])
                        self.assertIsNone(q[1-k])
                        self.assertEqual(p[k],(b,))
                        self.assertEqual(q[k],())
                    else:
                        self.assertEqual(p,q)
                        self.assertEqual(p,((c,),(b,)))
    def test_signals(self):
        xs=task.generate('check')
        def mock(keys):
            return [[1/len(a) if i in a else 0 for i in range(4)] for text,a in keys]
        for arm in ARMS:
            vals,rec=collect(mock,xs,arm,2,1)
            self.assertEqual(len(rec['rows']),64)
            self.assertTrue(all(v['weights'][:-1]==[0.]*(len(v['weights'])-1)
                                and v['weights'][-1]==v['em']-.25 for v in rec['rows']))
        # Score changes must be exactly local to eligible duplicate writes.
        def pref(keys):
            ans=[]
            for text,a in keys:
                weights=[0. if i not in a else 1.+(init_seed(2,text,i)%8) for i in range(4)]
                ans.append([v/sum(weights) for v in weights])
            return ans
        logs={a:collect(pref,xs,a,1,1)[1] for a in ['card','repair','group']}
        changed=dups=0
        for i,(before,after,shared) in enumerate(zip(*(log['rows'] for log in logs.values()))):
            self.assertEqual(before['actions'],after['actions'])
            self.assertEqual(shared['actions'],after['actions'])
            a,b,c,d=after['actions']
            self.assertEqual(before['weights'][::3],after['weights'][::3])
            if b==c:
                dups+=1
                self.assertEqual(after['weights'][1:3],[0,0])
                if before['weights']!=after['weights']: changed+=1
            else: self.assertEqual(before,after)
        self.assertTrue(0<changed<=dups)
    def test_block(self):
        items=task.generate('check')
        out=decisions(lambda qs:[[float(i==a[0]) for i in range(4)] for p,a in qs],items)
        self.assertEqual(len(out),16)
        for k in range(4):
            self.assertEqual(sum(row['out']['d']==task.target(x) for row,x in zip(out[k*4:k*4+4],items[k*4:k*4+4])),1)

if __name__=='__main__': unittest.main()
