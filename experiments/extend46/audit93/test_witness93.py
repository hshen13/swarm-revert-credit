"""Only toy graphs and lexical controls. No data reader or device implementation."""
from pathlib import Path
from itertools import product
from types import SimpleNamespace
import sys,unittest
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'audit63')]
import depth63 as d
import witness93 as w

def board(layers):
    past=[];waves=[]
    for j,spec in enumerate(layers,1):
        readers=[]
        for r,val,trigger,original in spec:
            readers.append(dict(reader=r,posted=original,check='posted' if original else 'duplicate_pair',
                                triggers=list(trigger),call=dict(text=val)))
            if original:past.append(dict(reader=r,wave=j,value=val,key=val,sentence=val))
        waves.append(dict(wave=j,readers=readers,board=past.copy()))
    return dict(waves=waves)

def masks(row,enabled):
    b=row['waves'][-1]['board']
    triggers={(l['wave'],r['reader']):r['triggers'] for l in row['waves'] for r in l['readers']}
    flags=('hand','paragraph','sentence')
    return [{k:set(flags[:enabled[j]]) for k,u in enumerate(b[:j])
             if u['wave']==c['wave']-1 and u['reader']!=c['reader'] and u['value'] in triggers[d.slot(c)]}
             for j,c in enumerate(b)]

class Fake:
    @staticmethod
    def hands_for(q):return [()]*16
    @staticmethod
    def card(val,reader,hand,docs,past,accepted):
        if any(c['value']==val for c in past+accepted):return 'duplicate_pair',None
        return 'posted',dict(reader=reader,value=val,sentence=val,key=val)

def apply(row,i,evidence,repair,policy):
    return w.replay(Fake,d,dict(evidence=[]),row,i,masks(row,evidence),repair,policy)

def values(b):return [c['value'] for c in b]

class Check(unittest.TestCase):
    def test_no_link_witness(self):
        row=board([[(0,'A',[],True)],[(1,'B',['A'],True)],[(2,'C',['B'],True)]])
        for repair in (False,True):
            self.assertEqual(values(apply(row,0,[0,0,3],repair,'sentence')),['B','C'])
            self.assertEqual(values(apply(row,0,[0,3,0],repair,'sentence')),['C'])
            self.assertEqual(values(apply(row,0,[0,3,3],repair,'sentence')),[])
            self.assertEqual(values(apply(row,0,[0,3,3],repair,'one')),['C'])

    def test_last_parent(self):
        row=board([[(0,'A',[],True),(1,'B',[],True)],[(2,'C',['A','B'],True)]])
        for rule in w.POLICIES:
            for repair in (False,True):self.assertEqual(values(apply(row,0,[0,0,3],repair,rule)),['B','C'])

    def test_substitution(self):
        for reader,expect in [(1,[]),(3,['B','C'])]:
            row=board([[(0,'A',[],True),(reader,'A',[],False)],[(1,'B',['A'],True)],[(2,'C',['B'],True)]])
            # If the substitute is B's own author, it cannot wake that reader.
            self.assertEqual(values(apply(row,0,[0,3,3],True,'sentence')),['A',*expect])
            self.assertEqual(values(apply(row,0,[0,3,3],False,'sentence')),[])
            for name,depth in [('root',0),('one',1),('full',None)]:
                self.assertEqual(apply(row,0,[0,3,3],True,name),d.replay(Fake,row,dict(evidence=[]),0,True,depth))

    def test_exhaustive(self):
        # A -> B,C -> D -> E. Direct truth table independent of replay.
        for limits in product(range(4),repeat=4):
            row=board([[(0,'A',[],True)],[(1,'B',['A'],True),(2,'C',['A'],True)],
                       [(3,'D',['B','C'],True)],[(4,'E',['D'],True)]])
            for rank,name in enumerate(['hand','paragraph','sentence'],1):
                b,c,d0,e=map(lambda x:x>=rank,limits)
                expected=[k for k,drop in zip('BCDE',[b,c,b and c and d0,b and c and d0 and e]) if not drop]
                for repair in (False,True):
                    self.assertEqual(values(apply(row,0,[0,*limits],repair,name)),expected)

    def test_depth(self):
        self.assertFalse(w.permitted(1,1,{0:{'hand'}},'hand'))
        self.assertFalse(w.permitted(3,1,{0:{'sentence'}},'one'))
        self.assertTrue(w.permitted(3,1,{0:{'hand'},1:{'sentence'}},'sentence'))
        with self.assertRaises(ValueError):w.permitted(3,1,{},'typo')

    def test_missing_is_not_zero(self):
        row=board([[(0,'A',[],True)],[(1,'B',['A'],True)],[(2,'C',['B'],True)]])
        b=row['waves'][-1]['board']
        direct,full,new=b[1:],[],b[-1:]
        cat=SimpleNamespace(views={d.visible(direct):.5,d.visible(full):0.0},
                            value=lambda cards,idx:idx,lookup=lambda new:('missing',None))
        cat.gate=lambda cards:[True]
        t=w.measure(d,cat,.9,b,0,direct,full,new)
        self.assertEqual((t['unresolved'],t['source_missing']),(1,1))
        self.assertNotIn('changed_short',t)
        cat.gate=lambda cards:[False]
        t=w.measure(d,cat,.9,b,0,direct,full,new)
        self.assertEqual((t['unresolved'],t['source_off'],t['changed_short'],t['changed_full']),(0,1,1,0))

if __name__=='__main__':unittest.main()
