"""Exact matching using the synthetic character tokenizer and the frozen A13 reader API."""
from pathlib import Path
import json,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_cap87 import api,view,Live,Tokenizer,STOPS,Scripted,items
import readout87 as x
c=x.c
CAPS=(32,16)
def card(n,ch='x'):
    return dict(key='K',value='V',sentence=ch*n,reader=1,share=1,wave=1)
def pack(a,b,k=8,tok=None):
    return x.pack(api,tok or Tokenizer(),view(0),0,CAPS,dict(A=a,B=b),k)
def fixture(i=0,p='fixed',k=2):
    v=view(i)
    arms={a:c.digest(['fake',a]) for a in 'AB'}
    answerer=c.digest('fixed')
    approved=x.panel(v,p,0,k,arms,'reader',CAPS,STOPS,answerer)
    records={}
    for a,h in arms.items():
        engine=Live('reader',predict=Scripted(omit=[] if a=='A' else [7,9]).predict)
        plan=c.commitment(v,p,0,k,'reader',CAPS,STOPS,h)
        records[a]=c.run(api,api.check_card,Tokenizer(),STOPS,v,p,0,k,'reader',CAPS,h,plan,engine=engine)
    seals={a:c.digest(blob) for a,blob in records.items()}
    return dict(api=api,check_card=api.check_card,tok=Tokenizer(),stops=STOPS,view=v,protocol=p,
                ordinal=0,k=k,arms=arms,mode='reader',caps=CAPS,answerer=answerer,approved=approved,
                records=records,seals=seals)
def demo():
    out={}
    for p in ('fixed','natural'):
        rows={}
        for k in (0,1,2,4,8):
            empty=forced=selected=0
            for i in range(len(items)):
                a=fixture(i,p,k)
                queries,result=x.prepare(**a)
                r=result['audit']
                assert result['plan']==a['approved'] and result['parents']==a['seals']
                assert all(not q.adapter and q.cap==16 and q.seed==r['seed'] and len(c.engine53.render(a['tok'],q))==r['prompt_tokens'] for q in queries.values())
                assert all(r['cards']==len(w['selected'])<=w['available']<=k for w in r['per_arm'].values())
                empty+=int(r['empty'])
                forced+=int(r['some_empty'])
                selected+=r['cards']
            rows[k]=dict(pairs=len(items),empty=empty,some_empty=forced,matched_cards=selected)
        out[p]=rows
    return dict(version=x.pin(),synthetic=True,model_calls=0,scopes=out)

class Cases(unittest.TestCase):
    def test_empty(self):
        q,r=pack([card(1)],[card(2)])
        self.assertTrue(r['empty'] and not r['some_empty'])
        self.assertEqual(q['A'],q['B'])
    def test_one_empty(self):
        q,r=pack([],[card(2)])
        self.assertTrue(r['empty'] and r['some_empty'] and not r['full_roster_empty'])
        self.assertEqual(q['A'],q['B'])
    def test_common_second(self):
        q,r=pack([card(3),card(5)],[card(5,'y')])
        self.assertEqual(r['per_arm']['A']['selected'],[1])
        self.assertEqual(r['cards'],1)
        self.assertNotEqual(q['A'].text,q['B'].text)
        self.assertEqual(q['A'].seed,q['B'].seed)
    def test_earliest(self):
        q,r=pack([card(3,'a'),card(3,'b')],[card(3,'c')])
        self.assertEqual(r['per_arm']['A']['selected'],[0])
        self.assertIn('"aaa"',q['A'].text)
    def test_longest(self):
        q,r=pack([card(9),card(2)],[card(2),card(9)])
        self.assertEqual(r['cards'],2)
        self.assertEqual(r['common_nonempty'],3)
    def test_low_count(self):
        class Mock(Tokenizer):
            def apply_chat_template(self,messages,**opts):
                ids=super().apply_chat_template(messages,**opts)
                return [1]*(10+messages[-1]['content'].count('x'))
        q,r=pack([card(4)],[card(2),card(2)],tok=Mock())
        self.assertTrue(r['empty'])
    def test_bounds(self):
        for k in (1,9,True,4.0):
            with self.assertRaises(ValueError):pack([card(1),card(3)],[],k)
    def test_order(self):
        a=fixture()
        q,r=x.prepare(**a)
        b=dict(a,arms=dict(reversed(list(a['arms'].items()))))
        self.assertEqual((q,r),x.prepare(**b))
    def test_seals(self):
        a=fixture()
        a['records']['A']['report']['accepted']+=1
        with self.assertRaises(ValueError):x.prepare(**a)
    def test_missing(self):
        a=fixture()
        a['records'].pop('B')
        with self.assertRaises(ValueError):x.prepare(**a)
    def test_identity(self):
        a=fixture()
        for kw in [dict(arms=dict(A=a['arms']['A'],B=a['arms']['A'])),dict(answerer=c.digest('other')),
                   dict(mode='both'),dict(k=3),dict(protocol='natural'),dict(ordinal=1)]:
            with self.assertRaises(ValueError):x.prepare(**dict(a,**kw))
    def test_wrong_parent(self):
        a=fixture()
        for group in ('seals','records'):a[group]['B']=a[group]['A']
        with self.assertRaises(ValueError):x.prepare(**a)
if __name__=='__main__':
    if sys.argv[1:]==['--demo']:print(json.dumps(demo(),sort_keys=True))
    else:unittest.main()
