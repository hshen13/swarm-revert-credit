"""Local adversarial fixtures only. No model, checkpoint, network or benchmark."""
from pathlib import Path
from copy import deepcopy
import json,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common88 as r
from test_readout87 import fixture,Live,Scripted
from common88 import digest

def make(i=0,p='fixed',k=2):
    a=fixture(i,p,k)
    keys=['view','protocol','ordinal','k','arms','mode','caps','stops','answerer']
    a['approved']=digest(r.design(*(a[t] for t in keys)))
    return a

def capture(a,backend=None):
    eng=backend if backend is not None else Live(predict=Scripted().predict)
    return r.run(**a,engine=eng,attest=lambda e:a['answerer'])

def replay(a,b):
    return r.run(**a,saved=json.loads(json.dumps(b)),seal=digest(b))

class Cases(unittest.TestCase):
    def test_native_cost(self):
        for p in ('natural','fixed'):
            a=make(4,p,4)
            b=capture(a)
            self.assertEqual(replay(a,b),b)
            self.assertEqual(b['native']['calls'],sum(t['report']['usage']['calls'] for t in a['records'].values()))
            self.assertEqual(b['fresh']['calls'],10)
            self.assertEqual(b['fresh']['total_tokens'],sum(v['bill']['total_tokens'] for row in b['rows'].values() for v in row.values()))
            self.assertEqual(b['tape']['stats']['submissions'],[1]*10)
    def test_empty(self):
        b=capture(make(k=0))
        self.assertTrue(b['proof']['audit']['empty'])
        self.assertEqual(len(set(z['input'] for w in b['rows'].values() for z in w.values())),1)
        self.assertEqual(len(set(z['id'] for w in b['rows'].values() for z in w.values())),10)
        self.assertEqual(b['native']['calls'],34)
    def test_active_adapter(self):
        e=Live('reader')
        with self.assertRaises(ValueError):capture(make(),e)
        self.assertEqual(e.calls,[])
    def test_unapproved(self):
        a=make()
        e=Live()
        with self.assertRaises(ValueError):r.run(**a,engine=e,attest=lambda x:digest('other'))
        self.assertEqual(e.calls,[])
    def test_drift(self):
        a=make()
        it=iter([a['answerer'],digest('other')])
        e=Live()
        with self.assertRaises(ValueError):r.run(**a,engine=e,attest=lambda x:next(it))
        self.assertEqual(len(e.calls),10)
    def test_calls_blind(self):
        a=make()
        e=Live()
        b=capture(a,e)
        for g in e.calls:
            q,=g
            self.assertFalse(q.adapter)
            self.assertEqual(q.action,'wave:5:answerer')
            self.assertEqual(q.seed,b['proof']['audit']['seed'])
            for val in [a['approved'],a['answerer'],*a['seals'].values()]:self.assertNotIn(val,q.text)
    def test_same_input_different_output(self):
        a=make(k=0)
        replies=iter('ANSWER: '+chr(i+65) for i in range(10))
        b=capture(a,Live(predict=lambda q:next(replies)))
        self.assertTrue(all(w['same_input'] and w['different_generation'] and w['different_answer'] for w in b['noise'].values()))
        self.assertEqual(b,replay(a,b))
    def test_call_deletion(self):
        a=make()
        b=capture(a)
        b['tape']['groups'].pop()
        with self.assertRaises(ValueError):replay(a,b)
    def test_changed_source(self):
        a=make()
        a['records']['A']['row']['waves'][0]['board']=[]
        with self.assertRaises(ValueError):capture(a)
    def test_parent_substitution(self):
        a=make()
        a['records']['B']=deepcopy(a['records']['A'])
        a['seals']['B']=digest(a['records']['B'])
        with self.assertRaises(ValueError):capture(a)
    def test_denominator(self):
        a=make()
        b=capture(a)
        b['rows']['A'].pop('empty')
        with self.assertRaises(ValueError):replay(a,b)
    def test_blind_fields(self):
        a=make()
        for key in ('answer','gold','cluster','supporting'):
            with self.assertRaises(ValueError):capture(dict(a,view=dict(a['view'],**{key:'x'})))
    def test_double_charge(self):
        a=make()
        b=capture(a)
        b['fresh']['calls']+=b['native']['calls']
        with self.assertRaises(ValueError):replay(a,b)
    def test_frozen_roster(self):
        a=make()
        b=capture(a)
        x=dict(a,arms=dict(reversed(list(a['arms'].items()))))
        self.assertEqual(b,capture(x))
        for key in ('arms','seals','records'):
            edited=deepcopy(a[key]);edited.pop('B')
            with self.assertRaises(ValueError):capture(dict(a,**{key:edited}))

if __name__=='__main__':unittest.main()
