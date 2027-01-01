"""Synthetic native A13 checks, no examples, labels, tokenizer weights or model calls."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import json,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cap87 as c
from test_live import frozen,ROOT,examples,Scripted,Tokenizer,STOPS,Live
api=frozen(ROOT)
items=examples(api)[1]
def view(k):
    q=items[k].policy_input()
    return dict(id=q.id,question=q.question,evidence=list(q.evidence))
def generate(k=1,index=0,protocol='fixed',mode='reader',predict=None,transform=None):
    args=view(index),protocol,0,k,mode,(32,16),STOPS,c.digest(['mock',mode])
    digest=c.commitment(*args)
    v,p,i,n,m,b,s,h=args
    data=(api,api.check_card,Tokenizer(),s,v,p,i,n,m,b,h,digest)
    backend=Live(mode,predict=predict or Scripted().predict)
    blob=c.run(*data,engine=backend)
    pin=c.digest(blob)
    if transform:transform(blob)
    repeat=c.run(*data,record=json.loads(json.dumps(blob)),seal=pin)
    assert repeat==blob
    return blob

def demo():
    out={}
    for p in ('fixed','natural'):
        scopes={}
        for k in (0,1,2,4,8,64):
            cts=Counter()
            for i,item in enumerate(items):
                blob=generate(k,i,p)
                r=blob['report']
                w=blob['row']['waves']
                if k==0:
                    assert not r['accepted'] and len(w[0]['readers'])==16 and r['usage']['calls']==17
                if k==64:
                    ref=c.paired.live.factual(api,c.Grouped(Tokenizer(),STOPS,'reader',engine=Live('reader',predict=Scripted().predict)),item,0,p)
                    assert ref==blob['row']
                cts.update(episodes=1,proposals=r['proposals'],accepted=r['accepted'],rejected=r['rejected'],
                           overflow=r['overflow'],calls=r['usage']['calls'],reader_calls=r['usage']['roles']['reader']['calls'],
                           answer_calls=r['usage']['roles']['answerer']['calls'],empty=int(not r['final']))
                assert r['peak']==r['final']<=k
            scopes[str(k)]=cts
        out[p]=scopes
    return dict(script=c.source(),synthetic=True,model_calls=0,scopes=out)

class Tests(unittest.TestCase):
    def test_limits(self):
        for k in [-1,True,False,0.0,'1',65,None]:
            with self.assertRaises(ValueError):c.Limit(k)
    def test_zero_keeps_original_proposals(self):
        for p in ('fixed','natural'):
            r=generate(0,protocol=p)['report']
            self.assertGreater(r['overflow'],0)
            self.assertEqual(r['peak'],0)
            self.assertEqual(r['proposals'],16)
            self.assertEqual(r['stop_wave'],4 if p=='fixed' else 2)
    def test_no_clipping(self):
        for k in (1,2,3,4,8,64):
            z=generate(k)['report']
            self.assertEqual(z['accepted']+z['rejected'],z['proposals'])
            self.assertTrue(all(b<=e<=k for _,_,b,_,e in z['events']))
            self.assertEqual(z['replacements'],0)
    def test_invalid_outputs_do_not_consume_space(self):
        r=generate(1,predict=lambda q:'invalid')['report']
        self.assertEqual(r['accepted'],0)
        self.assertEqual(r['reasons'],{'format':16})
    def test_order(self):
        limit=c.Limit(1)
        v=dict(check='posted',posted=False,reader=0)
        self.assertTrue(limit(1,v))
        with self.assertRaises(ValueError):limit(1,v)
    def test_label_guard(self):
        for k in ('answers','labels','supporting','cluster','answer','task_type','budget','role'):
            with self.assertRaises(ValueError):c.paired.bind(api,dict(view(0),**{k:'x'}))
    def test_fixed_common_answerer(self):
        for mode in ('reader','base'):
            x=generate(mode=mode)
            self.assertFalse(x['report']['usage']['roles']['answerer']['adapted_calls'])
        with self.assertRaises(ValueError):generate(mode='both')
    def test_tamper(self):
        with self.assertRaises(ValueError):generate(transform=lambda b:b['report'].update(peak=68))
    def test_limit_bound(self):
        v=view(0);pin=c.digest(['mock'])
        a=c.commitment(v,'natural',0,1,'reader',(32,16),STOPS,pin)
        backend=Live('reader',predict=Scripted().predict)
        with self.assertRaises(ValueError):
            c.run(api,api.check_card,Tokenizer(),STOPS,v,'natural',0,2,'reader',(32,16),pin,a,engine=backend)
        self.assertFalse(backend.calls)
    def test_duplicate(self):
        r=[generate(64,i)['report'] for i in range(10)]
        self.assertGreater(sum(t['reasons'].get('duplicate_pair',0) for t in r),0)

if __name__=='__main__':
    if sys.argv[1:]==['--demo']:print(json.dumps(demo(),sort_keys=True))
    else:unittest.main()
