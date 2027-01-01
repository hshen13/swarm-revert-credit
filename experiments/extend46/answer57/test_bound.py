"""No labels, model, or production results. A13 scripted CPU regression."""
import unittest,json
from copy import deepcopy
import bound as b
from bound import digest
from test_live import Live,STOPS,Tokenizer,ROOT,frozen,examples,Scripted

class Bound(unittest.TestCase):
    def setUp(self):
        self.api=frozen(ROOT)
        self.views={}
        for i,item in enumerate(examples(self.api)[1][:3]):
            t=item.policy_input()
            self.views[i]=dict(id=t.id,question=t.question,evidence=list(t.evidence))
        self.profile=dict(run='RD-s2',dataset='synthetic',model='fixture',tokenizer=dict(stops=list(STOPS)),
             adapter=dict(receipt_sha256='a'*64),adapter_sha256='b'*64,train_answerer=False,caps=[32,16],mode='reader')
        self.frame=[dict(question=i,cluster=i) for i in self.views]
        self.build(16)

    def build(self,m):
        pack=b.design.design(self.frame,salt='d'*64,seeds=[1,2],ordinals=[0],readers_per_wave=m)
        self.sheet,self.plans=b.sheet(self.profile,pack,self.views,design_pin=pack['commitment_sha256'],
                                      seed=2,activation_pin='c'*64,split_pin='e'*64)
        self.pin=digest(self.sheet)

    def test_cycle_change(self):
        old=(b.J/'answer56/paired.py').read_text()
        new=(b.D/'cycle57.py').read_text()
        old=old[old.index('def cycle('):old.index('def block(')].strip()
        self.assertEqual(old.replace('END[protocol]','5'),new[new.index('def cycle('):].strip())

    def test_replay(self):
        for m in (2,16):
            self.build(m)
            refs={}
            for p,blocks in self.plans.items():
                refs[p]=[]
                for i,plan in enumerate(blocks):
                    q=plan[0]['question']
                    args=(self.api,Tokenizer(),self.sheet,self.pin,self.profile,self.views[q],plan,p,i)
                    rows,archive,bill=b._block(*args,engine=Live('reader',predict=Scripted().predict))
                    seal=digest(archive)
                    self.assertEqual(b._block(*args,old=json.loads(json.dumps(archive)),seal=seal),
                                     (rows,archive,bill))
                    self.assertEqual(bill['positions'],[m]*(b.paired.END[p]-1))
                    refs[p].append(dict(archive=seal,plan=digest(plan),policy=self.pin,rows=digest(rows)))
                    if p=='natural' and i==0:
                        common=archive['calls']['groups'][archive['proof']['offsets'][2]['start']][0]['seed']
                    if p=='fixed':
                        native=archive['proof']['rows'][0]['native']['factual']
                        self.assertEqual(native['wave'],4)
                        if i==0:self.assertEqual(common,archive['calls']['groups'][archive['proof']['offsets'][2]['start']][0]['seed'])
                    bad=deepcopy(archive)
                    bad['proof']['rows'][0]['probes']['repeat']['answer']='changed'
                    with self.assertRaises(ValueError):b._block(*args,old=bad,seal=digest(bad))
            self.assertEqual(b.inventory(self.sheet,self.pin,refs),digest(refs))
            bad=deepcopy(refs)
            bad['fixed'][-1]['archive']=bad['natural'][0]['archive']
            with self.assertRaises(ValueError):b.inventory(self.sheet,self.pin,bad)
            refs['natural'].pop()
            with self.assertRaises(ValueError):b.inventory(self.sheet,self.pin,refs)

    def test_bad_bindings(self):
        x=(self.sheet,self.pin,self.profile,self.views[0],self.plans['natural'][0],'natural',0)
        b._check(*x)
        for i,other in [(0,dict(self.sheet,seed=3)),(1,'0'*64),(2,dict(self.profile,run='S-s2')),
                        (2,dict(self.profile,adapter_sha256='a'*64)),(2,dict(self.profile,model='other')),
                        (2,dict(self.profile,tokenizer=dict(stops=[2]))),(3,self.views[1]),
                        (3,dict(self.views[0],answers=[])),(4,x[4][1:]),(6,1)]:
            bad=list(x)
            bad[i]=other
            with self.assertRaises(ValueError):b._check(*bad)
        with self.assertRaises(ValueError):b._base(dict(scripted=True))
        self.frame[1]['cluster']=0
        with self.assertRaises(ValueError):self.build(16)

if __name__=='__main__':unittest.main()
