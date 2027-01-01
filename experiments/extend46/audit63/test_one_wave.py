"""Synthetic A13 CPU tests. No network, real labels, model, checkpoints, or answer scoring."""
from collections import Counter
from copy import deepcopy
import json,sys,unittest
import one_wave as w
from one_wave import b,digest
from test_replay_edges import cases
from test_bound import Tokenizer,Live,Scripted
import test_bound as fixture

def exercise():
    totals=Counter()
    for m,(api,v,plan,p,rows,base),pin in cases():
        args=api,Tokenizer(),v,plan,p,rows,base
        engine=Live('reader',predict=Scripted().predict)
        a=w._block(*args,engine=engine)
        assert a==w._block(*args,saved=deepcopy(a),seal=digest(a))
        assert pin==digest(base)
        assert len(engine.calls)==a['counts']['new']
        assert all(len(x)==1 and not x[0].adapter and x[0].action=='wave:5:answerer' for x in engine.calls)
        assert a['upper']['calls']==2*m*(2 if p=='natural' else 1)
        for row,slot in zip(rows,a['records'],strict=True):
            assert (row['status']=='posted')==bool(slot['controls'])
            for k,parent in zip(w.RULES,('EWR','RD'),strict=True):
                if not slot['controls']:continue
                card=slot['controls'][k]
                if not card['different']:
                    assert card['tape']=='base' and card['probe']['answer']==row['answers'][parent]
                if card['tape']=='base':
                    assert card['key'] in ('factual',*b.static.RULES)
        totals.update(a['counts'])
        totals['blocks']+=1
    return dict(scope='Scripted CPU readout supplement only',source=w.source(),counts=totals)

def double(protocol):
    from fixture import as_item
    f=fixture.Bound()
    f.setUp()
    f.views={0:dict(id='opaque',question='Which record closes this route?',
        evidence=['Archive 0\nAlpha.','Archive 0\nAlpha Bravo.','Archive 2\nBravo Charlie.']+
        [f'Ledger {i}\nEmpty.' for i in range(3,16)])}
    # The fixture specifies evidence in reader order. Invert the actual deal once.
    v=f.views[0]
    rendered={k:v[k] for k in ('question','evidence')}
    v['evidence']=list(as_item(rendered,v['id'],task_type=f.api.TaskInput).policy_input().evidence)
    f.frame=[dict(question=0,cluster=0)]
    f.build(16)
    plan=f.plans[protocol][0]
    def predict(r):
        _,wave,role,*reader=r.action.split(':')
        if role=='answerer':return 'MORE' if int(wave)<4 else 'ANSWER: X'
        value={(1,0):'Alpha',(1,1):'Alpha',(2,1):'Bravo',(3,2):'Charlie'}.get((int(wave),int(reader[0])))
        return 'VALUE: '+value if value else 'NONE'
    tok=Tokenizer()
    args=f.api,tok,f.sheet,f.pin,f.profile,f.views[0],plan,protocol,0
    rows,base,bill=b._block(*args,engine=Live('reader',predict=predict))
    assert b._block(*args,old=base,seal=digest(base))==(rows,base,bill)
    parts=f.api,tok,f.views[0],plan,protocol,rows,base
    extension=w._block(*parts,engine=Live('reader',predict=predict))
    return parts,extension

class Cases(unittest.TestCase):
    def test_dedup(self):
        z=exercise()['counts']
        self.assertEqual([z[k] for k in ('blocks','assigned','posted','unposted','uncalled')],[12,378,20,104,254])
        self.assertEqual([z[k] for k in ('new','reused','H1_different','R1_different')],[6,34,6,4])
    def test_two_probes(self):
        for p in ('fixed','natural'):
            args,x=double(p)
            idx=next(i for i,row in enumerate(args[-2]) if row['wave']==1 and row['reader']==0)
            c=x['records'][idx]['controls']
            self.assertTrue(all(c[k]['different'] and c[k]['tape']=='supplement' for k in w.RULES))
            self.assertNotEqual(c['H1']['probe']['input'],c['R1']['probe']['input'])
            self.assertEqual(x['counts']['new'],2)
            self.assertEqual(w._block(*args,saved=x,seal=digest(x)),x)
    def test_damage(self):
        args,x=double('natural')
        for key in ('status','probe','counter','base','source','seed','drop','extra','route','plan','digest'):
            case=deepcopy(x)
            ref=next(v['controls']['H1'] for v in case['records'] if v['controls'])
            groups=case['calls']['groups']
            a=list(args)
            a[3]=deepcopy(args[3])
            if key=='status':case['records'][0]['status']='changed'
            if key=='probe':ref['probe']['answer']='changed'
            if key=='counter':case['counts']['new']+=1
            if key=='base':case['base']='0'*64
            if key=='source':case['source']='0'*64
            if key=='seed':groups[0][0]['seed']+=1
            if key=='drop':groups.pop()
            if key=='extra':groups.append(deepcopy(groups[-1]))
            if key=='route':groups[0][0]['adapter']=True
            if key=='plan':a[3].reverse()
            case['calls']['sha256']=digest({k:v for k,v in case['calls'].items() if k!='sha256'})
            with self.subTest(fault=key),self.assertRaises(ValueError):
                w._block(*a,saved=case,seal=('0'*64 if key=='digest' else digest(case)))
    def test_required_pins(self):
        for src,seal in [('0'*64,digest({})),(w.source(),'0'*64)]:
            with self.assertRaises(ValueError):
                w.supplement(None,{},None,None,None,None,None,None,base={},base_seal=seal,source_pin=src)

if __name__=='__main__':
    if sys.argv[1:]==['--counts']:print(json.dumps(exercise(),sort_keys=True,indent=2))
    else:unittest.main()
