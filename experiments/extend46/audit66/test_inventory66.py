"""Mock runtime only. No labels, scoring, model execution, or remote data."""
from copy import deepcopy
import json,sys,unittest
import inventory66 as m
from inventory66 import w,b,digest
import test_bound as f

def build(width=16,seeds=(1,2),arms=('S','RD'),n=3,ordinals=(0,)):
    case=f.Bound()
    case.setUp()
    views={k:case.views[k] for k in range(n)}
    design=b.design.design(case.frame[:n],salt='d'*64,seeds=list(seeds),ordinals=list(ordinals),
                           readers_per_wave=width)
    roster=[]
    for arm in arms:
        for seed in seeds:
            profile=dict(case.profile,run=f'{arm}-s{seed}',simulation=True,
                         adapter_sha256=digest([arm,seed,'adapter']),
                         adapter=dict(receipt_sha256=digest([arm,seed,'receipt'])))
            roster.append(dict(arm=arm,seed=seed,profile=profile,activation=digest(['fake',arm,seed])))
    args=design,views,roster
    kwargs=dict(arms=list(arms),design_pin=design['commitment_sha256'],split_pin='e'*64)
    plan,work=m.compile_plan(*args,**kwargs,simulation=True)
    seals,data=[],[]
    tok=f.Tokenizer()
    for sheet,profile,items in work:
        for key,positions in items:
            view=views[positions[0]['question']]
            p=key['protocol']
            pin=digest(sheet)
            def engine():return f.Live('reader',predict=f.Scripted().predict)
            rows,blob,bill=b._block(case.api,tok,sheet,pin,profile,view,positions,p,key['index'],engine=engine())
            extra=w._block(case.api,tok,view,positions,p,rows,blob,engine=engine())
            base=dict(fixture=pin,block=blob)
            data.append((base,extra))
            seals.append(m.receipt(key,base,extra))
    return dict(args=args,kwargs=kwargs,plan=plan,work=work,seals=seals,data=data,context=lambda pin:(tok,case.api))

def check(u,**options):
    plan=u['plan']
    seals=u['seals']
    z=dict(plan_pin=digest(plan),seals_pin=digest(seals),load=u['data'].__getitem__,
           context=u['context'],simulation=True)
    z.update(options)
    return m._review(plan,u['work'],u['args'][1],seals,**z)

def rehearsal(u):
    obj=check(u)
    return dict(scope='Scripted CPU only. No model or label access.',plan_pin=obj['plan'],
                bounds=u['plan']['upper'],counts=obj['totals'],protocols=obj['protocols'],waves=obj['waves'],
                policy_count=len(obj['policies']),schema=obj['schema'],receipt=digest(obj),source=obj['source'])

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u=build()

    def test_all(self):
        obj=rehearsal(self.u)
        self.assertEqual(obj['schema'],'scripted66')
        self.assertEqual(obj['policy_count'],4)
        bounds=obj['bounds']
        self.assertEqual(bounds['new'],12*96)
        self.assertEqual(bounds['calls'],12*(3944+2068+96))
        z=obj['counts']
        self.assertEqual(z['blocks'],24)
        self.assertEqual(z['assigned'],12*112)
        self.assertEqual(z['assigned'],z['posted']+z['uncalled']+z['unposted'])
        for k in ['new','reused','uncalled','unposted','posted']:self.assertGreater(z[k],0)
        self.assertEqual(z['new']+z['reused'],z['posted']*2)
        self.assertEqual(z['calls'],z['base_calls']+z['new'])
        for p,n in (('natural',4),('fixed',3)):
            self.assertEqual(len(obj['waves'][p]),n)
            for q in obj['waves'][p].values():
                self.assertEqual(q['assigned'],192)
                self.assertEqual(q['posted']+q['uncalled']+q['unposted'],192)
        groups=[arc['calls']['groups'] for base,extra in self.u['data'] for arc in (base['block'],extra)]
        calls=[req for block in groups for g in block for req in g]
        self.assertGreater(len(calls),len(set(r['request_id'] for r in calls)))
        self.assertEqual(z['calls'],len(calls))
        for k in m.FIELDS:
            self.assertEqual(z[k],sum(int(r['finish']=='length') if k=='cut' else r[k] for r in calls))
            self.assertEqual(z[k],sum(r[k] for r in obj['protocols'].values()))

    def test_sampled(self):
        z=check(build(width=2,n=1,seeds=(2,),arms=('RD',),ordinals=(0,1)))
        self.assertEqual(z['totals']['assigned'],28)
        self.assertEqual(z['totals']['blocks'],4)

    def test_large_caps_and_real_entry(self):
        args=self.u['args']
        k=self.u['kwargs']
        roster=deepcopy(args[-1])
        for r in roster:r['profile']['caps']=[64,32]
        plan,_=m.compile_plan(args[0],args[1],roster,**k,simulation=True)
        self.assertEqual(plan['upper']['calls'],self.u['plan']['upper']['calls'])
        self.assertEqual(plan['upper']['completion_tokens'],2*self.u['plan']['upper']['completion_tokens'])
        with self.assertRaises(ValueError):
            m.review(*args,self.u['seals'],**k,plan_pin=digest(self.u['plan']),seals_pin=digest(self.u['seals']),
                     load=lambda i:self.fail("unexpected data load"),context=lambda p:self.fail("unexpected identity load"))

    def test_missing_or_reassigned(self):
        u=self.u
        for name in ('missing','reordered','extra','dupe_base','dupe_extra','wrong_inner','wrong_ref','wrong_policy'):
            seals=deepcopy(u['seals'])
            if name=='missing':seals.pop()
            if name=='reordered':seals.reverse()
            if name=='extra':seals.append(seals[-1])
            if name=='dupe_base':seals[-1]['archive']=seals[0]['archive']
            if name=='dupe_extra':seals[-1]['extra']=seals[0]['extra']
            if name=='wrong_inner':seals[0]['blob']='a'*64
            if name=='wrong_ref':seals[0]['extra']='b'*64
            if name=='wrong_policy':seals[0]['key']['policy']='f'*64
            with self.subTest(case=name),self.assertRaises(ValueError):check(dict(u,seals=seals))
        for k in ('plan_pin','seals_pin'):
            with self.assertRaises(ValueError):check(u,**{k:'0'*64})
        with self.assertRaises(ValueError):check(u,simulation=False)
        with self.assertRaises(ValueError):check(u,load=lambda i:u['data'][-1-i])

    def test_preflight(self):
        design,views,roster=self.u['args']
        for name in ('extra_field','missing_seed','different_model','moved_policy','fake_live','answerer','wrong_arm'):
            t=deepcopy(roster)
            v=deepcopy(views)
            if name=='extra_field':v[0]['support']='forbidden'
            if name=='missing_seed':t.pop()
            if name=='different_model':t[-1]['profile']['model']='other'
            if name=='moved_policy':t.reverse()
            if name=='answerer':t[0]['profile']['train_answerer']=True
            if name=='wrong_arm':t[0]['profile']['run']='RD-s1'
            with self.subTest(case=name),self.assertRaises(ValueError):
                m.compile_plan(design,v,t,**self.u['kwargs'],simulation=name!='fake_live')

    def test_internally_resealed_damage(self):
        u=self.u
        for name in ('base_row','probe_count','skip_slot'):
            base,extra=deepcopy(u['data'][0])
            if name=='base_row':base['block']['records_sha256']='c'*64
            if name=='probe_count':extra['counts']['new']+=1
            if name=='skip_slot':extra['records'].pop()
            seals=deepcopy(u['seals'])
            seals[0]=m.receipt(seals[0]['key'],base,extra)
            with self.subTest(case=name),self.assertRaises(ValueError):
                check(dict(u,seals=seals,data=[(base,extra)]+u['data'][1:]))

if __name__=='__main__':
    if sys.argv[1:]==['--counts']:print(json.dumps(rehearsal(build()),sort_keys=True,indent=2))
    else:unittest.main()
