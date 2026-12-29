"""Use the frozen relay directory as cwd. Predictions stay on the host."""
import sys,os,shutil
from pathlib import Path
from dataclasses import asdict
from selection import ARMS, CAPS, views
sys.path.insert(0,str(Path.cwd()))
from relay import readout as r
from clean_io import sha,digest,commit,read,lines
D=Path(__file__).resolve().parent
OUT=D/'out'
STACK=OUT/'stack.json'
PLAN=OUT/'plan.json'
GEN=OUT/'generated.json'
SEAL=OUT/'sealed.json'
MET=OUT/'metrics.json'
B=16

def prepare():
    from swarm.runtime import MODEL_CATALOG,SEED
    assert SEED==20261126 and MODEL_CATALOG[r.BASE]['revision']==r.REV
    items,episodes,boards,_=r.read_sources()
    bank,slots={},[]
    sizes=[]
    for i,q in enumerate(items):
        for s in (1,2,3):
            bb=[boards[f'{a}-s{s}'][i][1] for a in ARMS]
            sizes.append(min(map(len,bb)))
            for rule,k,keep in views(q.question,bb,i,s):
                for arm,b,ix in zip(ARMS,bb,keep,strict=True):
                    req=r.make_request(q,episodes[i],[b[j] for j in ix],'base')
                    assert req.adapter is False and not req.thinking and req.cap==16
                    key=digest(asdict(req))
                    assert bank.setdefault(key,req)==req
                    slots.append((dict(arm=arm,seed=s,item=i,rule=rule,k=k,cards=len(ix),available=len(b)),key,ix))
    assert len(slots)==48600 and len(sizes)==900 and sizes.count(0)==24 and sum(sizes)==4456
    assert [sum(min(k,x) for x in sizes) for k in CAPS]==[876,1681,2927,4123]
    assert [sum(m['cards'] for m,_,_ in slots if m['rule']=='full' and m['arm']==a) for a in ARMS]==[4550,9972,9094]
    keys=sorted(bank)
    plan=dict(freeze=sha(D/'freeze.sha256'),slots=digest(slots),schedule=digest(keys),rows=len(slots),
              distinct=len(keys),revision=r.REV,inputs=r.INPUT_SHA,source={a:r.PINS[a][0] for a in r.TRAINED},
              batch=B,empty=sizes.count(0),visible={str(k):sum(min(k,n) for n in sizes) for k in CAPS},
              filled={str(k):sum(n>=k for n in sizes) for k in CAPS})
    commit(PLAN,plan)
    print('design',digest(plan),len(slots),len(keys),plan['visible'],plan['filled'],flush=True)
    return plan,slots,bank,keys

def batches(plan,bank,keys):
    pid=digest(plan)
    for start in range(0,len(keys),B):
        n=start//B+1
        part=keys[start:start+B]
        yield OUT/'batches'/f'{n:05d}.json',pid,(n,'mixed','base',start,[bank[h] for h in part]),part

def audit(plan,bank,keys,tok=None,stops=()):
    all_rows={}
    hashes=[]
    for p,pid,block,part in batches(plan,bank,keys):
        rows=r.validate(read(p),pid,block,tok,stops)
        all_rows.update(zip(part,rows,strict=True))
        hashes.append(sha(p))
    assert len(list((OUT/'batches').glob('*.json')))==len(hashes) and len(all_rows)==len(keys)
    return dict(plan=digest(plan),stack=sha(STACK),batches=digest(hashes),count=len(keys)),all_rows

def guard():
    assert not (D/'STOP').exists() and shutil.disk_usage(D).free>40*2**30 and not MET.exists()

def gpu(plan,bank,keys):
    from swarm.ours_a12 import resident_engine
    guard()
    assert not SEAL.exists()
    engine=resident_engine(r.BASE,async_scheduling=False,logits_processors=['swarm.ours_a16_logits:FirstTokenProcessor'])
    try:
        assert engine.lora is None and engine.reset_cache()
        commit(STACK,dict(stack=engine.stack,template=r.probe(engine.tokenizer)))
        for p,pid,block,part in batches(plan,bank,keys):
            guard()
            assert engine.lora is None
            n,name,head,start,requests=block
            if not p.exists():
                calls=engine.generate(requests)
                rows=[r.record(q,c) for q,c in zip(requests,calls,strict=True)]
                blob=dict(plan_id=pid,index=n,cell=name,head=head,start=start,rows=rows,
                          sha256=digest(rows),adapter_id=0,export_sha256=None)
                r.validate(blob,pid,block)
                commit(p,blob)
            else:
                r.validate(read(p),pid,block)
            if n==1 or n%25==0 or start+len(part)==len(keys):print('saved',start+len(part),'/',len(keys),flush=True)
    finally:
        engine.close()
    commit(GEN,audit(plan,bank,keys)[0])

def seal(plan,bank,keys):
    from verify_runs import tokenizer_setup
    guard()
    tok,stops=tokenizer_setup()
    stack=read(STACK)
    required=dict(model_revision=r.REV,tokenizer_revision=r.REV,stop_token_ids=stops,seed=20261126,
                  dtype='bfloat16',enable_lora=True,enable_prefix_caching=True,
                  max_model_len=40960,batch_invariant=False,async_scheduling=False)
    assert required.items()<=stack['stack'].items() and r.probe(tok)==stack['template']
    assert read(GEN)==audit(plan,bank,keys,tok,stops)[0]
    commit(SEAL,dict(generated=sha(GEN),verified=len(keys),slots=plan['rows'],labels_opened=False))
    print('sealed',sha(SEAL),flush=True)

def score(plan,slots,bank,keys):
    assert read(SEAL)==dict(generated=sha(GEN),verified=len(keys),slots=len(slots),labels_opened=False)
    manifest,lookup=audit(plan,bank,keys)
    assert manifest==read(GEN)
    path=r.OLD/'plan/clean/held.labels.jsonl'
    assert sha(path)==r.LABEL_SHA
    gold=list(lines(path))
    assert [g['id'] for g in gold]==read(r.SPLIT)['held'] and len(gold)==300
    grades={}
    rows=[]
    for meta,h,_ in slots:
        assert gold[meta['item']]['id']==lookup[h]['problem']
        if h not in grades: grades[h]=r.grade(lookup[h],gold[meta['item']])
        rows.append(dict(meta,**grades[h]))
    assert len(grades)==len(keys) and sha(path)==r.LABEL_SHA
    assert audit(plan,bank,keys)[0]==manifest
    prior=read(r.MATRIX)['runs']
    controls={}
    for rule in ('full','empty'):
        for arm in ARMS:
            pairs=[(m,prior[(f"{arm}-s{m['seed']}" if rule=='full' else 'base')+'__base__'+rule][m['item']])
                   for m in rows if m['arm']==arm and m['rule']==rule]
            assert len(pairs)==900 and all(x['prompt_tokens']==y['prompt_tokens'] for x,y in pairs)
            controls[rule+'_'+arm]=dict(old=sum(y['em'] for x,y in pairs),new=sum(x['em'] for x,y in pairs),
                different={k:sum(x[k]!=y[k] for x,y in pairs) for k in ('em','f1','completion_tokens','cut','parsable')})
    assert [controls['full_'+a]['old'] for a in ARMS]==[292,400,391]
    commit(MET,dict(rows=rows,clusters=read(D/'clusters.json')))
    commit(OUT/'receipt.json',dict(controls=controls,design=plan,manifest=manifest,seal=read(SEAL),
           metrics=sha(MET),prompt_total=sum(x['prompt_tokens'] for x in lookup.values()),
           completion_total=sum(x['completion_tokens'] for x in lookup.values())))
    print('scored',len(rows),sha(MET),flush=True)

if __name__=='__main__':
    phase=sys.argv[1]
    if not __debug__:raise RuntimeError('do not disable assertions')
    if phase!='gpu': assert os.environ['CUDA_VISIBLE_DEVICES']==''
    plan,slots,bank,keys=prepare()
    if phase=='gpu': gpu(plan,bank,keys)
    elif phase=='seal': seal(plan,bank,keys)
    elif phase=='score': score(plan,slots,bank,keys)
    elif phase!='check': raise ValueError(phase)
