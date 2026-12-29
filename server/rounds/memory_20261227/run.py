"""Inference and CPU replay. All 10,500 predictions must seal before opening any held answer."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
from datetime import datetime,timezone
import sys, os, time, gzip, json, shutil, tempfile, hashlib, random
from provision import (POLICIES, ROOT, TMP, REV, SOURCE, SPLIT, ORDER, IN_SHA, ANS_SHA,
                       FREEZE, guard, verify, sha, read, require, adapter)
from clean_io import commit, digest, checkpoint_digest, lines
from run_eval import load_inputs, BASE, probe, serial_metadata
from board import run, MEM
OUT = Path("results")
SEAL = OUT/'seal.json'
METRICS = OUT/'metrics.json'
FINISH = OUT/'complete.json'
def pack(o):
    return json.dumps(o,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def items():
    verify()
    from swarm.runtime import MODEL_CATALOG
    assert MODEL_CATALOG[BASE]['revision']==REV
    role,path,questions=load_inputs(SimpleNamespace(split=Path(SPLIT),dev=False,limit=None))
    assert role=='held' and sha(path)==IN_SHA and len(questions)==300
    assert hashlib.sha256('\n'.join(x.id for x in questions).encode()).hexdigest()==ORDER
    return questions
def target(a,i):
    return OUT/'batches'/a/f'{i:03d}.json.gz'
def save(a,i,state):
    p=target(a,i)
    assert not p.exists() and not SEAL.exists() and not METRICS.exists()
    p.parent.mkdir(parents=True,exist_ok=True)
    data=pack(state)
    obj=gzip.compress(hashlib.sha256(data).hexdigest().encode()+b'\n'+data,compresslevel=5,mtime=0)
    assert len(obj)<200000
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(obj)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def record(req,call,trained):
    meta=serial_metadata(call)
    assert call['action']==req.action and call['problem']==req.problem and call['episode']==req.episode
    assert not call['thinking'] and call['temperature']==.7 and call['adapter']==trained
    assert req.seed==call['seed'] and req.cap==call['cap'] and req.stop_text is None and req.input_ids is None
    assert not trained or req.adapter
    return [digest(asdict(req)),meta['prompt_sha256'],call['prompt_tokens'],call['completion_ids'],
            call['text'],call['finish'],call['cached_prompt_tokens']]

def validate(req,r):
    sig,ph,n,ids,text,finish,cached=r
    assert sig==digest(asdict(req)) and len(ph)==64 and 0<=cached<=n<=40960-req.cap and n>0
    assert all(type(x)==int and x>=0 for x in ids) and 1<=len(ids)<=req.cap and isinstance(text,str)
    assert finish in ('stop','length')
    return dict(text=text,action=req.action,finish=finish,seed=req.seed,cap=req.cap,start=0.,end=0.,
                sequence_start=0.,sequence_end=0.,thinking=False,temperature=.7,prompt_tokens=n,
                completion_tokens=len(ids),cached_prompt_tokens=cached)

def generate(engine,a,i,item,freeze):
    trained=a!='base'
    state=dict(policy=a,item=i,freeze=freeze,identity=digest(item.id),arms={})
    order=list(MEM[1:])
    random.Random(62027+i).shuffle(order)
    for mode in ['full',*order]:
        assert engine.reset_cache()
        tape=[]
        start=time.monotonic()
        def invoke(requests):
            if not tape:
                assert len(requests)==16 and all(x.action==f'wave:1:reader:{k}' for k,x in enumerate(requests))
                if mode!='full':
                    tape.extend(state['prefix'])
                    return [validate(q,c) for q,c in zip(requests,state['prefix'],strict=True)]
            calls=engine.generate(requests)
            if not tape:
                # All five branches resume with empty prefix caches after the shared first wave.
                assert mode=="full" and engine.reset_cache()
            block=[record(q,c,trained) for q,c in zip(requests,calls,strict=True)]
            tape.extend(block)
            return [validate(q,c) for q,c in zip(requests,block,strict=True)]
        output=run(item,mode,trained,invoke)
        if mode=='full':state['prefix']=tape[:16]
        assert 17<=len(tape)<=67
        state['arms'][mode]=[tape[16:],digest(output),time.monotonic()-start]
    return state

def worker(a):
    from swarm.ours_a12 import resident_engine,select_adapter
    from swarm.ours_a42 import qwen_serving_adapter
    assert a in POLICIES and not SEAL.exists() and not METRICS.exists()
    qs=items()
    frozen=sha(FREEZE)
    with tempfile.TemporaryDirectory(dir=TMP) as temp:
        if a!='base':
            expected=read('checkpoints.json')[a]
            for name in expected:shutil.copyfile(adapter(a)/name,Path(temp)/name)
            assert checkpoint_digest(Path(temp))==expected
            export=qwen_serving_adapter(Path(temp))
            assert checkpoint_digest(export)==dict(expected,**{'adapter_model.safetensors':read('weights.json')[a][1]})
        engine=resident_engine(BASE,async_scheduling=False,logits_processors=['swarm.ours_a16_logits:FirstTokenProcessor'])
        try:
            if a!='base':select_adapter(engine,export,8)
            assert engine.reset_cache()
            commit(OUT/'stacks'/f'{a}.json',dict(stack=engine.stack,stops=engine.stops,
                    template=probe(engine.tokenizer),freeze=frozen))
            for i,item in enumerate(qs):
                guard()
                if target(a,i).is_file():
                    unpack(a,i,item,frozen)
                    continue
                state=generate(engine,a,i,item,frozen)
                save(a,i,state)
                if i==0 or (i+1)%10==0:print(a,i+1,'/300 complete sets',flush=True)
        finally:
            engine.close()
    verify()

def unpack(a,i,item,frozen):
    h,raw=gzip.decompress(target(a,i).read_bytes()).split(b'\n',1)
    assert hashlib.sha256(raw).hexdigest().encode()==h
    b=json.loads(raw)
    assert (b['policy'],b['item'],b['freeze'],b['identity'])==(a,i,frozen,digest(item.id))
    assert set(b['arms'])==set(MEM) and len(b['prefix'])==16
    return b

def reference(item,tape,trained,out):
    from swarm.ours_a13_relay import episode
    flow=episode(item,16,triggered_relay=True,initial_board=(),score_outcome=False,train_answerer=trained)
    series=iter(tape)
    queries=next(flow)
    while True:
        data=[validate(q,next(series)) for q in queries]
        try:queries=flow.send(data)
        except StopIteration as e:
            assert next(series,None) is None
            assert e.value['answer']==out['answer'] and e.value['waves'][-1]['board']==out['visible']
            return

def replay(a,i,item,blob,tokenizer,stops):
    from swarm.runtime import prompt_ids
    trained=a!='base'
    results=[]
    prompt_cache={}
    for mode in MEM:
        tail,expected,_=blob['arms'][mode]
        tape=blob['prefix']+tail
        stream=iter(tape)
        def invoke(requests):
            replies=[]
            for q in requests:
                r=next(stream)
                c=validate(q,r)
                assert not trained or q.adapter
                if r[0] not in prompt_cache:
                    tok=list(prompt_ids(tokenizer,q.text,False,system=q.system))
                    prompt_cache[r[0]]=(digest(tok),len(tok))
                assert prompt_cache[r[0]]==(r[1],r[2]),'prompt token mismatch'
                ids=r[3]
                shown=ids[:-1] if ids[-1] in stops else ids
                assert tokenizer.decode(shown,skip_special_tokens=False)==r[4],'completion mismatch'
                replies.append(c)
            return replies
        out=run(item,mode,trained,invoke)
        assert digest(out)==expected and next(stream,None) is None
        if mode=='full':reference(item,tape,trained,out)
        assert len(tape)<=67 and sum(len(c[3]) for c in tape)<=2096
        m={k:v for k,v in out.items() if type(v)==int}
        m.update(policy=a,item=i,memory=mode,calls=len(tape),completion_tokens=sum(len(c[3]) for c in tape),
                 prompt_tokens=sum(c[2] for c in tape),cut=int(any(c[5]=='length' for c in tape)),
                 invalid_answer=int(out['answer'] is None))
        results.append((m,out['answer']))
    return results

def inventory():
    return {str(p):sha(p) for p in sorted([*(OUT/'batches').glob('*/*.json.gz'),*(OUT/'stacks').glob('*.json')])}

def seal_and_score():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    from swarm.scoring import score,qa_normalize
    qs=items()
    tokenizer=AutoTokenizer.from_pretrained(snapshot(BASE),local_files_only=True)
    freeze=sha(FREEZE)
    before=inventory()
    assert len(before)==2107 and (not METRICS.exists() or SEAL.exists())
    records=[]
    for a in POLICIES:
        stack=read(OUT/'stacks'/f'{a}.json')
        assert stack['template']==probe(tokenizer) and stack['freeze']==freeze
        for i,item in enumerate(qs):
            b=unpack(a,i,item,freeze)
            records.extend(replay(a,i,item,b,tokenizer,stack['stops']))
            if i%50==49:print('audited',a,i+1,flush=True)
    verify()
    assert len(records)==10500 and before==inventory()
    commit(SEAL,dict(files=before,freeze=freeze,n=len(records),order=ORDER,all_replayed=True))
    assert read(SEAL)['files']==inventory()
    print('sealed 10500 episodes before scoring',datetime.now(timezone.utc),flush=True)
    label_file=SOURCE/'plan/clean/held.labels.jsonl'
    assert sha(label_file)==ANS_SHA
    gold=list(lines(label_file))
    lookup={x['id']:x['answers'] for x in gold}
    assert len(gold)==len(lookup)==300 and set(lookup)=={q.id for q in qs}
    metrics=[]
    for m,pred in records:
        y=lookup[qs[m['item']].id]
        em,f=score(pred,y,'T1')
        assert em==int(pred is not None and qa_normalize(pred) in set(map(qa_normalize,y)))
        metrics.append(dict(m,em=int(em),f1=float(f)))
    verify()
    assert before==inventory() and sha(label_file)==ANS_SHA
    commit(METRICS,metrics)
    commit(FINISH,dict(seal_sha256=sha(SEAL),metrics_sha256=sha(METRICS),n=len(metrics),freeze=freeze,order=ORDER))
    print('complete',sha(FINISH),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='audit':seal_and_score()
    elif sys.argv[1]=='gpu':worker(sys.argv[2])
    else:raise ValueError('unknown operation')
