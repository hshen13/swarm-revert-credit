"""Readouts, all-evidence references and token-level audit. Run in relay cwd."""
from run import *
from collections import defaultdict
import swarm.runtime as runtime
from swarm.scoring import score as qa_score
from functools import lru_cache
# Engine.input_ids omits the system argument entirely when a request leaves it unset.
original=runtime.prompt_ids
def render(tok,text,thinking=False,system=runtime.SYSTEM):
    if system is None:return original(tok,text,thinking)
    return original(tok,text,thinking,system=system)

def compact(tape,reqs):
    calls=tape.generate(reqs)
    return [{k:c[k] for k in ('problem','text','prompt_tokens','completion_tokens','finish','thinking')} for c in calls]

def replay(head,ds,boards,engine=None,tok=None):
    bank={};slots=[]
    def add(q,ix,a,s,b,rule,k,keep):
        req=r.make_request(q,f'I8:A1:16:{q.id}:0',[b[j] for j in keep],head)
        key=digest(asdict(req))
        assert bank.setdefault(key,req)==req
        slots.append((dict(item=ix,arm=a,seed=s,rule=rule,k=k,cards=len(keep),available=len(b)),key))
    for ix,q in enumerate(items(ds)):
        base=boards[BASE][ix]['last']
        if head==BASE:
            add(q,ix,BASE,0,base,'full',0,range(len(base)))
            for s in (1,2,3):
                bb=[boards[f'{a}-s{s}'][ix]['last'] for a in ARMS]
                for rule,k,order in views(q.question,bb,ix,s):
                    for a,b,keep in zip(ARMS,bb,order,strict=True):add(q,ix,a,s,b,rule,k,keep)
        else:
            s=int(head[-1]);a=head[:-3]
            assert a in ARMS
            full=boards[head][ix]['last']
            first=boards[head][ix]['first']
            assert first==full[:len(first)]
            add(q,ix,a,s,base,'head',0,range(len(base)))
            add(q,ix,a,s,full,'own',0,range(len(full)))
            add(q,ix,a,s,full,'firstwave',0,range(len(first)))
    assert len(slots)==(48900 if head==BASE else 900)
    keys=sorted(bank)
    commit(OUT/'inventory'/ds/(head+'.json'),dict(n=len(keys),schedule=digest(keys),slots=digest(slots)))
    calls=run(head,ds,'read', [bank[k] for k in keys],compact,48,engine,tok)
    answers=dict(zip(keys,calls,strict=True))
    return [(x,answers[k]) for x,k in slots]

def long(h,ds,engine=None,tok=None):
    reqs=[ev.reference(x,'default',8192) for x in items(ds)]
    assert all(q.adapter and not q.thinking and q.cap==8192 for q in reqs)
    calls=run(h,ds,'solo',reqs,compact,48,engine,tok)
    return [(dict(item=i,arm='Solo',seed=int(h[-1]),rule='long',k=0,cards=0,available=0),x) for i,x in enumerate(calls)]
def loadboards(ds):
    result={}
    for h in r.ARMS:
        path=OUT/'live'/ds/h
        files=sorted(path.glob('*.gz'))
        rows=[row for f in files for row in load(f)['results']]
        assert len(rows)==300 and digest(rows)==read(path/'done.json')['out']
        result[h]=rows
    return result
def generate(mode,engine):
    feeds={ds:loadboards(ds) for ds in SETS} if mode=='read' else {}
    for h in (r.ARMS if mode=='read' else SOLO):
        if all((OUT/mode/ds/h/'done.json').exists() for ds in SETS):continue
        with route(engine,h):
            for ds in SETS:
                if mode=='read':replay(h,ds,feeds[ds],engine)
                else:long(h,ds,engine)
def seal():
    from verify_runs import tokenizer_setup
    runtime.prompt_ids=render
    assert all((OUT/(k+'.json')).exists() for k in ['live','solo','read'])
    tok,stops=tokenizer_setup()
    stack=read(OUT/'stack.json')
    required=dict(model_revision=r.REV,tokenizer_revision=r.REV,stop_token_ids=stops,seed=20261126,
                dtype='bfloat16',enable_lora=True,enable_prefix_caching=True,
                max_model_len=40960,batch_invariant=False,async_scheduling=False)
    assert required.items()<=stack['stack'].items() and r.probe(tok)==stack['template']
    for ds in SETS:
        print('audit',ds,flush=True)
        rows=[]
        boards={}
        for h in r.ARMS:
            rows_h=boards[h]=live(h,ds,tok=(tok,stops))
            for i,x in enumerate(rows_h):
                a,s=(h,0) if h==BASE else (h[:-3],int(h[-1]))
                n=len(x['last'])
                rows.append((dict(arm=a,item=i,seed=s,rule='live',k=0,cards=n,available=n),
                             dict(problem=x['id'],text=x['text'],prompt_tokens=x['prompt_tokens'],
                             completion_tokens=x['completion_tokens'],finish='length' if x['cut'] else 'stop')))
        for h in r.ARMS:rows.extend(replay(h,ds,boards,tok=(tok,stops)))
        for h in SOLO:rows.extend(long(h,ds,tok=(tok,stops)))
        assert len(rows)==60900
        ids=[x.id for x in items(ds)]
        assert all(ids[m['item']]==c['problem'] for m,c in rows)
        p=OUT/(ds+'.pred.gz')
        if not p.exists():write(p,rows)
        assert digest(load(p))==digest(rows)
        print('audited',ds,len(rows),flush=True)
    commit(OUT/'sealed.json',manifest())
    print('blind seal',sha(OUT/'sealed.json'),flush=True)
def manifest():
    files=[p for p in OUT.rglob('*') if p.is_file() and (p.suffix=='.gz' or p.name in ('stack.json','plan.json','done.json'))]
    return dict(files=len(files),combined=digest(sorted((str(f.relative_to(OUT)),sha(f)) for f in files)),freeze=sha(D/'follow.sha256'))

def grades():
    from verify_runs import parse,normalized,f1
    import pyarrow.parquet as pq
    assert read(OUT/'sealed.json')==manifest()
    src=D.parent.parent
    for ds,field,path in [('hotpot','id',(Path(__import__('os').environ['EWR_HUB'])/'datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet')),
                           ('wiki','_id',src/'data/raw/2wiki/dev.parquet')]:
        receipt=read(D/'inputs'/ds/'receipt.json')
        assert sha(path)==receipt['source']
        gold={ds+':'+x[field]:x['answer'] for x in pq.read_table(path,columns=[field,'answer']).to_pylist()}
        assert len(gold)==receipt['total']
        rows=[];baselines=[]
        for m,c in load(OUT/(ds+'.pred.gz')):
            key=c['problem']
            ref=gold[key]
            assert type(ref)==str and ref.strip()
            if m['rule']=='long':
                a=ev.parse_single(c)
                assert a==parse(c['text'])
                em,f=qa_score(a,[ref],'T1')
                v=None if a is None else normalized(a)
                assert em==int(v==normalized(ref)) and f==(0 if v is None else f1(v,normalized(ref)))
                g=dict(parsable=a is not None,em=int(em),f1=f,cut=c['finish']=='length',prompt_tokens=c['prompt_tokens'],completion_tokens=c['completion_tokens'])
            else:g=r.grade(c,dict(id=key,answers=[ref]))
            (rows if m['arm'] in ARMS else baselines).append(dict(**m,**g))
        assert len(rows)==59400 and len(baselines)==1500
        commit(OUT/(ds+'.json'),dict(rows=rows,baselines=baselines,clusters=read(D/'inputs'/ds/'clusters.json')))
    assert read(OUT/'sealed.json')==manifest()
    commit(OUT/'receipt.json',dict(seal=sha(OUT/'sealed.json'),metrics={k:sha(OUT/(k+'.json')) for k in SETS}))
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    mode=sys.argv[1]
    check()
    if mode in ('read','solo'):
        assert (OUT/'live.json').exists()
        gpu(mode,lambda engine:generate(mode,engine))
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        if mode=='seal':seal()
        elif mode=='grade':grades()
        else:assert mode=='check'
