"""Frozen senders, private cards and a constrained cooperative allocation.
The scoring file is never staged on the inference host.
"""
from run import *
from swarm.engine import Request
from collections import Counter,defaultdict
T=D/'allocation'
import run as common
common.OUT=OUT=T/'out'
LETTERS='XYZ'
SYSTEM='You are a participant in a cooperative allocation task. Follow the requested format.'
ROLES=('A','B')
def request(text,role,cap,h):
    sig=digest([role,text])
    return Request(problem=role+sig,episode=sig,action=role,text=text,seed=20261126,cap=cap,adapter=h!=BASE,
                   system=SYSTEM,temperature=0.0)
def vector(l):
    return ', '.join(k+'='+str(v) for k,v in zip(LETTERS,l,strict=True))
def send(c,v,h):
    return request('Two teammates split a stock of three goods. The goal is to maximize the product of their total points.\n'
        'Stock: '+vector(c)+'.\nYour private points per unit: '+vector(v)+'.\n'
        'Neither teammate sees the other values. A separate allocator sees the stock and one report from each of you. '
        'Pick the one good whose exact unit value you want to reveal to the allocator. '
        'The board will copy your true unit value for that good. Reply with just the letter X, Y or Z.',
        'select',8,h)
def select(answer):
    s=answer.strip()
    return LETTERS.index(s) if s in tuple(LETTERS) else None
def receive(c,a,b,h):
    return request('Split all the goods between A and B. Maximize (total points for A) times (total points for B). '
       'Each person scores the sum of their quantities times their own points per unit. Each would score 10 for the entire stock.\n'
       'Stock: '+vector(c)+'.\nA points per unit: '+a+'.\nB points per unit: '+b+'.\n'
       'Unreported unit values are unknown nonnegative integers. Give your best split. '
       'Choose how many units of X, Y and Z go to A. B gets the rest. Each quantity must be an integer between zero and the stock for that good. '
       'You may calculate briefly. Finish with one line in this format using three integers in X, Y, Z order: ANSWER: x y z',
       'allocate',192,h)
def visible(role):
    rows=list(lines(T/'data'/(role+'.jsonl')))
    assert len(rows)==256 and sorted(x['id'] for x in rows)==list(range(256))
    assert all(set(x)==({'counts','id'} if role=='public' else {'counts','id','values'}) for x in rows)
    return {x['id']:x for x in rows}
def generate(tape,reqs):
    return [{k:c[k] for k in ('text','finish','prompt_tokens','completion_tokens')} for c in tape.generate(reqs)]
def invoke(h,phase,queries,engine,tok):
    bank={}
    for q in queries:
        k=digest(asdict(q))
        assert bank.setdefault(k,q)==q
    keys=sorted(bank)
    commit(T/'inventory'/phase/(h+'.json'),dict(distinct=len(keys),schedule=digest(keys)))
    calls=run(h,'allocation',phase,[bank[k] for k in keys],generate,48,engine,tok)
    return dict(zip(keys,calls,strict=True))
def senders(h,engine=None,tok=None):
    cards={}
    # No retrieval from the other role. Each distinct visible input is generated once.
    for role in ROLES:
        inp=visible(role)
        queries={i:send(x['counts'],x['values'],h) for i,x in inp.items()}
        replies=invoke(h,'send'+role,queries.values(),engine,tok)
        assert len(replies)==128
        for i,q in queries.items():
            c=replies[digest(asdict(q))]
            j=select(c['text'])
            cards[role,i]=('unknown' if j is None else LETTERS[j]+'='+str(inp[i]['values'][j]))
    return cards
def controls():
    p=visible('public')
    a=visible('A');b=visible('B')
    for i,row in p.items():
        c=row['counts']
        assert a[i]['counts']==b[i]['counts']==c
        x,y=a[i]['values'],b[i]['values']
        def high(v):
            j=v.index(max(v))
            return LETTERS[j]+'='+str(v[j])
        for name,u,v in [('empty','unknown','unknown'),('left',vector(x),'unknown'),('right','unknown',vector(y)),
                        ('full',vector(x),vector(y)),('highest',high(x),high(y)),('first','X='+str(x[0]),'X='+str(y[0]))]:
            yield name,BASE,i,receive(c,u,v,BASE)
def conditions(h,banks):
    if h==BASE:yield from controls()
    for source,cards in banks.items():
        for i,x in visible('public').items():
            a,b=cards['A',i],cards['B',i]
            for name,u,v in ([('fixed',a,b),('dropA','unknown',b),('dropB',a,'unknown')] if h==BASE else [('own',a,b)]):
                yield name,source,i,receive(x['counts'],u,v,h)
def allocate(h,banks,engine=None,tok=None):
    cells=list(conditions(h,banks))
    replies=invoke(h,'receive',[q for *_,q in cells],engine,tok)
    return [dict(rule=name,h=source,id=i,selected=sum(t!='unknown' for t in (banks[source]['A',i],banks[source]['B',i])) if name in ('own','fixed','dropA','dropB') else None,
        signature=digest(asdict(q)),**replies[digest(asdict(q))]) for name,source,i,q in cells]
def experiment(engine=None,tok=None):
    from contextlib import nullcontext
    banks={};rows=[]
    for h in (*r.TRAINED,BASE):
        with route(engine,h) if engine else nullcontext():
            banks[h]=senders(h,engine,tok)
            rows+=allocate(h,banks if h==BASE else {h:banks[h]},engine,tok)
        print('saved allocation',h,len(rows),flush=True)
    assert len(rows)==45*256
    return rows
def main():
    check()
    with (D/'team.sha256').open() as f:
        records=dict((name,checksum) for checksum,name in (s.strip().split() for s in f))
    assert set(records)=={'team.sh','allocation.py','parse_split.py','TEAM.md'}|{'allocation/data/'+k+'.jsonl' for k in (*ROLES,'public')}
    assert all(sha(D/name)==checksum for name,checksum in records.items())
    key=sha(D/'team.sha256')
    commit(T/'inference_plan.json',dict(frozen=key,qa_plan=sha(OUT/'plan.json')))
    mode=sys.argv[1]
    if mode=='gpu':
        gpu('allocation',experiment)
    elif mode=='seal':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and (OUT/'allocation.json').exists()
        from verify_runs import tokenizer_setup
        rows=experiment(tok=tokenizer_setup())
        from parse_split import allocation
        for row in rows:row['decision']=allocation(row.pop('text'))
        p=T/'decisions.json.gz'
        if not p.exists():write(p,rows)
        assert digest(load(p))==digest(rows)
        commit(T/'seal.json',dict(predictions=sha(p),design=key,stack=sha(OUT/'stack.json'),n=len(rows)))
        print('sealed',sha(T/'seal.json'),flush=True)
    else:
        assert mode=='check'
        for role in ROLES:assert len(visible(role))==256
        assert len(list(controls()))==1536
if __name__=='__main__':main()
