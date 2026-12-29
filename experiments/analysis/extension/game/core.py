"""Team policy and training rewards. Only training score() consults labels."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib, json, math, os, random
from pathlib import Path
import task

SEEDS = (1,2,3)
ARMS = ('group','card','repair','solo')
ROLES = 'ABCD'
def hashof(b):
    return hashlib.sha256(b).hexdigest()
def pack(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
def commit(path,value):
    p=Path(path)
    data=pack(value)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=data: raise ValueError('attempt to change sealed file '+str(p))
    else:
        tmp=p.with_suffix('.part')
        tmp.write_bytes(data)
        os.replace(tmp,p)
    return hashof(data)

def init_seed(seed,*parts):
    return int(hashof(pack([seed,*parts]))[:8],16) % (2**31-1)
def cards(b,c):
    return tuple(sorted({b,c}))
def counterfactual(b,c,priority,arm):
    # None denotes a rejected action. () represents an empty edited board.
    if b!=c: return (c,),(b,)
    if arm not in ('repair','card'): raise ValueError(arm)
    after=(b,) if arm=='repair' else ()
    return (None,after) if priority else (after,None)
def query(x,role,ctx=None):
    return task.prompt(x,role,ctx),task.allowed(x,role)
def sample(ps,rng):
    return rng.choices(range(4),weights=ps,k=1)[0]

def collect(policy,items,arm,seed,step):
    if arm not in ARMS: raise ValueError(arm)
    cache={}
    def feed(keys):
        ask=list(dict.fromkeys(k for k in keys if k not in cache))
        if ask: cache.update(zip(ask,policy(ask),strict=True))
    def choose(keys,role):
        feed(keys)
        return [sample(cache[k],random.Random(init_seed(seed,step,role,i))) for i,k in enumerate(keys)]
    xs=[x for x in items for rep in range(4)]
    if arm=='solo':
        keys=[[query(x,'solo') for x in xs]]
        act=[choose(keys[0],'solo')]
    else:
        keys=[[query(x,'A') for x in xs]]
        act=[choose(keys[0],'A')]
        for role in 'BC':
            keys.append([query(x,role,a) for x,a in zip(xs,act[0])])
            act.append(choose(keys[-1],role))
        keys.append([query(x,'D',cards(b,c)) for x,b,c in zip(xs,*act[1:3])])
        act.append(choose(keys[-1],'D'))
        if arm!='group':
            edits=[counterfactual(b,c,x['priority'],arm) for x,b,c in zip(xs,*act[1:3])]
            feed([query(x,'D',view) for x,pair in zip(xs,edits) for view in pair if view is not None])
    # The fixed training judge sees the requested dock after the original rollout.
    targets=[task.target(x) for x in xs]
    s=[cache[k][y] for k,y in zip(keys[-1],targets)]
    em=[int(y==out) for y,out in zip(targets,act[-1])]
    vals=[]
    hist=[]
    for i,x in enumerate(xs):
        a=[v[i] for v in act]
        credit=[em[i]-s[i]]
        diffs=[]
        if arm!='solo':
            grp=(4*s[i]-sum(s[(i//4)*4:(i//4+1)*4]))/3
            # Shared dispatch signal for every team. Only B and C differ.
            if arm=='group':
                w=[grp,grp]
            else:
                diffs=[cache[query(x,'D',v)][targets[i]] if v is not None else None for v in edits[i]]
                w=[s[i]-d if d is not None else 0. for d in diffs]
            credit=[grp,*w,*credit]
        for k,choice,wt in zip(keys,a,credit,strict=True):
            if choice not in k[i][1] or not math.isfinite(wt): raise ValueError('policy support')
            if wt: vals.append((i//4,k[i],choice,wt,math.log(cache[k[i]][choice])))
        hist.append(dict(block=x['block'],request=x['request'],rep=i%4,actions=a,
                         em=em[i],s=s[i],alt=diffs,weights=credit))
    unique=[len(set(zip(*(v[h:h+4] for v in act)))) for h in range(0,len(xs),4)]
    return vals,dict(rows=hist,distinct=unique,unique_queries=len(cache))

def decisions(policy,items):
    """Full greedy action tables. D sees a canonical set, never an item or an ID."""
    keys=[]
    def q(k):
        keys.append(k)
        return k
    # Enumerating all public inputs avoids choosing evaluation prompts by label.
    specs=[]
    for x in items:
        rec={'dispatch':q(query(x,'A')),'solo':q(query(x,'solo'))}
        for role in 'BC':
            for a in (0,1,2,3,None):
                rec[role+str(a)]=q(query(x,role,a))
            # Pre-assigned convention is an additional no-training comparator.
            for a in range(4):
                prompt,allowed=query(x,role,a)
                extra=' The North clerk should prefer L and the South clerk should prefer R when available.'
                rec['fixed'+role+str(a)]=q((prompt.replace('Choose one fact',extra+' Choose one fact'),allowed))
        for b in range(4):
            for c in range(b,4):
                rec['d'+''.join(map(str,cards(b,c)))]=q(query(x,'D',cards(b,c)))
        rec['d']=q(query(x,'D',()))
        specs.append(rec)
    asks=list(dict.fromkeys(keys))
    probs=dict(zip(asks,policy(asks),strict=True))
    def pick(k):
        a=max(range(4),key=lambda a:probs[k][a])
        assert a in k[1]
        return a
    return [dict(block=x['block'],request=x['request'],out={name:pick(k) for name,k in rec.items()},
                 solo_probs=probs[rec['solo']],probs_hash=hashof(pack([probs[k] for k in rec.values()])),
                 prompts_hash=hashof(pack(list(rec.values())))) for x,rec in zip(items,specs)]
