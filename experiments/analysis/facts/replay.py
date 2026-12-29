"""Offline fact-admission baseline. Run from facts/ beside analysis/ and extension/game/."""
import json,hashlib,re,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
game=here.parent/'extension/game'
sys.path[:0]=[str(here.parent/'analysis'),str(game)]
import task
from analyze import exact,holm
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__ and sha(game/'task.py')=='89f3f060bf7c56f645fb10daddddf4415f09d0011918ad20b10145529470c41f'
assert sha(here/'PLAN.md')=='1a7dd41b29d2bcb674d44ddd1a9572d78933ebb47e0d98758accf226c45bbd78'
def get(p):return json.loads(p.read_bytes())
def emit(path,obj):
    data=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
def accept(prompt,card):
    """Read only the one clerk's ordinary prompt. The item may itself be wrong."""
    item=re.findall(r'^Requested item = ([A-D])$',prompt,re.M)
    assert len(item)==1
    hits=re.findall(r'^Item '+item[0]+r'  ([LR][01](?: [LR][01])?)$',prompt,re.M)
    assert len(hits)==1 and card in range(4)
    return ('L0','L1','R0','R1')[card] in hits[0].split()
def read(out,msgs):
    return out['d'+''.join(map(str,sorted(set(msgs))))]
def sample(split):
    return task.generate(split)
if not __debug__:raise RuntimeError('Use Python without -O')
assert sha(game/'results/seal.json')=='3c0e147cb2289791642cc3f4440cf7439446fb88df7f2336d2215d79359d9b36'
assert sha(game/'results/analysis.json')=='bdf99968c8418962f74ab1854454a7cee04a7d6fdbff967ebe117c9da14d57f7'
assert sha(here.parent/'analysis/analyze.py')=='190b6dd583da3aed8c7df0afc1e3456fe719213aef5147c7bc7bab8eaddb73ca'
seal=get(game/'results/seal.json')['files']
W=sample('test')
arms={'base':['base'],**{p:[p+'-s'+str(i) for i in range(1,4)] for p in ('group','card','repair')}}
pred={}
for family,names in arms.items():
    for name in names:
        path='results/'+name+'.json'
        assert sha(game/path)==seal[path]
        table=get(game/path)['rows']
        rows=sorted(table,key=lambda r:(r['block'],r['request']))
        assert len(rows)==len(W)==256
        saved=[]
        for w,e in zip(W,rows,strict=True):
            assert (e['block'],e['request'])==(w['block'],w['request'])
            z=e['out']
            dispatch=z['dispatch']
            pair=[z[role+str(dispatch)] for role in 'BC']
            accepted=[v for k,v in zip('BC',pair) if accept(task.prompt(w,k,dispatch),v)]
            saved.append(dict(item=dispatch,pair=pair,kept=accepted,live=read(z,pair),filtered=read(z,accepted)))
        pred[name]=saved
emit(here/'predictions.json',pred)
pred=get(here/'predictions.json')
# Only now grade and audit.
old=get(game/'results'/'analysis.json')
assert old['seal_sha256']==sha(game/'results/seal.json')
stats=old['scores']
means,blocks={},{}
for family,names in arms.items():
    records=[]
    for name in names:
        out=[]
        for w,row in zip(W,pred[name],strict=True):
            m=row['item']
            bits=task.facts(w,m)
            assert [v for role,v in zip('BC',row['pair']) if v in task.allowed(w,role) and v==bits[v//2]]==row['kept']
            y=task.target(w)
            x=row['live']==y
            f=row['filtered']==y
            out.append([int(x),int(f),2-len(row['kept']),len(row['kept'])==0,x and not f,
                        f and not x,row['live']!=row['filtered'],m!=task.route(w)])
        records.append(out)
    t=np.asarray(records,dtype=np.int64)
    assert abs(t[:,:,0].mean()-stats[family]['em']['mean'])<1e-10
    a,b,drop,empty,loss,win,change,mis=t.sum((0,1)).tolist()
    assert b-a==win-loss
    n=len(names)*256
    means[family]=dict(n=n,live=100*a/n,filtered=100*b/n,removed=drop,empty=empty,losses=loss,wins=win,changed=change,wrong_dispatch=mis,
                       correct_by_seed=t[:,:,:2].sum(1).tolist())
    blocks[family]=t[:,:,:2].sum(0).reshape(64,4,2).sum(1)*(3//len(names))
rng=np.random.Generator(np.random.PCG64(20261227))
draws=rng.integers(0,64,size=(10000,64))
effects={k:v[:,1]-v[:,0] for k,v in blocks.items()}
for cmp in ('card','base'):effects['filtered repair - '+cmp]=blocks['repair'][:,1]-blocks[cmp][:,1]
p=[exact(v)[0] for v in effects.values()]
adj=holm(p)
tests={}
for (k,v),raw,corrected in zip(effects.items(),p,adj,strict=True):
    tests[k]=dict(gain_pp=float(v.mean()*100/12),ci=np.percentile(v[draws].mean(axis=1)*100/12,[2.5,97.5]).tolist(),p=float(raw),holm=float(corrected))
output=dict(plan=sha(here/'PLAN.md'),digest=sha(here/'predictions.json'),means=means,tests=tests)
emit(here/'summary.json',output)
for name,v in means.items():print(name,v)
for k,v in tests.items():print(k,v)
