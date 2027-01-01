"""Grade locally after transfer of sealed numerical decisions. No generated text required."""
from pathlib import Path
import gzip,hashlib,json
from collections import Counter,defaultdict
from itertools import product
import numpy as np
from analyze import exact,holm,resampling

D=Path(__file__).resolve().parent.parent/'team'
ARMS=('S','F-CS','F-GS')
HEADS=['base']+[f'{a}-s{s}' for a in ARMS for s in (1,2,3)]
CONTROLS=('empty','left','right','full','highest','first')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def grade():
    path=D/'sealed/labels.jsonl'
    assert sha(path)=='cb9c38a7c3e040802b1b2294226fc1574b031a089179c47eb6fc844b6916d779'
    labels={x['id']:x for x in map(json.loads,path.read_text('ascii').splitlines())}
    p=D/'decisions.json.gz'
    seal=read(D/'seal.json')
    manifest=D.parent/'qa/team.sha256'
    assert seal['design']==sha(manifest) and seal['stack']==sha(D/'stack.json')
    for line in manifest.read_text('ascii').splitlines():
        expected,name=line.split()
        file=D/name.removeprefix('allocation/') if name.startswith('allocation/') else manifest.parent/name
        assert sha(file)==expected
    assert sha(p)==seal['predictions'] and seal['n']==45*256
    with gzip.open(p) as f:rows=json.load(f)
    assert len(rows)==45*256
    bank=defaultdict(dict)
    repeated={}
    failures=Counter()
    selection={}
    celltypes={(k,'base') for k in CONTROLS}|{(k,h) for h in HEADS for k in ['fixed','dropA','dropB','own'] if h!='base' or k!='own'}
    for x in rows:
        k,h,i=x['rule'],x['h'],x['id']
        assert (k,h) in celltypes and i in labels and i not in bank[k,h]
        assert type(i)==int and 0<=i<256
        assert x['finish'] in ('stop','length')
        assert type(x['prompt_tokens'])==int and 0<x['prompt_tokens']<=40960-192
        assert type(x['completion_tokens'])==int and 0<x['completion_tokens']<=192
        if k in CONTROLS:assert x['selected'] is None
        else:
            assert type(x['selected'])==int and x['selected'] in (0,1,2)
            assert selection.setdefault((h,i),x['selected'])==x['selected']
            if k=='fixed':failures[h]+=2-x['selected']
        e=labels[i]
        d=x['decision']
        head=h if k=='own' else 'base'
        key=head,x['signature']
        identity=d,x['completion_tokens'],x['finish']
        assert repeated.setdefault(key,identity)==identity
        assert type(d)==list and len(d)==3 and all(type(v)==int and v>=0 for v in d) or d is None
        legal=d is not None and all(a<=n for a,n in zip(d,e['counts'],strict=True))
        value=0
        if legal:
            value=sum(t*v for t,v in zip(d,e['a']))*sum((n-t)*v for t,n,v in zip(d,e['counts'],e['b']))
        assert 0<=value<=e['product'] and (value==e['product'])==(d==e['optimal'])
        bank[k,h][i]=[int(d==e['optimal']),value/e['product'],int(legal),int(x['finish']=='length'),x['prompt_tokens'],x['completion_tokens'],int(x['selected']==2)]
    assert set(bank)==celltypes and all(set(d)==set(range(256)) for d in bank.values())
    for k,n in [('empty',55),('left',128),('right',128)]:
        assert sum(d[0] for d in bank[k,'base'].values())<=n
    for h in HEADS:
        for k in ('dropA','dropB'):assert sum(d[0] for d in bank[k,h].values())<=128
    scores={};counts=[]
    for k,h in sorted(celltypes):
        a=h.split('-s')[0] if h!='base' else h
        idx=k,a
        if idx in scores:continue
        arms=['base'] if a=='base' else [a+'-s'+str(i) for i in (1,2,3)]
        t=np.array([[bank[k,s][i] for i in range(256)] for s in arms])
        scores[idx]=t[:,:,0].sum(0).astype(int)*(3//len(arms))
        m=t.mean((0,1))
        counts.append(dict(rule=k,arm=a,total=256*len(arms),correct=int(t[:,:,0].sum()),by_seed=t[:,:,0].sum(1).astype(int).tolist(),
                       em=100*m[0],relative_product=100*m[1],valid=100*m[2],trunc=100*m[3],prompt=m[4],completion=m[5],
                       both_valid_senders=100*m[6] if k in ('fixed','own') else None))
    pairs=[((k,a),(k,b)) for k in ['fixed','own'] for a,b in [('S','F-GS'),('F-CS','F-GS'),('S','F-CS')]]
    pairs+=[(('fixed',a),(k,a)) for a in (*ARMS,'base') for k in ('dropA','dropB')]
    out={'seal':seal,'scores':counts,'distinct_allocator_calls':len(repeated)}
    assert len(selection)==2560 and all(failures[h]%2==0 for h in HEADS)
    out['sender_failures_per_256']={h:failures[h]//2 for h in HEADS}
    for kind in ('block','counts'):
        order={}
        labels_ix=[]
        for i in range(256):
            g=str(labels[i][kind])
            labels_ix.append(order.setdefault(g,len(order)))
        assert len(order)==(64 if kind=='block' else 20)
        w,den=resampling(np.array(labels_ix))
        tests=[];ps=[]
        for x,y in pairs:
            delta=scores[x]-scores[y]
            sums=np.bincount(labels_ix,weights=delta).astype(int)
            p,_=exact(sums)
            ps.append(p)
            vals=w@sums/den*(100/3)
            tests.append(dict(left=x,right=y,delta=100*float(delta.sum())/768,ci=np.percentile(vals,[2.5,97.5]).tolist(),p=float(p),sums=sums.tolist()))
        for t,v in zip(tests,holm(ps),strict=True):t['holm']=float(v)
        out[kind]=tests
    return out
if __name__=='__main__':
    results=grade()
    path=D/'summary.json'
    s=json.dumps(results,allow_nan=False,indent=2)+'\n'
    if path.exists():assert path.read_text('utf8')==s
    else:path.write_text(s,'utf8',newline='\n')
    print('Allocation summary, 45 arms of 256 decisions, 14 contrasts',sha(path))
