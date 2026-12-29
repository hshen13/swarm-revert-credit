"""Post hoc comparison of two existing eight-card visibility policies. No generation."""
from check_first import inputs, sample_counts, contrast
from pathlib import Path
from zipfile import ZipFile
import numpy as np, json
H=Path(__file__).resolve().parent
def read(name):
    z=H.parent/'Upload'/'03-Software.zip'
    if z.exists():
        with ZipFile(z) as f: return json.loads(f.read(name))
    return json.loads((H.parents[1]/name).read_bytes())
_,(live,_,_,_)=inputs()
w=sample_counts(live['clusters'])
runs=live['runs']|read('interventions/derived/gate_observations.json')|read('extension/qa/audit_numeric.json')['observations']
memory=read('memory/results/metrics.json')
assert len(memory)==10500
def arm(name):
    return ['base'] if name=='base' else [name+'-s'+str(i) for i in (1,2,3)]
def all_cards(name):
    a=[x for m in arm(name) for x in runs[m]]
    return [len(a),sum(x['accepted_cards'] for x in a),sum(x['em'] for x in a)]
names=['base','F-GS','F-GP','S','F-CS','F-RP','BL-SHARP','BL-CCPO','BL-LEAD-8']
res={'n_cards_correct':{m:all_cards(m) for m in names}}
def grid(m,v):
    rows={name:sorted((x for x in memory if x['policy']==name and x['memory']==v),key=lambda x:x['item']) for name in arm(m)}
    for name,r in rows.items():
        assert [x['item'] for x in r]==list(range(300))
        if v=='full':
            for a,b in zip(r,runs[name],strict=True):
                assert a['em']==b['em'] and a['posted']==b['accepted_cards']
                assert a['calls']==b['calls'] and a['completion_tokens']==b['completion_tokens']
        elif v in ('bm25','recent','scale'):assert all(x['shown_cards']<=8*x['reads'] for x in r)
    return {k:np.asarray([[x[k] for x in rows[n]] for n in arm(m)]) for k in ('em','shown_cards','reads','posted')}
group=np.array([[x['em'] for x in runs[n]] for n in arm('F-GS')])
family={}
for m in ['S','F-CS','base']:
    d={v:grid(m,v) for v in ('full','recent','bm25','scale','clean')}
    avg={v:{k:int(a.sum()) for k,a in q.items()} for v,q in d.items()}
    def ci(a,b):
        x=a-b
        if x.shape[0]==1:x=np.repeat(x,3,axis=0)
        return dict(seed_net=(a-b).sum(axis=1).tolist(),cluster_pp=contrast(x,w))
    avg['bm25_minus_recent']=ci(d['bm25']['em'],d['recent']['em'])
    if m!='base':
        for v in ('recent','bm25'):
            avg[v+'_minus_full_group']=ci(d[v]['em'],group)
    res[m]=avg
    from itertools import combinations
    from collections import Counter
    from fractions import Fraction
    for hi,lo in combinations(('bm25','recent','full','scale','clean'),2):
        z=(d[hi]['em']-d[lo]['em']).sum(axis=0)
        sums=np.bincount(live['clusters'],weights=z).astype(int)
        assert len(sums)==164
        obs=abs(int(sums.sum()))
        dist=Counter({0:1})
        for n in sums:
            if not n: continue
            tmp=Counter()
            for k,count in dist.items():
                tmp[k+int(n)]+=count
                tmp[k-int(n)]+=count
            dist=tmp
        family[m+'/'+hi+'-'+lo]=Fraction(sum(x for k,x in dist.items() if abs(k)>=obs),sum(dist.values()))
assert len(family)==30
adj=Fraction(0)
res['posthoc30']={}
for i,(k,p) in enumerate(sorted(family.items(),key=lambda r:r[1])):
    adj=min(1,max(adj,p*(len(family)-i)))
    res['posthoc30'][k]=[float(p),float(adj)]
print(json.dumps(res,indent=2))
