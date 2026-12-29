"""Supplementary CPU checks. Run after scoring. No labels, text or GPU needed."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def main():
    work=Path(__file__).resolve().parent
    d=work/'out'
    receipt=read(d/'receipt.json')
    assert sha256((d/'metrics.json').read_bytes()).hexdigest()==receipt['metrics']
    raw=read(d/'metrics.json')
    result=read(d/'summary.json')
    ix=read(work/'strict.json')
    assert len(ix)==300 and sum(ix)==95
    labels=np.array(raw['clusters'])
    assert raw['clusters']==read(work/'clusters.json')
    table={(m['arm'],m['seed'],m['item'],m['rule'],m['k']):m for m in raw['rows']}
    assert len(table)==len(raw['rows'])==48600
    grid=[(t,k) for t in ['recent','first','bm25','random'] for k in [1,2,4,8]]
    arms=['F-GS','F-CS','S']
    def observable(row):
        return tuple(row[n] for n in ('em','f1','parsable','cut','prompt_tokens','completion_tokens'))
    retained={str(k):Counter({a:0 for a in arms}) for k in [1,2,4,8]}
    for i in range(300):
        empty=observable(table['S',1,i,'empty',0])
        for j in [1,2,3]:
            full={a:table[a,j,i,'full',0] for a in arms}
            shortest=min(x['cards'] for x in full.values())
            for a in arms:
                assert observable(table[a,j,i,'empty',0])==empty
                for t,k in grid:
                    row=table[a,j,i,t,k]
                    assert row['cards']==min(k,shortest)
                    if not row['cards']: assert observable(row)==empty
                    if row['cards']==full[a]['cards']:
                        assert observable(row)==observable(full[a])
                        if t=='first':retained[str(k)][a]+=1
                    if k>1 and row['cards']<=k//2:
                        assert observable(row)==observable(table[a,j,i,t,k//2])
    # Reconstruct integer contrasts with a different ordering. No question-level export.
    def values(a,views):
        return np.array([[sum(int(table[a,j,i,t,k]['em']) for t,k in views)
                        for i in range(300)] for j in (1,2,3)])
    matched={a:values(a,grid) for a in arms}
    total={a:values(a,[('full',0)]) for a in arms}
    def draw(v,scale,mask):
        lab,recode=np.unique(labels[mask],return_inverse=True)
        n=len(lab)
        sums=np.bincount(recode,weights=v[:,mask].sum(axis=0)).astype('int64')
        idx=np.random.default_rng(20261221).integers(n,size=(10000,n))
        boot=sums[idx].sum(axis=1)*100/(scale*3*np.bincount(recode)[idx].sum(axis=1))
        return sums,dict(n=int(sum(mask)),clusters=n,pp=100*float(v[:,mask].mean())/scale,
                         ci95=np.percentile(boot,[2.5,97.5]).tolist())
    audits=[]
    for entry in result['primary']+result['grid']+result['controls']:
        a,b=entry['left'],entry['right']
        t,k=entry['rule'],entry['k']
        if t in ['average','attenuation']:
            v=matched[a]-matched[b]
            if t=='attenuation':v=16*(total[a]-total[b])-v
            scale=16
        else:
            v=values(a,[(t,k)])-values(b,[(t,k)])
            scale=1
        sums,stat=draw(v,scale,np.ones(300,dtype=bool))
        assert int(v.sum())==entry['em_numerator'] and v.sum(axis=1).tolist()==entry['em_numerator_per_seed']
        assert abs(stat['pp']-entry['em_pp']['delta'])<1e-10
        assert np.allclose(stat['ci95'],entry['em_pp']['ci95'],rtol=0,atol=1e-9)
        out=dict(left=a,right=b,rule=t,k=k)
        if 'p_holm' in entry:
            out['absolute_cluster_counts']=dict(sorted(Counter(abs(int(z)) for z in sums).items()))
        if t in ('average','attenuation','full'):
            out['strict']=draw(v,scale,np.array(ix))[1]
        audits.append(out)
    output=dict(uncut_counts=retained,contrasts=audits,verified_rows=len(table),
                summary_sha256=sha256((d/'summary.json').read_bytes()).hexdigest())
    (d/'audit.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print('All 60 EM intervals, 48,600 rows and unchanged boards checked.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('run without -O')
    main()
