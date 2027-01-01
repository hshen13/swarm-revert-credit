"""Exploratory paired contrasts on historical samples. No optimization or causal identification."""
from pathlib import Path
import json,hashlib,numpy as np
E=Path(__file__).resolve().parent
p=E/'../../../../acl_interventions_20261224/derived/residual_observations.json'
b=E/'evidence/checks/branches46.json'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(p)=='50ec2fed9f57f0df673babc0fd6cbdbcab30f7a09addbb15f01b87f711557bec'
assert sha(b)=='285e6c097a159d079debcf00161aba27d85a1651b1ef744760ad2acc0be5e9e5'
obs=json.loads(p.read_bytes())
rows=json.loads(b.read_bytes())['rows']
assert len(obs)==len(rows)==600
assert all(a['index']==t['index']==i and a['seed']==t['seed'] and a['wave']==t['wave'] and
           a['removed']==1+t['cascade'] for i,(a,t) in enumerate(zip(obs,rows,strict=True)))
q=np.array([a['question'] for a in obs])
cluster=np.array([a['cluster'] for a in obs])
cl,idx=np.unique(cluster,return_inverse=True)
assert len(cl)==134 and len(set(q))==250
cascade=np.array([t['cascade']>0 for t in rows])
assert cascade.sum()==30
rng=np.random.Generator(np.random.PCG64(20261221))
bootstrap=np.bincount((np.arange(10000)[:,None]*len(cl)+rng.integers(len(cl),size=(10000,len(cl)))).flatten(),minlength=len(cl)*10000).reshape(-1,len(cl)).astype(float)
def compare(v):
    assert len(v)==600
    tot=np.bincount(idx,weights=v)
    d=(bootstrap@tot)/(bootstrap@np.bincount(idx))
    return dict(mean=float(v.mean()),interval=np.quantile(d,[.025,.975]).tolist(),
        positive=int(sum(v>0)),negative=int(sum(v<0)),clusters_changed=int(sum(tot!=0)))
report=dict(hashes=[sha(p),sha(b)],bootstrap='PCG64 20261221, 10000 support cluster resamples, card weights, paired, exploratory. No multiplicity correction.',panels={})
for n in (1,4):
    rates={m:np.array([sum(sum(x['by_edit'][m])==0 for x in r['reruns'][:n])/n for r in rows])
           for m in ('Card','EWR','Repair','R0','RD')}
    report['panels'][n]=dict(means={m:float(v.mean()) for m,v in rates.items()},
        differences={a+' minus '+b:compare(rates[a]-rates[b]) for a,b in
        [('EWR','Card'),('RD','R0'),('RD','Repair'),('Repair','EWR')]})
credit={}
for arm in ('edit','repair'):
    pred=np.array([a[arm+'_credit'] for a in obs])
    true=np.array([a['rerun_credits'] for a in obs]).mean(1)
    assert all(a[arm+'_credit']==a['factual_em']-a[arm+'_em'] and a['rerun_credits']==[a['factual_em']-r for r in a['rerun_em']] for a in obs)
    credit[arm]=(pred-true)**2
report['mse_improvement']=compare(credit['edit']-credit['repair'])
for group,sel in [('overall',q>=0),('cascade',cascade),('no_cascade',~cascade)]:
    chosen=[a for a,t in zip(obs,sel) if t]
    report[group]=dict(n=len(chosen),questions=len(set(q[sel])),support_clusters=len(set(cluster[sel])),
        edit_mse=float(credit['edit'][sel].mean()),repair_mse=float(credit['repair'][sel].mean()),
        changed=sum(a['edit_em']!=a['repair_em'] for a in chosen),
        same_seed_correct_to_wrong=sum(a['factual_em']==1 and a['rerun_em'][0]==0 for a in chosen),
        same_seed_wrong_to_correct=sum(a['factual_em']==0 and a['rerun_em'][0]==1 for a in chosen),
        any_truncated=sum(any(a['cut']) for a in chosen))
assert report['cascade']['changed']==0 and report['no_cascade']['changed']==17
(E/'paired.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['panels'][1]['differences'])
print(report['panels'][4]['differences']['EWR minus Card'])
print(report['mse_improvement'])
