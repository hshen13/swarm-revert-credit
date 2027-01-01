"""Independent offline audit of the completed posted-only Group intervention.
No text, predictions, labels or additional model calls are required.
"""
from pathlib import Path
import json,hashlib
import numpy as np

if not __debug__:
    raise RuntimeError('Do not disable assertions')
base=Path(__file__).resolve().parent
d=base/'derived'
prior=base.parent/'followup'
def read(p,expected=None):
    raw=p.read_bytes()
    if expected:
        assert hashlib.sha256(raw).hexdigest()==expected,p
    return json.loads(raw)
historic=read(prior/'observations.json','eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac')
cost=read(prior/'costs.json','fa5a70c39c8f1f900eafb696c0bcf345f2e5097588e73852f909ff4173693e6c')
split=read(prior/'evidence/split_audit.json','7de2d9998d8f8fbd2f0c8c04b6161e7063e5c8b65432fdaf94c6273cfd1f1b8e')
data=read(d/'gate_observations.json','bb26eff6fbac8388e975c01fc21b83854a2ce4ddddfc7faef8de2ac286255062')
ref=read(d/'gate_summary.json','ea376a7a8ace8b1137fdb0a91b5d3f1958daebca70a841eb8e9276f136516121')
c=read(d/'closure-check-02.json','4b1ac5177ebf546dde5dd1f104ae6e34dea8f0dce416508c8950a4743a5d1e37')
v=read(d/'gate-final.json','915c9f69cf3f23a30e104141beb4f3747a015ef93f2ae1bda0cb4d933586597c')
t=read(d/'training-check-02.json','8dcf44a787a12927145a902443751a4d9e2df59fdbe006ae5204522b6bb36271')
assert c['seal']==v['blind_receipt_sha256']==ref['receipt']
assert c['training']==v['training_verification_sha256'] and c['verifier']==v['evaluation_verification_sha256']
assert c['freeze_sha']=='094b178b705008f81d2b902f59c89efd06f48cbd887f739be20ec76ae107403f'
assert len(data)==len(c['arms'])==v['score_receipts_checked']==3
assert set(data)==set(v['by_run'])==set(c['arms'])
assert v['verified_rows']==900 and v['total_reader_gate']==t['gate_totals']
assert t['checks']==split['checks'] and t['split']==split['files_sha256']['split.json']
assert sum(x['calls'] for x in v['by_run'].values())==t['retokenized']==32718
assert not set(t['training']).intersection(cost['training'])
assert not set(data).intersection(historic['runs'])
costs={**cost['training'],**t['training']}
allrows={**historic['runs'],**data}
for name,rows in data.items():
    a=c['arms'][name]
    assert a['episodes']==len(rows)==300 and a['requests']==sum(x['calls'] for x in rows)
    assert a.get('noncanonical',0)==a.get('reconciled',0)==a.get('noncanonical_reader',0)==(2 if name.endswith('s1') else 0)
    assert a['generation_s'] < c['seal_s'] < a['scoring_s']
    assert all(x['cut']==(x['cut_calls']>0) for x in rows)
    assert all(0<=x['f1']<=1 and x['em'] in (0,1) and (x['parsable'] or not x['em']) for x in rows)
    for key in ('calls','optimized','zero_gradient_steps'):
        assert sum(x[key] for x in costs[name])==v['by_run'][name][key.replace('gradient','grad')]
    for key,value in v['by_run'][name]['reader_gate'].items():
        assert sum(x['gate'][key] for x in costs[name])==value
seeds=(1,2,3)
methods=('base','F-GS','F-GP','F-CS','S')
def names(m): return ['base'] if m=='base' else [m+'-s'+str(s) for s in seeds]
totals={}
for m in (*methods[1:],'RLOO'):
    batch=[u for n in names(m) for u in costs[n]]
    assert len(batch)==24 and all(u['optimizer_steps']==8 for u in batch)
    totals[m]={'zero_by_seed':[sum(u['zero_gradient_steps'] for u in costs[n]) for n in names(m)]}
    for key in ('factual','credit'):
        if m=='RLOO' and key=='credit': continue
        totals[m][key]={k:sum(u[key][k] for u in batch) for k in ('prompt_tokens','completion_tokens','cached_prompt_tokens')}
    totals[m]['tokens']=sum(totals[m][key][k] for key in ('factual','credit') if key in totals[m] for k in ('prompt_tokens','completion_tokens'))
summary={}
metrics={}
for m in methods:
    runs=[allrows[n] for n in names(m)]
    assert all(len(p)==300 for p in runs)
    cell=ref['means'][m]
    assert cell['correct_counts']==[sum(x['em'] for x in p) for p in runs]
    def array(key):
        return np.array([[x[key] for x in p] for p in runs])
    vals={k:array(k) for k in ('em','f1','cut','calls','parsable','prompt_tokens','cached_prompt_tokens','completion_tokens','wall_seconds_per_item')}
    vals.update(first=array('exact_first_wave')==1,ever=array('exact_first_wave')>0)
    for key,arr in vals.items():
        np.testing.assert_allclose(arr.mean(),cell[key],atol=1e-11,rtol=0)
    metrics[m]={k:x.astype(float) for k,x in vals.items()}
    summary[m]=dict(first_count=int(vals['first'].sum()),eventual_count=int(vals['ever'].sum()),
          correct=cell['correct_counts'],truncated=int(vals['cut'].sum()),unparsable=int((~vals['parsable']).sum()),
          cut_calls=int(array('cut_calls').sum()),reads=int(array('reader_calls').sum()),
          accepted=int(array('accepted_cards').sum()),total_calls=int(vals['calls'].sum()))
def weights(ids):
    # Independent multinomial counts per complete resample, with separate question mass.
    mask=(np.unique(ids)[:,None]==np.asarray(ids))
    rng=np.random.Generator(np.random.PCG64(20261221))
    n=len(mask)
    choices=rng.integers(n,size=(10000,n))
    counts=np.array([np.bincount(a,minlength=n) for a in choices])
    return counts,mask.astype(int)
def interval(delta,w):
    counts,mask=w
    mean_pp=(counts@(mask@delta))/(counts@mask.sum(1))*100
    return np.percentile(mean_pp,[2.5,97.5]).tolist()
assert len(set(historic['clusters']))==164
q=weights(np.arange(300))
group=weights(historic['clusters'])
out={}
for pair,report in ref['contrasts'].items():
    lo,hi=pair.split(' - ')
    out[pair]={}
    for key in ('em','first','ever','cut'):
        x=metrics[lo][key]-metrics[hi][key]
        avg=x.mean(0)
        byseed=(100*x.mean(1)).tolist()
        point=100*float(avg.mean())
        a,b=interval(avg,q),interval(avg,group)
        if key=='em':
            np.testing.assert_allclose([point,*a,*b],[report['pp'],*report['ci_pp'],*report['cluster_pp']],atol=1e-10,rtol=0)
            assert report['wins']==int((avg>0).sum()) and report['losses']==int((avg<0).sum())
        out[pair][key]=dict(pp=point,by_seed_pp=byseed,ci_pp=a,cluster_pp=b)
assert np.isclose(sum(out[p]['em']['pp'] for p in ('F-GP - F-GS','F-CS - F-GP','S - F-CS')),100*(metrics['S']['em'].mean()-metrics['F-GS']['em'].mean()))
report={'summary':summary,'training':totals,'gate_lease_s':{k:sum(x[-1] for x in c['leases'] if x[0]==k) for k in ('train','eval')},'pairs':out}
p=d/'independent-02.json'
if p.exists():
    assert read(p)==report
else:
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,allow_nan=False,indent=2)
# The same archived masks are applied to the new rows without selection on scores.
sensitivity={}
for mask,keep in historic['masks'].items():
    idx=np.asarray(keep,dtype=bool)
    assert len(idx)==300
    vals={k:float(metrics[k]['em'][:,idx].mean()*100) for k in methods}
    sensitivity[mask]=dict(n=int(idx.sum()),em_pct=vals,
          paired_pp={k:vals[k.split(' - ')[0]]-vals[k.split(' - ')[1]] for k in out})
print('stricter paragraphs',sensitivity['no_train_dev_body85'])
sfile=d/'sensitivity-02.json'
if sfile.exists():
    assert read(sfile)==sensitivity
else:
    with sfile.open('x',encoding='utf8',newline='\n') as f:
        json.dump(sensitivity,f,allow_nan=False,indent=2)
print(summary)
print(report['gate_lease_s'])
for k,r in totals.items(): print(k,r['zero_by_seed'],r['tokens'],r.get('credit'))
for name,r in out.items(): print(name,{k:round(z['pp'],2) for k,z in r.items()},r['em']['by_seed_pp'])
