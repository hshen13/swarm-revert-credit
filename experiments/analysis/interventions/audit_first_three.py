"""Cross-check the three closed arms offline. No model, text, or unsealed evaluations."""
from pathlib import Path
from hashlib import sha256
from statistics import mean, variance
import math
import json
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O")
folder = Path(__file__).resolve().parent
d = folder/'derived'
def load(p):
    return json.loads(p.read_bytes())
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def same(a, b):
    assert math.isclose(a,b,abs_tol=1e-11), (a,b)

checks = load(d/'closure-check-01.json')
methods = ['mechanism','relay','residual']
m,g,r = [load(d/(k+'_summary.json')) for k in methods]
mo,go,ro = [load(d/(k+'_observations.json')) for k in methods]
assert m['seal_sha256']==mo['seal_sha256']==checks['mechanism']['receipt']
assert g['receipt']==checks['relay']['receipt'] and r['receipt']==checks['residual']['receipt']
assert [checks[k]['requests'] for k in methods]==[13440,17400,16434]
assert sum(t[2] for k in checks.values() for t in k['leases'])==2078
scores = {}
terms = ['base','F-GS','F-CS','S']
assert len(mo['block_ids'])==len(set(mo['block_ids']))==64
assert len(mo['by_arm'])==10 and len(go['runs'])==58
for arm in terms:
    models = ['base'] if arm=='base' else [arm+'-s'+str(i) for i in (1,2,3)]
    rows = [x for model in models for x in mo['by_arm'][model]]
    assert len(rows)==64*len(models)
    for x in rows:
        assert x['sender.valid']==x['sender.correct']==x['full.em']==1
        assert x['relay.em']==x['oracle.em'] and x['rotated.em']==x['swapped_sender.em']
        assert x['blind.em']<=.25
    for field,reported in m['means'][arm].items():
        same(mean(x[field] for x in rows), reported)
    scores[arm]={}
    for tag,cell in g['means'][arm].items():
        paths=[]
        for model in models:
            src = 'base' if tag=='base_writer' else model
            dst = 'base' if tag=='base_answerer' else model
            view = 'full' if tag.startswith('base_') else tag
            paths.append(go['runs']['__'.join((src,dst,view))])
        assert all(len(p)==300 for p in paths)
        assert [sum(x['em'] for x in p) for p in paths]==cell['correct_counts']
        for f in ('em','f1','cut','parsable','prompt_tokens','completion_tokens'):
            same(mean(x[f] for p in paths for x in p),cell[f])
        scores[arm][tag]=np.array([[x['em'] for x in p] for p in paths])
    for comp,report in g['contrasts'][arm].items():
        cells = {**scores[arm], 'base':scores['base']['full']}
        if comp=='interaction':
            delta = cells['full']-cells['base_answerer']-cells['base_writer']+cells['base']
        else:
            lhs,rhs=comp.split(' - ')
            delta=cells[lhs]-cells[rhs]
        same(100*float(np.mean(delta)),report['pp'])
        net=delta.sum(0)
        assert (int((net>0).sum()),int((net<0).sum()))==(report['wins'],report['losses'])

old=folder.parent/'followup/observations.json'
assert digest(old)=='eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac'
hops=np.array(load(old)['hops'])
clusters=np.array(load(old)['clusters'])
assert hops.shape==clusters.shape==(300,) and len(set(clusters))==164
hop_results={}
for h in [2,3,4]:
    select=hops==h
    groups=np.unique(clusters[select])
    n=int(select.sum())
    diff=scores['S']['full'][:,select]-scores['S']['first'][:,select]
    byq=diff.sum(0)
    membership=clusters[select][None,:]==groups[:,None]
    rng=np.random.default_rng(20261224+h)
    idx=rng.integers(0,len(groups),size=(10000,len(groups)))
    draw=(membership@byq)[idx].sum(1)/membership.sum(1)[idx].sum(1)
    hop_results[h]=dict(n=n,clusters=len(groups),
        first=int(scores['S']['first'][:,select].sum()),full=int(scores['S']['full'][:,select].sum()),
        wins=int((byq>0).sum()),losses=int((byq<0).sum()),delta_pp=float(100*diff.mean()),
        cluster_interval_pp=np.quantile(draw*100/3,[.025,.975]).tolist())

assert len(ro)==600 and [x['index'] for x in ro]==list(range(600))
for x in ro:
    assert x['factual_em'] in (0,1) and x['edit_em'] in (0,1) and x['repair_em'] in (0,1)
    assert len(x['rerun_em'])==4 and set(x['rerun_em'])<={0,1}
    assert x['rerun_credits']==[x['factual_em']-e for e in x['rerun_em']]
    for tag in ('repair','edit'):
        assert x[tag+'_credit']==x['factual_em']-x[tag+'_em']
    if x['repair_em']!=x['edit_em']:
        assert x['reinsertions']>0 and x['dup']==1
    x['target']=mean(x['rerun_credits'])
    for tag in ('repair','edit'):
        x[tag+'_err']=x[tag+'_credit']-x['target']
    x['mse_diff']=x['repair_err']**2-x['edit_err']**2
def metrics(rows):
    changed=[x for x in rows if x['repair_em']!=x['edit_em']]
    return dict(cards=len(rows),questions=len({x['question'] for x in rows}),
        clusters=len({x['cluster'] for x in rows}),eligible=sum(x['dup'] for x in rows),
        reinserted=sum(x['reinsertions']>0 for x in rows),changed=len(changed),
        changed_questions=len({x['question'] for x in changed}),
        better=sum(x['mse_diff']<0 for x in rows),worse=sum(x['mse_diff']>0 for x in rows),
        edit_mse=mean(x['edit_err']**2 for x in rows),repair_mse=mean(x['repair_err']**2 for x in rows))
def check_intervals(delta, groups, seed, expected):
    groupings=np.unique(groups)[:,None]==np.asarray(groups)
    draws=np.random.default_rng(seed).integers(len(groupings),size=(10000,len(groupings)))
    weights=np.stack([np.bincount(draw,minlength=len(groupings)) for draw in draws])
    samples=(weights@(groupings@delta))/(weights@groupings.sum(1))
    np.testing.assert_allclose(np.quantile(samples,[.025,.975]),expected,atol=1e-10)

for lookup in ('S relay - blind','S - F-CS relay.em','S - F-GS relay.em'):
    def byblock(arm,field):
        return np.mean([[x[field+'.em'] for x in mo['by_arm'][arm+'-s'+str(s)]] for s in (1,2,3)],0)
    v = byblock('S','relay')-(byblock('S','blind') if lookup.endswith('blind') else byblock(lookup.split()[2],'relay'))
    check_intervals(v*100,np.arange(64),20261224,m['paired_pp'][lookup][1:])
for contrast,a in g['contrasts']['S'].items():
    values={k: x.mean(0) for k,x in scores['S'].items()}
    values['base']=scores['base']['full'].mean(0)
    if contrast=='interaction':
        vec=values['full']+values['base']-values['base_writer']-values['base_answerer']
    else:
        left,right=contrast.split(' - ')
        vec=values[left]-values[right]
    check_intervals(vec*100,np.arange(300),20261221,a['ci_pp'])
    check_intervals(vec*100,clusters,20261221,a['cluster_pp'])
for key,section in [('question','question'),('cluster','support')]:
    check_intervals(np.array([x['mse_diff'] for x in ro]),np.array([x[key] for x in ro]),20261224,
                    r[section]['mse_repair_minus_edit_ci'])
total=metrics(ro)
groups=[[x for x in ro if x['dup']==i] for i in (0,1)]
assert list(map(len,groups))==[530,70] and total['reinserted']==r['any_reinsertion']
def var(rows,field,n):
    return variance(x[field] for x in rows)*(1/n-1/len(rows))
for tag in ('edit','repair'):
    for section in ('question','support'):
        a=r[section][tag]
        same(a['mse'], total[tag+'_mse'])
        same(a['mae'],mean(abs(x[tag+'_err']) for x in ro))
        same(a['signed_error'],mean(x[tag+'_err'] for x in ro))
        same(a['duplicate_share_squared'],sum(x[tag+'_err']**2 for x in groups[1])/(600*a['mse']))
        for field,name in [('target','raw'),(tag+'_err','residual')]:
            same(math.sqrt(var(ro,field,120)),a['srs_'+name+'_se'])
            same(math.sqrt(sum((len(p)/600)**2*var(p,field,60) for p in groups)),a['stratified_'+name+'_se'])
total['relative_mse_drop_pct']=100*(1-total['repair_mse']/total['edit_mse'])
report=dict(residual=total,by_seed=[metrics([x for x in ro if x['seed']==s]) for s in (1,2,3)],
    mechanism_model_blocks=640,relay_outputs=17400,posthoc_S_full_minus_first=hop_results,
    resampling='10000 paired support-cluster resamples within each hop group, all fitted models fixed; pointwise',
    previous_data_sha256=digest(old))
data=json.dumps(report,ensure_ascii=True,indent=2,allow_nan=False)+'\n'
out=d/'independent-01.json'
if out.exists():
    assert load(out)==json.loads(data)
else:
    with out.open('x',encoding='utf8',newline='\n') as f:
        f.write(data)
print(data)
