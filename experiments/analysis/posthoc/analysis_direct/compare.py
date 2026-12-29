"""Post hoc card diagnostics using anonymous numerical records. No training."""
from pathlib import Path
import numpy as np
import json,sys,zipfile
if not __debug__:
    raise RuntimeError('Run without -O.')
p=Path(__file__).resolve().parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else p.parents[1]
src='interventions/derived/residual_observations.json'
rows=json.loads((base/src).read_bytes() if base.is_dir() else zipfile.ZipFile(base).read(src))
flags=json.loads((p/'flags.json').read_text(encoding='utf-8-sig'))
assert len(rows)==len(flags)==600
assert all([i,seed,q,w]==[r[k] for k in ['index','seed','question','wave']] and hit in (0,1) for i,((seed,q,w,hit),r) in enumerate(zip(flags,rows)))
hit=np.array([x[-1] for x in flags])
outcome=np.mean([r['rerun_credits'] for r in rows],axis=1)
assert np.all(outcome==np.array([r['factual_em'] for r in rows])-np.mean([r['rerun_em'] for r in rows],axis=1))
q=np.unique([r['question'] for r in rows],return_inverse=True)[1]
assert len(np.unique(q))==250
def conditional(exclude):
    vals=np.empty(len(rows))
    for h in [0,1]:
        sel=hit==h
        target=outcome[sel]
        cnt=sel.sum()
        numer=target.sum()
        if exclude:
            groups=q[sel]
            cnt=cnt-np.bincount(groups)[groups]
            numer=numer-np.bincount(groups,weights=target)[groups]
        assert np.all(cnt>0)
        vals[sel]=numer/cnt
    return vals
scores={'zero':hit*0,'match':hit,'mean_by_match':conditional(False),'loqo_by_match':conditional(True),'edit':np.array([r['edit_credit'] for r in rows]),'repair':np.array([r['repair_credit'] for r in rows])}
# In-sample least squares by binary membership and factual correctness
factual=np.array([r['factual_em'] for r in rows])
cells=hit+2*factual
assert len(set(cells))==4
scores['mean_match_and_factual']=(np.bincount(cells,weights=outcome)/np.bincount(cells))[cells]
m={k:(s-outcome)**2 for k,s in scores.items()}
r={'means':dict(), 'by_match':[], 'repair_minus':{}}
for k,s in scores.items():
    r['means'][k]=[float(s.mean()),float(abs(s-outcome).mean()),float(m[k].mean())]
for h in (0,1):
    sel=hit==h;y=outcome[sel]
    r['by_match'].append(dict(n=int(sel.sum()),pos=int((y>0).sum()),neg=int((y<0).sum()),mean=float(y.mean()),mse={k:float(v[sel].mean()) for k,v in m.items()}))
rng=np.random.default_rng(20261224)
idx=rng.integers(250,size=(10000,250))
den=np.bincount(q)[idx].sum(axis=1)
for k,v in m.items():
    delta=m['repair']-v
    draws=np.bincount(q,weights=delta)[idx].sum(axis=1)/den
    r['repair_minus'][k]=[float(delta.mean()),*map(float,np.percentile(draws,[2.5,97.5]))]
assert np.isclose(m['repair'].mean(),.0184375) and np.isclose(m['zero'].mean(),.0584375)
assert m['mean_by_match'].mean()<=m['loqo_by_match'].mean()
print(json.dumps(r,indent=2))
