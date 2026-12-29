"""Post hoc sensitivity to paired training seeds and removal of shared support."""
from check_first import inputs
import numpy as np
import json
_,(live,relay,_,_)=inputs()
m={k:np.array(v,dtype=bool) for k,v in live['masks'].items()}
strict=m['strict_train_dev']
assert np.array_equal(m['no_train_dev_body85'],m['no_train_dev_body80'])
assert m['no_train_dev_body80'].sum()==291 and strict.sum()==281
assert np.array_equal(strict,m['no_train_dev_body80'] & m['no_legacy_question80'])
no_shared=m['strict_train_dev_no_old300_or_dev200_support']
assert np.array_equal(no_shared,strict&m['no_old300_support']&m['no_old_dev200_support'])
assert no_shared.sum()==95
def metrics(arm):
    teams=[f'{arm}-s{i}' for i in (1,2,3)]
    def em(x):
        z=np.array([[int(r['em']) for r in x[t]] for t in teams])
        assert z.shape==(3,300)
        return z
    def force(a=True,b=True,view='full'):
        return em({t:relay['runs']['__'.join([t if a else 'base',t if b else 'base',view])] for t in teams})
    board=force(b=False)
    model=force(a=False)
    both=force()
    first=force(view='first')
    return dict(live=em(live['runs']),board=board,answerer=model,transfer=board-model,first=first,full=both,later=both-first)
def report(mask):
    n=int(mask.sum())
    gen=np.random.Generator(np.random.PCG64(20261221))
    q=gen.integers(n,size=(10000,n))
    seeds=gen.integers(3,size=(10000,3))
    def interval(samples):
        return np.round(np.quantile(samples,[.025,.975])*100,6).tolist()
    def check(d):
        d=d[:,mask]
        draw=d[:,q].mean(2).T
        crossed=draw[np.arange(len(q))[:,None],seeds].mean(1)
        return dict(n=n,counts=d.sum(axis=1).tolist(),pp=round(100*d.mean(),6),q=interval(draw.mean(1)),cross=interval(crossed))
    def paired(x,y):
        a,b=metrics(x),metrics(y)
        return {k:check(a[k]-b[k]) for k in a}
    return {x+' vs '+y:paired(x,y) for x,y in [('S','F-GS'),('F-CS','F-GS'),('S','F-CS')]}
print(json.dumps({'all':report(m['all']),'strict95':report(no_shared)},indent=2))
