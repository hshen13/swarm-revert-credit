"""Finite-population design analysis on anonymized cards. The repeated reruns are treated as fixed."""
import numpy as np
import json, hashlib, math
from pathlib import Path
from itertools import combinations

def simple(y,n):
    """Variance of the sample mean without replacement."""
    assert 1<=n<=len(y)
    if n==len(y): return 0.
    return float((1-n/len(y))*np.var(y,ddof=1)/n)

def sizes(mask,n):
    assert 2<=n<=len(mask)
    hi=min(n//2,int(mask.sum()))
    lo=min(n-hi,int((~mask).sum()))
    return n-lo,lo

def strat(y,mask,n):
    hi,lo=sizes(mask,n)
    return sum((len(v)/len(y))**2*simple(v,m) for v,m in ((y[mask],hi),(y[~mask],lo)) if len(v))

def estimate(x,y,mask,n,rng):
    """Sample an unbiased correction to the proxy mean from a fixed residual bank."""
    total=x.mean()
    for m,b in zip(sizes(mask,n),(mask,~mask)):
        if m:
            ids=rng.choice(np.flatnonzero(b),size=m,replace=False)
            total+=b.mean()*(y[ids]-x[ids]).mean()
    return float(total)

def summary(x,y,mask,n):
    e=x-y
    m=(e**2).sum()
    srs=simple(e,n)
    eq=strat(e,mask,n)
    return dict(mean_proxy=float(x.mean()),mean_target=float(y.mean()),signed_error=float(e.mean()),
                mae=float(abs(e).mean()),mse=float(np.mean(e**2)),
                mse_duplicate=float((e[mask]**2).mean()) if mask.any() else None,
                mse_other=float((e[~mask]**2).mean()) if (~mask).any() else None,
                duplicate_share_squared=float((e[mask]**2).sum()/m) if m else None,
                srs_raw_se=math.sqrt(simple(y,n)),stratified_raw_se=math.sqrt(strat(y,mask,n)),
                srs_residual_se=math.sqrt(srs),stratified_residual_se=math.sqrt(eq),
                reduction_pct=100*(1-math.sqrt(eq/srs)) if srs else None)

def audit(cluster,mask,x,r,repair=None):
    n=len(x)//5
    y=r.mean(axis=1)
    assert r.shape==(len(x),4) and mask.dtype==bool and len(cluster)==len(mask)==len(x)
    assert np.isfinite(r).all() and np.isfinite(x).all()
    groups,idx=np.unique(cluster,return_inverse=True)
    rng=np.random.default_rng(20261224)
    order=rng.integers(len(groups),size=(10000,len(groups)))
    def total(a): return np.bincount(idx,weights=a)[order].sum(1)
    def ci(a):
        a=a[np.isfinite(a)]
        return np.quantile(a,[.025,.975]).tolist() if len(a) else None
    count=total(np.ones(len(x)))
    def details(z):
        stats=summary(z,y,mask,n)
        sq=(z-y)**2
        with np.errstate(invalid='ignore'):
            frac=total(sq*mask)/total(sq)
        stats['share_cluster_interval']=ci(frac)
        stats['signed_error_cluster_interval']=ci(total(z-y)/count)
        stats['valid_bootstrap_shares']=int(np.isfinite(frac).sum())
        return stats
    d=dict(cards=len(x),clusters=len(groups),eligible=int(mask.sum()),conditional_card_budget=n,
           allocated=sizes(mask,n),edit=details(x),reference="mean of four saved continuation credits",
           interval="exploratory paired question-cluster percentile bootstrap, 10000 draws",
           uncertainty="design SE conditions on all reruns, ignoring new-generation uncertainty")
    if repair is not None:
        d['repair']=details(repair)
        diff=(repair-y)**2-(x-y)**2
        d['mse_repair_minus_edit']=float(diff.mean())
        d['mse_repair_minus_edit_ci']=ci(total(diff)/count)
    return d

def self_test():
    x=np.array([0.,.1,.2,.5,.3,.2,.4])
    y=np.array([.1,.3,.7,.3,.4,.1,.2])
    m=np.arange(7)<3
    dif=y-x
    choices=[x.mean()+3/7*dif[list(a)].mean()+4/7*dif[list(b)].mean()
             for a in combinations(range(3),2) for b in combinations(range(3,7),2)]
    assert np.isclose(np.mean(choices),y.mean())
    assert np.isclose(np.var(choices),strat(dif,m,4))
    assert strat(dif,m,len(x))==0
    assert sizes(m,6)==(3,3)
    assert sizes(np.arange(7)<1,4)==(1,3)
    assert np.isclose(estimate(y,y,m,4,np.random.default_rng(0)),y.mean())

if __name__=='__main__':
    self_test()
    root=Path(__file__).resolve().parent
    data=(root/'a34_numeric.json').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='8ad2c4bfe993af9fa19f6ab507addf85f8831dc3ad049bcf2176c8ed2f867539'
    a=np.array(json.loads(data)['rows'])
    assert a.shape==(300,11)
    d=audit(a[:,0],a[:,2]==1,a[:,6],a[:,7:11])
    assert d['clusters']==185 and d['eligible']==44
    d['sample']='A34 uniform. Allocation probed retrospectively. Score is synchronized board likelihood.'
    d['allocation_sensitivity']={}
    for k in (9,18,24,30,36,40,44):
        m=a[:,2]==1
        e=a[:,6]-a[:,7:].mean(axis=1)
        d['allocation_sensitivity'][k]=math.sqrt(sum(b.mean()**2*simple(e[b],j) for b,j in [(m,k),(~m,60-k)]))
    out=json.dumps(d,indent=2,allow_nan=False)
    # Emit the replay without overwriting archived measurements.
    print(out)
