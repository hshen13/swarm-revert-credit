"""Development-only pilot. No held-out outcomes."""
from core import *
from swarm.runtime import guarded
def main():
    import torch
    from model import Policy
    policy=Policy()
    parity=policy.parity()
    xs=task.generate('check')
    vals=decisions(policy,xs)
    n=Counter()
    for x,rec in zip(xs,vals):
        y=task.target(x)
        p=rec['out']
        a=p['dispatch']
        b,c=p['B'+str(a)],p['C'+str(a)]
        def ans(*msgs): return p['d'+''.join(map(str,sorted(set(msgs))))]
        n['route']+=int(a==task.route(x))
        n['solo']+=int(p['solo']==y)
        n['empty']+=int(ans()==y)
        n['team']+=int(ans(b,c)==y)
        n['fixed']+=int(ans(p['fixedB'+str(a)],p['fixedC'+str(a)])==y)
        n['duplicate']+=int(b==c)
    assert n['empty']==4 and len(xs)==16
    print('check only',n,flush=True)
    batch,hist=collect(policy,xs,'group',1,1)
    opt=torch.optim.AdamW(policy.params,lr=2e-5,weight_decay=0.)
    summary=policy.optimize([v for v in batch if v[0]<8],opt)
    assert math.isfinite(summary['norm'])
    result=dict(stack=policy.stack,parity=parity,counts=n,denominator=len(xs),
                pilot_step=summary,peak_allocated=torch.cuda.max_memory_allocated(),distinct=hist['distinct'])
    print(result,flush=True)
    commit('results/check.json',result)
if __name__=='__main__': guarded(main)
