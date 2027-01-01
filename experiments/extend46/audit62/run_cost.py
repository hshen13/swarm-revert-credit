"""Accepted training checkpoints only. Stdout contains only anonymous aggregates."""
import json, os, re, sys
from pathlib import Path
from collections import Counter
from hashlib import sha256

J=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(J/'audit61'))
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha256((J/'audit61/groups8.py').read_bytes()).hexdigest()=='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
import groups8 as g
assert Path(g.__file__).resolve()==J/'audit61/groups8.py' and g.J==J and Path.cwd()==g.W
assert g.sha(g.W/'runtime.sha256')==g.RUNTIME
cost=g.load(g.COST,'87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96')

def examine(head):
    arm,seed=head.rsplit('-s',1)
    assert arm in g.ARMS and re.fullmatch(r'[1-5]',seed)
    proof,pin,updates=g.prove(arm,int(seed))
    def sig(f):
        return proof['files'][f.relative_to(g.W).as_posix()]
    def read(f):
        return g.read(f,sig(f))
    home=g.W/'results/clean_train'/head
    cfg=read(home/'config.json')
    assert cfg['arm']==arm and cfg['seed_index']==int(seed)
    totals,dead=Counter(),[]
    for step,result in enumerate(updates,1):
        folder=home/f'update_{step}'
        s=read(folder/'summary.json')
        assert result['step']==step and result['summary_sha256']==sig(folder/'summary.json')
        counts,union=cost.inspect_update(folder,cfg,sig(folder/'summary.json'))
        if step==1: assert union==proof['union_sha256']
        scores=read(folder/'scores.json')
        assert scores['binary_policy'] is False
        rows=read(folder/'rollout.json')['rows']
        dead.extend(g.zero_steps(s,rows,scores['factual'],step))
        totals.update(counts)
        totals.update(train_em=sum(int(r['em']) for r in rows),
                      zero_factual=sum(scores['factual'][r['episode']][1]==0 for r in rows),
                      no_action_steps=sum(not st['actions'] for st in s['optimizer_steps']))
    assert totals['zero_gradient_steps']==len(dead)
    assert (totals['steps'],totals['policy_trajectories'],totals['optimizer_steps'])==(8,512,64)
    return dict(receipt=pin,totals=totals,zero_steps=dead,first_union=proof['union_sha256'])

if __name__=='__main__':
    assert len(sys.argv)>1 and len(sys.argv)==len(set(sys.argv)) and __debug__
    print(json.dumps(dict(scope='MuSiQue training only',script=g.sha(Path(__file__)),runtime=g.RUNTIME,
                          runs={h:examine(h) for h in sys.argv[1:]}),sort_keys=True,allow_nan=False,indent=2))
