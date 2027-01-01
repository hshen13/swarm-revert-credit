"""Second cross-tabulation on verified training actions. CPU only.
Via stdin, supply project, seed, file SHA. No new scoring and no posted content exported.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,os,re,sys
if not __debug__ or os.environ['CUDA_VISIBLE_DEVICES']!='':
    raise RuntimeError('CPU, assertions required')
J=Path(sys.argv[1])
assert J==Path('/workspace/arr_swarm/rounds/extend46')
seed=int(sys.argv[2])
assert 1<=seed<=5 and re.fullmatch('[0-9a-f]{64}',sys.argv[3])
src=J/'audit61/groups8.py'
assert sha256(src.read_bytes()).hexdigest()=='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
sys.path.insert(0,str(src.parent))
import groups8 as g
assert Path(g.__file__)==src and Path.cwd()==g.W
_,tasks,fixed=g.validate_runtime()
out=dict(scope='MuSiQue fit50 training only. Nonzero assigned advantages before two optimizer epochs.',
         seed=seed,script=sys.argv[3],helper=g.sha(src),runtime=g.RUNTIME,runs={})
for arm in g.ARMS[:4]:
    ref,pin,updates=g.prove(arm,seed)
    stats={key:Counter() for key in ('alias_present','no_alias')}
    home=g.W/f'results/clean_train/{arm}-s{seed}'
    for step,proof in enumerate(updates,1):
        def read(name):
            f=home/f'update_{step}/{name}.json'
            return g.read(f,ref['files'][f.relative_to(g.W).as_posix()])
        rows=read('rollout')['rows']
        scores=read('scores')
        outputs=read('advantages')['outputs']
        calls,weights=g.index_actions(rows,outputs,seed,step,list(tasks)[16*(step-1):16*step])
        g.check_credits(arm,rows,tasks,scores,weights)
        by_ep={r['episode']:Counter() for r in rows}
        for (ep,role),adv in weights.items():
            if not adv:continue
            by_ep[ep]['reader' if ':reader:' in role else 'answerer']+=1
        for row in rows:
            board=row['waves'][-1]['board']
            ep=row['episode']
            aliases=set(map(g.norm,tasks[row['problem']][1]))
            words={g.norm(c['value']) for c in board}
            group='alias_present' if aliases & words else 'no_alias'
            rr,aa=(by_ep[ep][k] for k in ('reader','answerer'))
            assert aa<=1 and rr<=len(board)
            gradients=int(bool(rr+aa))
            hit=int(row['em'])
            stats[group].update(rollouts=1,correct=hit,posts=len(board),active_episodes=gradients,
                                active_correct=hit*gradients,nonzero_readers=rr,nonzero_answerers=aa,
                                zero_score=int(scores['factual'][ep][1]==0))
    out['runs'][arm]=dict(receipt=pin,groups=stats)
print(json.dumps(out,allow_nan=False,sort_keys=True,indent=2))
