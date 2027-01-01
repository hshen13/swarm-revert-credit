"""Fit50 training CPU audit. No held-out problems or generation.
Feed source via stdin, arguments are the project path, seed, and source digest.
Only aggregate counts and receipt hashes leave the worker.
"""
import sys,os,json,itertools,re
from pathlib import Path
from collections import Counter
from hashlib import sha256

if not __debug__ or os.environ["CUDA_VISIBLE_DEVICES"]:
    raise RuntimeError("requires CPU-only worker with assertions")
J=Path(sys.argv[1])
assert J == Path('/workspace/arr_swarm/rounds/extend46')
seed=int(sys.argv[2])
assert seed in range(1,6) and re.fullmatch('[a-f0-9]{64}',sys.argv[3])
source=J/'audit61/groups8.py'
assert sha256(source.read_bytes()).hexdigest()=='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
sys.path.insert(0,str(source.parent))
import groups8 as g
assert Path(g.__file__)==source and Path.cwd()==g.W and J==g.J
_,tasks,fixed=g.validate_runtime()
arms=g.ARMS[:4]
out=dict(scope="Four fit50 MuSiQue training policies. Each trajectory counted once, optimizer actions per epoch separately.",
         script=sys.argv[3],runtime=g.RUNTIME,helper=g.sha(source),seed=seed,arms=list(arms),runs={},pairs={})
# Identify identical question batches by their membership, never by output or correctness.
aligned={}
cards={}
for arm in arms:
    ref,pin,updates=g.prove(arm,seed)
    home=g.W/f'results/clean_train/{arm}-s{seed}'
    def load(p):
        return g.read(p,ref['files'][p.relative_to(g.W).as_posix()])
    assert load(home/'config.json')==dict(fixed,arm=arm,seed_index=seed,seed_offset=(seed-1)*1000)
    assert ref["run"]==arm+"-s"+str(seed)
    total=Counter()
    cells={}
    seen=set()
    for i,update in enumerate(updates,1):
        folder=home/f'update_{i}'
        s=load(folder/'summary.json')
        assert update['summary_sha256']==g.sha(folder/'summary.json')
        q=s['questions']
        assert q==list(tasks)[(i-1)*16:i*16]
        rows=load(folder/'rollout.json')['rows']
        scores=load(folder/'scores.json')
        actions=load(folder/'advantages.json')['outputs']
        calls,obs=g.index_actions(rows,actions,seed,i,q)
        g.check_credits(arm,rows,tasks,scores,obs)
        opts=s['optimizer_steps']
        assert len(opts)==8
        for k in range(4):
            a,b=opts[k],opts[k+4]
            assert a['epoch']==1 and b['epoch']==2
            group=tuple(a['tasks'])
            assert group==tuple(b['tasks'])==tuple(q[4*k:4*k+4]) and len(set(group))==len(group)==4
            assert not seen.intersection(group) and set(group)<=set(q)
            seen.update(group)
            assert aligned.setdefault((i,k),group)==group
            subset=[r for r in rows if r['problem'] in group]
            ids={r['episode'] for r in subset}
            assert len(ids)==len(subset)==16
            active=[key for key,val in obs.items() if key[0] in ids and val!=0]
            sample=[m for m in actions if m['episode'] in ids]
            assert len(active)==a['actions']==b['actions']
            has=lambda r: bool({g.norm(t['value']) for t in r['waves'][-1]['board']} &
                               {g.norm(t) for t in tasks[r['problem']][1]})
            counts=dict(calls=len(sample),reader=sum(m['reader'] is not None for m in sample),
                        posts=sum(len(r['waves'][-1]['board']) for r in subset),rollouts=len(ids),
                        covered=sum(map(has,subset)),em=sum(int(r['em']) for r in subset),
                        em_with_alias=sum(int(r['em'] and has(r)) for r in subset),
                        zero_factual=sum(scores['factual'][ep][1]==0 for ep in ids),
                        active=len(active),active_reader=sum(':reader:' in key[1] for key in active),
                        active_episodes=len({key[0] for key in active}),
                        zero_steps=sum(opt['gradient_norm']==0 for opt in (a,b)),empty_steps=2*int(not active))
            if not active:
                assert all(opt['loss']==opt['gradient_norm']==opt['prompt_tokens']==opt['completion_tokens']==0 for opt in (a,b))
            total.update(counts)
            cells[(i,k)]=counts
            for r in subset:
                frame=cards.setdefault(r['episode'],{})
                # A board equality check does not imply identical other actions or logits.
                frame[arm]=(g.digest(r['waves'][-1]['board']),g.digest([{k:v for k,v in m.items() if k!='advantage'}
                    for m in sample if m['episode']==r['episode']]))
    assert seen==set(tasks) and len(cells)==32
    out['runs'][arm]=dict(receipt=pin,counts=dict(total))
    out['runs'][arm]['empty']=[dict(update=i,batch=k+1) for (i,k),z in cells.items() if z['empty_steps']]
    out['runs'][arm]['cells']=cells
empty={t for arm in arms for t,z in out['runs'][arm]['cells'].items() if z['empty_steps']}
out['matched_batches']=[dict(update=i,batch=k+1,by_arm={a:out['runs'][a]['cells'][i,k] for a in arms})
                        for i,k in sorted(empty)]
for a in arms:del out['runs'][a]['cells']
assert len(cards)==512 and all(set(z)==set(arms) for z in cards.values())
for a,b in itertools.combinations(arms,2):
    assert sum(z[a][1]==z[b][1] for z in cards.values())>=64
    out['pairs'][a+'__'+b]=dict(boards_equal=sum(z[a][0]==z[b][0] for z in cards.values()),
        noncredit_outputs_equal=sum(z[a][1]==z[b][1] for z in cards.values()))
print(json.dumps(out,sort_keys=True,indent=2,allow_nan=False))
