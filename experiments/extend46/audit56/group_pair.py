"""Paired zero-advantage mini-batches, two seeds, two group controls, completed 2Wiki training only."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import sys,os,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'audit54'))
import groups as g
import outcome as o
from groups import sha,read,J

def collect(arm,seed,ver,tasks,binary):
    name=arm+'-s'+str(seed)
    path=J/f'fit50/verified/wiki/{name}.json'
    ref=read(path)
    assert not ref['review'] and (ref['dataset'],ref['run'],ref['backend'])==('wiki',name,'trainer_union50')
    assert (ref['rollouts'],ref['optimizer_steps'])==(512,64) and ref['runtime']==sha(Path('runtime.sha256'))
    assert all(sha(Path(k))==v for k,v in ref['files'].items())
    home=Path('results/clean_train')/name
    profile=Counter()
    by_q={}
    batches={}
    flat=[]
    first=None
    for i in range(1,9):
        folder=home/f'update_{i}'
        steps=read(folder/'summary.json')['optimizer_steps']
        rows=read(folder/'rollout.json')['rows']
        out=read(folder/'advantages.json')['outputs']
        sc=read(folder/'scores.json')
        counts,ctx=g.analyze(rows,out,sc,arm,ver,binary)
        profile.update(counts)
        weights={k:z for k,(role,z) in ctx.items() if role=='answerer'}
        assert len(steps)==8 and len(rows)==64
        probs=set(r['problem'] for r in rows)
        assert len(probs)==16 and not by_q.keys() & probs
        for q in probs:by_q[q]=Counter(questions=1,binary=int(q in binary))
        for r in rows:
            q=r['problem']
            by_q[q].update(o.analyze(r,tasks[q][1],q in binary,sc,weights))
            flat.append((q,r['replicate']))
        assert not weights
        for x in out:
            if x['advantage']!=0:
                by_q[x['problem']]['active']+=1
                by_q[x['problem']]['active_readers' if x['reader'] is not None else 'active_answerer']+=1
        epochs=Counter()
        for n,s in enumerate(steps):
            block=frozenset(s['tasks'])
            assert len(block)==len(s['tasks'])==4 and block<=probs
            epochs.update((q,s['epoch']) for q in block)
            nact=sum(by_q[q]['active'] for q in block)
            assert s['actions']==nact and (nact==0)==(s['gradient_norm']==0)
            if nact==0:assert s['loss']==s['prompt_tokens']==s['completion_tokens']==0
            batches.setdefault(block,[]).append((i,n+1,s['epoch'],nact))
        assert epochs==Counter((q,e) for q in probs for e in (1,2))
        if i==1:first=(sc['factual'],[r['waves'][-1]['board'] for r in rows],ref['union_sha256'],ref['initial'])
    assert len(by_q)==128
    zeros={b:steps for b,steps in batches.items() if steps[0][-1]==0}
    assert all(len({s[-1] for s in steps})==1 for steps in batches.values())
    affected=set().union(*zeros.keys())
    def stats(problems):
        return sum((by_q[k] for k in problems),Counter())
    zstats=stats(affected)
    zsteps=sum(map(len,zeros.values()))
    allstats=stats(by_q)
    assert allstats['active']==sum(profile[k+'_nonzero'] for k in ('answerer','posted','unposted'))
    if seed==1:
        prev=read(J/'audit54/groups-wiki-s1.json')['arms'][arm]
        assert profile==prev['counts'] and zsteps==len(prev['zero_gradient_steps'])
        prev_em=read(J/'audit54/outcome-wiki-s1.json')['arms'][arm]['zero_step_unique_rollouts']
        assert all(zstats[key]==val for key,val in prev_em.items())
    rec=dict(receipt=sha(path),zero_steps=zsteps,zero_groups=len(zeros),distinct_batches=len(batches),
        zero_slots=sorted(s for ss in zeros.values() for s in ss),zero_questions=zstats,all_questions=allstats,
        all_inactive_questions=sum(q['active']==0 for q in by_q.values()),counts=profile)
    return rec,affected,zeros,batches,flat,first,by_q

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    v=g.module('v',Path('train/verify_train.py'))
    tasks,_=v.sources()
    binary={k for k,(_,a) in tasks.items() if v.BINARY46 and len(a)==1 and o.norm(a[0]) in ('yes','no')}
    report=dict(scope='Training only. Batches identified by unordered question set. Repeated epochs counted once per set.',
        runtime=sha(Path('runtime.sha256')),script=sha(Path(__file__)),groups=sha(Path(g.__file__)),outcome=sha(Path(o.__file__)),
        verifier=sha(Path('train/verify_train.py')),runs={},pairs={})
    runs={}
    for seed in (1,2):
        same=None
        for arm in ('F-GS','F-GP'):
            name=arm+'-s'+str(seed)
            rec,affected,zeros,batches,flat,first,by_q=collect(arm,seed,v,tasks,binary)
            if same is None:same=flat,first
            else:assert same==(flat,first)
            runs[name]=(affected,zeros,batches,by_q)
            report['runs'][name]=rec
            print(name,rec['zero_slots'],dict(rec['zero_questions']),rec['all_inactive_questions'])
    for a,b in combinations(runs,2):
        xa,za,ba,qa=runs[a]
        xb,zb,bb,qb=runs[b]
        report['pairs'][a+' vs '+b]=row=dict(shared_questions=len(qa.keys()&qb.keys()),shared_batches=len(ba.keys()&bb.keys()),
            shared_zero_questions=len(xa&xb),shared_zero_batches=len(za.keys()&zb.keys()),
            left_inactive_in_right=sum(not qb[q]['active'] for q in xa&qb.keys()),
            right_inactive_in_left=sum(not qa[q]['active'] for q in xb&qa.keys()))
        print(a,b,row)
    buf=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    dst=D/'groups-wiki-s12.json'
    if dst.exists():assert dst.read_bytes()==buf
    else:
        with dst.open('xb') as f:f.write(buf)
    print(sha(dst))
if __name__=='__main__':main()
