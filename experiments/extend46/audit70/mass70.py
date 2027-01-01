"""Independent CPU count via the frozen verifier, no one-hop reconstruction.
Aggregate sufficient statistics only. Keys are never written out.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import json,sys,os

J=Path('/workspace/arr_swarm/rounds/extend46')


def histogram(counter):
    return [list(k)+[value] for k,value in sorted(counter.items())]


def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    code=J/'audit61/groups8.py'
    assert sha256(code.read_bytes()).hexdigest()=='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
    sys.path.insert(0,str(code.parent))
    import groups8 as g
    assert Path(g.__file__).resolve()==code
    v,tasks,_=g.validate_runtime()
    out=dict(training_only=True,script=g.sha(Path(__file__).resolve()),runtime=g.RUNTIME,receipts={},arms={})
    totals=defaultdict(Counter)
    slots=defaultdict(lambda:defaultdict(set))
    for arm in ('S','RD','R0','F-CS'):
        batches={}
        ends=Counter()
        for seed in (1,2):
            ref,pin,_=g.prove(arm,seed)
            head=f'{arm}-s{seed}'
            out['receipts'][head]=pin
            for t in range(1,9):
                path=f'results/clean_train/{head}/update_{t}/rollout.json'
                rows=g.read(g.W/path,ref['files'][path])['rows']
                for row in rows:
                    q=row['problem']
                    key=(q,seed,row['replicate'])
                    assert q in tasks and key not in batches and row['replicate'] in range(4)
                    ends[len(row['waves'])]+=1
                    links={(w['wave'],a['reader']):a['triggers'] for w in row['waves'] for a in w['readers']}
                    board=row['waves'][-1]['board']
                    counts=Counter(posts=len(board))
                    for i,c in enumerate(board):
                        later=[z for z in board if z['wave']-c['wave']>=2]
                        if not later:continue
                        hard=v.edit(board,links,i,True)[0]
                        rd=v.replay46(row,tasks[q][0],i,True)[0]
                        hl=[z for z in later if z not in hard]
                        rl=[z for z in later if z not in rd]
                        assert all(z in hl for z in rl)
                        for k,lost in [('hard',hl),('rd',rl)]:
                            if lost:
                                counts[k]+=1
                                slots[key+(c['wave'],c['reader'])][k].add(arm)
                    totals[q].update(counts)
                    batches[key]=counts
        assert len(batches)==1024
        reps=Counter(k[:2] for k,w in batches.items() if w['posts'])
        seeds=Counter(k[0] for k in reps)
        hist=Counter((seeds[q],reps[q,s],w['posts'],w['hard'],w['rd'])
                     for (q,s,_),w in batches.items())
        out['arms'][arm]=dict(terminal=dict(ends),questions=len(seeds),hist=histogram(hist))
    out['pooled']=histogram(Counter((w['posts'],w['hard'],w['rd']) for w in totals.values()))
    joint=Counter()
    frames=defaultdict(Counter)
    for k,arms in slots.items():
        assert arms['rd']<=arms['hard']
        joint[len(arms['hard']),len(arms['rd'])]+=1
        for mode in ('hard','rd'):
            frames[k[:-1]][mode]+=int(bool(arms[mode]))
    out['shared_positions']=histogram(joint)
    out['shared_frames']=histogram(Counter((w['hard'],w['rd']) for w in frames.values()))
    return out


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
