"""Count all original first-wave sources of the first late exact value and any repetition.
Only fixed training traces. Does not estimate the factual effect of communication."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import importlib.util, json, os, sys
J=Path('/workspace/arr_swarm/rounds/extend46')
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
SCAN='bcf2b2164ef0936272f312fd16548343281344188342db27b5ba51422c812109'
FILE=Path('/dev/shm/arr_swarm_extend46/storage86.LEHcpe/files86.json')

def roots(nodes,targets):
    """Given topological order, return first-layer source union and number of paths."""
    sources={};paths={}
    for k,prev in nodes.items():
        if k[0]==1:
            assert not prev
            sources[k]={k}
            paths[k]=1
        else:
            assert prev and all(p[0]==k[0]-1 and p[1]!=k[1] for p in prev)
            sources[k]=set.union(*(sources[p] for p in prev))
            paths[k]=sum(paths[p] for p in prev)
    return set.union(*(sources[t] for t in targets)),sum(paths[t] for t in targets)

def trace(row,norm,gold):
    c=Counter(rows=1)
    ok=row['answer'] is not None and norm(row['answer']) in set(map(norm,gold))
    assert ok==bool(row['em'])
    if not ok:return c
    c.update(em=1)
    board={(p['wave'],p['reader']):p['value'] for p in row['waves'][-1]['board']}
    targets={k for k,v in board.items() if norm(v)==norm(row['answer'])}
    if not targets:c['absent']=1;return c
    wave=min(t[0] for t in targets)
    if wave==1:c['early']=1;return c
    calls={(w['wave'],a['reader']):a for w in row['waves'] for a in w['readers']}
    nodes={k:{p for p,v in board.items() if p[0]==k[0]-1 and p[1]!=k[1] and v in calls[k]['triggers']} for k in sorted(board)}
    reach,n=roots(nodes,targets)
    earliest,_=roots(nodes,{k for k in targets if k[0]==wave})
    assert earliest<=reach
    c.update(late=1,paths=n,first_roots=sum(k[0]==1 for k in nodes),
             unique=int(len(reach)==1),multiple=int(len(reach)>1),later_added=int(earliest!=reach),
             converged=int(len(reach)==1 and n>1),immediate_source=int(len(reach)==1 and all(k[0]==2 for k in targets)),
             repeat=int(len(targets)>1),origin_also_posts=int(any(t[1]==r[1] for t in targets for r in reach)))
    c['width_'+str(len(reach))]=1
    # Independent singleton loss test via topological propagation.
    for i in [x for x in nodes if x[0]==1]:
        remaining=set()
        for k,p in nodes.items():
            if k!=i and (k[0]==1 or p&remaining):remaining.add(k)
        assert bool(remaining&targets)==bool(reach-{i})
    return c

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    f=J/'audit61/groups8.py'
    assert f.resolve()==f and sha256(f.read_bytes()).hexdigest()==GPIN
    spec=importlib.util.spec_from_file_location('groups8',f)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    scan=g.read(FILE,SCAN)['runs']
    result={};first={}
    for seed in range(1,6):
        for arm in (g.ARMS if seed<=2 else g.ARMS[:4]):
            assert not (J/'STOP').exists()
            ref,pin,updates=g.prove(arm,seed)
            name=ref['run'];steps=[]
            assert scan['musique/'+name]['receipt']==pin
            for i in range(1,9):
                p=g.W/'results/clean_train'/name/f'update_{i}'/'rollout.json'
                rows=g.read(p,ref['files'][p.relative_to(g.W).as_posix()])['rows']
                assert len(rows)==64
                cnt=Counter()
                for r in rows:cnt.update(trace(r,g.norm,tasks[r['problem']][1]))
                steps.append(cnt)
                if i==1:assert first.setdefault(seed,cnt)==cnt
            result[name]=dict(steps=steps,receipt=pin)
    return dict(script=g.sha(Path(__file__)),groups=GPIN,runtime=g.RUNTIME,training_only=True,runs=result,
        scope='Original accepted proposals only. No re-admission, decoding or test estimates.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
