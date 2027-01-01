"""Independent gate check via the pinned replay implementation. Archived training only."""
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from pathlib import Path
import json, os, sys

J = Path('/workspace/arr_swarm/rounds/extend46')
PIN = 'c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'

def slot(c):
    return c["wave"],c["reader"]

def inspect(g,v,q,hands,row,orig,root,i):
    def disable(pred):
        return dict(row,waves=[dict(layer,readers=[
            a if a['posted'] or not pred(a['reader']) else dict(a,check='blocked')
            for a in layer['readers']]) for layer in row['waves']])
    h=v.replay46(disable(lambda r:True),q,i,True)[0]
    z=v.replay46(row,q,i,True)[0]
    same=v.replay46(disable(lambda r:r!=root[1]),q,i,True)[0]
    other=v.replay46(disable(lambda r:r==root[1]),q,i,True)[0]
    missing=set(orig)-{slot(c) for c in h}-{root}
    def gain(b):return {slot(c) for c in b}&missing
    t=Counter(roots=1,cascade=int(bool(missing)),lost=len(missing),saved=len(gain(z)),rescue=int(bool(gain(z))))
    for k in missing:
        t['children_'+''.join(str(int(k in gain(b))) for b in [same,other,z])]+=1
    if gain(z):
        t['deep_cascade']+=int(any(w>root[0]+1 for w,r in missing))
        t['saved_deeper']+=int(any(w>root[0]+1 for w,r in gain(z)))
        t['all_saved']+=int(missing==gain(z))
    if not row['em']:return t
    def authors(b):return {slot(c) for c in b if g.norm(c['value'])==g.norm(row['answer'])}
    if authors(h):return t
    old=authors(z)
    x=authors(same)
    y=authors(other)
    if not (old or x or y):return t
    observed=('s' if any(r==root[1] for w,r in old) else '')+('o' if any(r!=root[1] for w,r in old) else '')
    enabled=('s' if x else '')+('o' if y else '')
    t['obs_'+observed+'_gates_'+enabled]+=1
    t['restored']+=int(bool(old))
    if observed!=enabled:
        t['mismatch']+=1
        t['same_after_other']+=int(bool(old and x) and min(x)>min(old))
        t['same_earlier_other']+=int(bool(old and x) and min(x)<min(old))
        t['same_wave']+=int(bool(old and x) and min(x)[0]==min(old)[0])
        t['absent_before']+=int(not (old & x))
    return t

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    path=J/'audit61/groups8.py'
    assert path.resolve()==path and sha256(path.read_bytes()).hexdigest()==PIN
    spec=importlib.util.spec_from_file_location('g',path)
    g=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    runs={}
    pooled=Counter()
    once=Counter()
    questions=defaultdict(Counter)
    for seed in range(1,6):
        for arm in g.ARMS[:4]:
            assert not (J/'STOP').exists()
            proof,pin,updates=g.prove(arm,seed)
            name=proof['run']
            steps=[]
            for step in range(1,9):
                p=g.W/'results/clean_train'/name/('update_'+str(step))/'rollout.json'
                rows=g.read(p,proof['files'][p.relative_to(g.W).as_posix()])['rows']
                assert len(rows)==64
                tally=Counter()
                for row in rows:
                    q,gold=tasks[row['problem']]
                    assert bool(row['em'])==(row['answer'] is not None and g.norm(row['answer']) in set(map(g.norm,gold)))
                    hands=v.hands_for(q)
                    board=row['waves'][-1]['board']
                    orig={slot(c):c for c in board}
                    assert len(orig)==len(board)
                    counts=Counter(boards=1,correct=int(row['em']))
                    for i,k in enumerate(orig):
                        counts.update(inspect(g,v,q,hands,row,orig,k,i))
                    questions[row['problem']].update(counts)
                    tally.update(counts)
                pooled.update(tally)
                if step!=1 or arm=='F-CS':once.update(tally)
                steps.append(tally)
            runs[name]=dict(receipt=pin,steps=steps)
        print('seed',seed,flush=True,file=sys.stderr)
    assert len(questions)==128 and all(x['boards']==80 for x in questions.values())
    active={k:sum(x[k]>0 for x in questions.values()) for k in pooled}
    return dict(script=g.sha(Path(__file__)),groups=PIN,runtime=g.RUNTIME,runs=runs,
                all=pooled,common_once=once,questions=active,training_only=True,
                scope='Candidate exclusion with frozen verifier on archived training proposals. No decoding or re-answer scores.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
