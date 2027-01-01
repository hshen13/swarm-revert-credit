"""Training-only value overlap with recursive credit changes on sealed MuSiQue records.
The one-wave comparisons below are structural, no model scores are imputed.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from math import fsum
import importlib.util,json,os
J=Path('/workspace/arr_swarm/rounds/extend46')
GATE='16908b0929ca01b59bdab59aebfc0c79e31dc6a38c63888b1451e5aa9357c974'
DEPTH='60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955'
GROUPS='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
TARGET='8e976ab4b15040eac9f1beafa7171963b832accb38709f41a98c7160c9a9bfeb'

def load(path,h):
    assert path==path.resolve() and sha256(path.read_bytes()).hexdigest()==h
    spec=importlib.util.spec_from_file_location(path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def category(card,names,norm):
    if norm(card['value']) in names:return 'match'
    if '' in names:return 'uncertain'
    spans=[' '+norm(card[k])+' ' for k in ('key','value','sentence')]
    return 'span' if any(' '+a+' ' in z for z in spans for a in names) else 'absent'

def add(c,cat,x,y,paths):
    hit=cat=='match'
    c['posts']+=1
    c[cat+'_posts']+=1
    c['matching_posts']+=hit
    c['changed_hits']+=hit and x!=0
    c['changed_others']+=not hit and x!=0
    c['both']+=bool(x and y)
    c['both_others']+=bool(x and y and not hit)
    for key,d in zip(('X','Y'),(x,y)):
        if not d:continue
        sign='up' if d>0 else 'down'
        for name in (key,key+'_'+cat):
            c[name]+=1
            c[name+'_'+sign]+=1
            c[name+'_mass']+=abs(d)
            c[name+'_'+paths[key]]+=1
            c[name+'_'+paths[key]+'_'+sign]+=1

def merge(items):
    items=list(items)
    return {k:(fsum if k.endswith('_mass') else sum)(z.get(k,0) for z in items)
            for k in sorted(set().union(*(z.keys() for z in items)))}

def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    g=load(Path(__file__).resolve().parents[1]/'audit74/gate74.py',GATE)
    depth=load(J/'audit63/depth63.py',DEPTH)
    m=load(J/'audit61/groups8.py',GROUPS)
    orig=g.batch
    batches=[]
    runs={}
    first={}
    def wrapper(v,tasks,prompts,rows,scores,outputs,arm):
        at=len(batches);step=at%8+1;seed=at//32+1
        assert arm==g.ARMS[at//8%4] and 1<=seed<=5
        head=f'{arm}-s{seed}'
        c=Counter()
        stream=iter(orig(v,tasks,prompts,rows,scores,outputs,arm))
        for row in rows:
            p=row['problem']
            q,gold=tasks[p]
            names=set(map(m.norm,gold))
            aliases={v.norm(s) for group in prompts.aliases(gold) for s in group}
            assert names==aliases and names
            board=row['waves'][-1]['board']
            for i,card in enumerate(board):
                assert m.norm(card['value'])==v.norm(card['value'])
                event=next(stream)
                assert event[0]==p and not event[1]
                x,y,k=(effect[0] for effect in event[-1])
                assert k==y-x
                cat=category(card,names,m.norm)
                paths={}
                for label,d,repair in [('X',x,False),('Y',y,True)]:
                    if not d:continue
                    assert event[2] and (not repair or event[3])
                    states=[depth.replay(v,row,q,i,repair,n) for n in (0,1,None)]
                    def mask(state):
                        return frozenset(m.norm(a['value']) for a in state)&names
                    base,one,end=map(mask,states)
                    assert base or end
                    if not base:code='gain'
                    elif end:code='retain' if one else 'return'
                    else:code='deep_loss' if one else 'next_loss'
                    paths[label]=code
                add(c,cat,x,y,paths)
                yield event
        assert next(stream,None) is None
        if step==1:assert first.setdefault(seed,c)==c
        runs.setdefault(head,[]).append(c)
        batches.append((step,arm,c))
    g.batch=wrapper
    doc=g.main('musique',5)
    assert sha256((json.dumps(doc,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()==TARGET
    assert len(batches)==160 and len(runs)==20 and all(len(z)==8 for z in runs.values())
    assert not (J/'STOP').exists()
    return dict(training_only=True,script=g.SHA(Path(__file__)),gate=GATE,groups=GROUPS,
        depth=DEPTH,replicated_gate=TARGET,runs={h:merge(z) for h,z in runs.items()},
        first={str(s):dict(c) for s,c in first.items()},
        all=merge(c for _,_,c in batches),
        once=merge(c for step,arm,c in batches if step!=1 or arm==g.ARMS[0]),
        note='X=S minus F-CS and Y=RD minus R0 on fixed training posts. Match uses normalized value. '
        'Absent only tests alias sequences within key, value, sentence. Loss by next wave vs full '
        'uses alias presence, not a one-hop teacher measurement. No model calls or held-out data.')

if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
