"""Visibility of depth contrasts on all accepted historical MuSiQue core trajectories.
Archive-only. No score or answer use, new labels, teacher or model calls.
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import importlib.util,json,os,sys

J=Path('/workspace/arr_swarm/rounds/extend46')
P=Path('/dev/shm/arr_swarm_extend46/preflight91.5MijWB/pins-musique.json')
PINS='897d94e93245aea5a993b96583bff2d7f23a873a9e5d250369e13b1dd1f903d3'
TRAIN='f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6'
DEPTH='60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955'
VER='14b9af506c94ad5af5a9c50c36c3a9b6a20d9963fa7c442212f44a08f8712810'
GROUP='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
RULES=('Card','H1','EWR','R0','R1','RD')
def module(p,pin):
    assert p.resolve()==p and sha256(p.read_bytes()).hexdigest()==pin
    spec=importlib.util.spec_from_file_location(p.stem,p)
    u=importlib.util.module_from_spec(spec)
    sys.modules[p.stem]=u
    spec.loader.exec_module(u)
    return u
def code(texts):
    ids={}
    return ''.join(str(ids.setdefault(k,len(ids))) for k in texts)
def projected(x):
    # Discard all answer and evaluation fields immediately. Only the frozen writer trace remains.
    return dict(waves=[dict(wave=w['wave'],board=w['board'],
        readers=[dict(reader=r['reader'],posted=r['posted'],triggers=r['triggers'],
                      check=r['check'],call=dict(text=r['call']['text'])) for r in w['readers']]) for w in x['waves']])
def patterns(v,d,q,row):
    board=row['waves'][-1]['board']
    links={(w['wave'],r['reader']):r['triggers'] for w in row['waves'] for r in w['readers']}
    for i,c in enumerate(board):
        wave=c['wave']
        direct=board[:i]+board[i+1:]
        hard=v.edit(board,links,i,True)[0]
        h1=[u for u in direct if u['wave']>wave+1 or u in hard]
        r0=v.replay46(row,q,i,False)[0]
        rd=v.replay46(row,q,i,True)[0]
        r1=d.replay(v,row,q,i,True,1)
        assert r0==d.replay(v,row,q,i,True,0) and rd==d.replay(v,row,q,i,True,None)
        assert hard==d.replay(v,row,q,i,False,None) and h1==d.replay(v,row,q,i,False,1)
        h=d.structure(board,i,h1,hard)
        r=d.structure(board,i,r1,rd)
        assert r[1]<=h[1]
        boards=[direct,h1,hard,r0,r1,rd]
        seen=code(d.visible(x) for x in boards)
        exact=code(v.policy_text(q,x,final=True) for x in boards)
        assert seen==exact
        assert (h[0]=='deep')==(h1!=hard) and (r[0]=='deep')==(r1!=rd)
        if r[0]=='deep':assert h[0]=='deep'
        yield wave,exact,int(h1!=hard),int(r1!=rd)
def run(v,d,g,tasks,run,h,common):
    arm,seed=run.rsplit('-s',1)
    receipt,pin,checks=g.prove(arm,int(seed))
    assert h==pin
    bins=Counter()
    board_sizes=Counter()
    first=Counter()
    counts=Counter()
    qkeys=Counter()
    for step in range(1,9):
        assert not (J/'STOP').exists()
        filename='results/clean_train/'+run+'/update_'+str(step)+'/rollout.json'
        rows=g.read(g.W/filename,receipt['files'][filename])['rows']
        assert len(rows)==64
        expected=[(p,j) for p in list(tasks)[16*(step-1):16*step] for j in range(4)]
        shared=[]
        for x,(p,j) in zip(rows,expected,strict=True):
            assert (x['problem'],x['replicate'])==(p,j)
            row=projected(x)
            q=tasks[p]
            if step==1:shared.append(g.digest(row))
            n=len(row['waves'][-1]['board'])
            assert 0<=n<=64
            qkeys[p]+=1
            board_sizes[n]+=1
            events=list(patterns(v,d,q,row))
            assert len(events)==n
            active=Counter()
            for wave,pat,h1,r1 in events:
                assert 1<=wave<=4 and (not h1 or wave<=2)
                bins[n,wave,pat]+=1
                if step==1:first[n,wave,pat]+=1
                active.update(dict(hard=h1,rd=r1,visible_h=int(pat[1]!=pat[2]),visible_r=int(pat[4]!=pat[5]),
                                   pair=int(pat[1]!=pat[2] or pat[4]!=pat[5])))
            counts.update(active)
            counts.update({k+'_boards':int(z>0) for k,z in active.items()})
        if step==1:assert common.setdefault(seed,shared)==shared
    assert set(qkeys)==set(tasks) and set(qkeys.values())=={4}
    assert sum(board_sizes.values())==512 and sum(k*w for k,w in board_sizes.items())==sum(bins.values())
    assert g.sha(J/'fit50/verified/musique'/(run+'.json'))==h
    table=lambda seq:[[n,w,s,c] for (n,w,s),c in sorted(seq.items())]
    return dict(receipt=h,counts=counts,board_sizes=sorted(board_sizes.items()),patterns=table(bins),first=table(first))
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    g=module(J/'audit61/groups8.py',GROUP)
    assert g.W==Path.cwd()
    v=module(g.VER,VER)
    d=module(J/'audit63/depth63.py',DEPTH)
    assert not v.BINARY46
    pins=g.read(P,PINS)
    assert set(pins)=={f'{a}-s{k}' for a in ('F-CS','S','R0','RD') for k in range(1,6)}
    path=g.W/'plan/clean/train.inputs.jsonl'
    assert g.sha(path)==TRAIN
    items=list(map(json.loads,path.read_bytes().splitlines()))
    assert all(set(x)=={'id','question','evidence'} for x in items)
    tasks={x['id']:x for x in items}
    assert len(items)==len(tasks)==128
    runs={};common={}
    for name,pin in sorted(pins.items()):
        runs[name]=run(v,d,g,tasks,name,pin,common)
        print('checked',name,file=sys.stderr,flush=True)
    assert len(common)==5 and not (J/'STOP').exists() and g.sha(path)==TRAIN and g.sha(P)==PINS
    return dict(scope='Fixed historical proposals only. Exact final text classes by root. No responses or scores.',
        script=g.sha(Path(__file__)),pinned=PINS,train=TRAIN,depth=DEPTH,verifier=VER,groups=GROUP,
        order=RULES,runs=runs)
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,separators=(',',':')))
