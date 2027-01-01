"""Where do correct online training answers first appear, and when is a first-wave post indispensable?
Only original training proposals. No labels or identifiers in exports, no model calls."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import importlib.util, json, os, sys
J=Path('/workspace/arr_swarm/rounds/extend46')
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
SCAN='bcf2b2164ef0936272f312fd16548343281344188342db27b5ba51422c812109'
FILE=Path('/dev/shm/arr_swarm_extend46/storage86.LEHcpe/files86.json')
CUTS=('em','absent','early','late','after_two','late_ewr','late_rd','late_both','late_h1','late_r1',
      'late_ewr_only_deep','late_rd_only_deep','deep_position_ewr','deep_position_rd','first_roots','valid_removed')
def key(c):return c['wave'],c['reader']
def onehop(row,q,v,root,replace):
    """Only wave 2 original posts need a surviving trigger. Reconsider duplicates in order."""
    posts={key(c):c for c in row['waves'][-1]['board']}
    assert root[0]==1 and root in posts
    hands=v.hands_for(q)
    done=[];last=[]
    for j,layer in enumerate(row['waves'],1):
        wave=[]
        assert layer['wave']==j
        for a in layer['readers']:
            r=a['reader'];k=(j,r)
            if k==root:continue
            active=j==1 or any(c['reader']!=r and c['value'] in a['triggers'] for c in last)
            if a['posted']:
                if j!=2 or active:wave.append(posts[k])
            elif replace and active and k>root and a['check'] in {'duplicate_pair','duplicate_value','duplicate_reader_value'}:
                status,c=v.card(a['call']['text'],r,hands[r],q['evidence'],done,wave)
                if status=='posted':wave.append(dict(c,wave=j,share=r))
        last=wave;done.extend(wave)
    return done

def rowcount(g,v,row,q,answers):
    t=Counter(rows=1)
    ok=row['answer'] is not None and g.norm(row['answer']) in set(map(g.norm,answers))
    assert ok==bool(row['em'])
    if not ok:return t
    t['em']=1
    board=row['waves'][-1]['board']
    target=g.norm(row['answer'])
    def present(b):return any(g.norm(c['value'])==target for c in b)
    w=min((c['wave'] for c in board if g.norm(c['value'])==target),default=0)
    if w<2:
        t['early' if w else 'absent']=1
        return t
    t['late']=1
    t['after_two']=int(w>2)
    links={(layer['wave'],a['reader']):a['triggers'] for layer in row['waves'] for a in layer['readers']}
    seen=set()
    for i,c in enumerate(board):
        if c['wave']!=1:continue
        t['first_roots']+=1
        direct=board[:i]+board[i+1:]
        assert present(direct) and present(v.replay46(row,q,i,False)[0])
        hard=v.edit(board,links,i,True)[0]
        rd=v.replay46(row,q,i,True)[0]
        assert all(p in rd for p in hard)
        h1=onehop(row,q,v,key(c),False)
        r1=onehop(row,q,v,key(c),True)
        assert h1==[p for p in direct if p['wave']>2 or p in hard]
        assert [p for p in r1 if p['wave']<=2]==[p for p in rd if p['wave']<=2]
        miss={name for name,b in [('h1',h1),('ewr',hard),('r1',r1),('rd',rd)] if not present(b)}
        if 'ewr' in miss:t['valid_removed']+=1
        if 'ewr' in miss and 'h1' not in miss:t['deep_position_ewr']+=1
        if 'rd' in miss and 'r1' not in miss:t['deep_position_rd']+=1
        if {'ewr','rd'}<=miss:t['late_both']=1
        seen.update(miss)
    assert t['first_roots']
    for tag in seen:t['late_'+tag]=1
    if 'ewr' in seen and 'h1' not in seen:t['late_ewr_only_deep']=1
    if 'rd' in seen and 'r1' not in seen:t['late_rd_only_deep']=1
    return t

def combine(xs):
    z=Counter()
    for x in xs:z.update(x)
    return z
def diff(a,b):
    return {k:a.get(k,0)-b.get(k,0) for k in CUTS}
def spread(qs):
    out={}
    for k in CUTS:
        vals=[q[k] for q in qs]
        s=sum(vals)
        out[k]=dict(net=s,up=sum(v>0 for v in vals),down=sum(v<0 for v in vals),same=vals.count(0),
                    plus=sum(max(0,v) for v in vals),minus=sum(max(0,-v) for v in vals),leave_one=[s-max(vals),s-min(vals)])
    return out
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    f=J/'audit61/groups8.py'
    assert f.resolve()==f and sha256(f.read_bytes()).hexdigest()==GPIN
    spec=importlib.util.spec_from_file_location('groups8',f)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    scan=g.read(FILE,SCAN)['runs']
    proof={};obs={};shared={};per={}
    for seed in range(1,6):
        arms=g.ARMS if seed<=2 else g.ARMS[:4]
        for arm in arms:
            assert not (J/'STOP').exists()
            ref,pin,updates=g.prove(arm,seed)
            head=ref['run']
            assert pin==scan['musique/'+head]['receipt']
            counts={k:Counter() for k in tasks}
            steps=[]
            for i,u in enumerate(updates,1):
                data=g.W/'results/clean_train'/head/('update_'+str(i))/'rollout.json'
                rows=g.read(data,ref['files'][data.relative_to(g.W).as_posix()])['rows']
                assert len(rows)==64 and Counter(r['problem'] for r in rows)==Counter({p:4 for p in list(tasks)[16*(i-1):16*i]})
                total=Counter()
                for r in rows:
                    p=r['problem']
                    t=rowcount(g,v,r,*tasks[p])
                    total.update(t);counts[p].update(t)
                steps.append(dict(summary=u['summary_sha256'],counts=total))
                if i==1:assert shared.setdefault(seed,total)==total
            assert all(x['rows']==4 for x in counts.values())
            obs[arm,seed]=counts
            totals=combine(counts.values())
            assert totals==combine(x['counts'] for x in steps)
            proof[head]=dict(receipt=pin,steps=steps,totals=totals)
        print('seed',seed,file=sys.stderr,flush=True)
    def compute(seeds):
        by={}
        for p in tasks:
            values={arm:combine(obs[arm,s][p] for s in seeds) for arm in (g.ARMS if max(seeds)<=2 else g.ARMS[:4])}
            x=diff(values['S'],values['F-CS'])
            y=diff(values['RD'],values['R0'])
            row={'X':x,'Y':y,'I':diff(y,x)}
            if max(seeds)<=2:
                for arm in g.ARMS[4:]:row['S_vs_'+arm]=diff(values['S'],values[arm])
            for k,r in row.items():by.setdefault(k,[]).append(r)
        return {k:spread(xs) for k,xs in by.items()}
    for s in range(1,6):per[str(s)]=compute([s])
    return dict(script=g.sha(Path(__file__)),runtime=g.RUNTIME,scan=SCAN,groups=GPIN,runs=proof,
                per_seed=per,first_two=compute([1,2]),all_main=compute([1,2,3,4,5]),training_only=True,
                scope='Paired by question, not later actions. Structural retention under first-wave cuts only. No re-answer.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
