"""Independent six-way board census. Only the recorded reference-matching final answers.
Use the frozen validation primitive and reader hands. No calls to edit() or replay46()."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from itertools import product
from math import fsum
import os,sys,importlib.util,json
J=Path('/workspace/arr_swarm/rounds/extend46')
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
METHODS=('Card','H1','EWR','R0','R1','RD')
def key(c):return c['wave'],c['reader']

def replay(v,q,hands,row,cut,depth,replace):
    accepted={(c['wave'],c['reader']):c for c in row['waves'][-1]['board']}
    assert cut in accepted
    done=[];last=[]
    for w,layer in enumerate(row['waves'],1):
        assert w==layer['wave']
        current=[]
        for a in layer['readers']:
            r=a['reader'];i=(w,r)
            if i==cut:continue
            trigger=w==1 or any(c['reader']!=r and c['value'] in a['triggers'] for c in last)
            if a['posted']:
                if not (0<w-cut[0]<=depth) or trigger:current.append(accepted[i])
            elif replace and i>cut and trigger and a['check'] in ('duplicate_pair','duplicate_value','duplicate_reader_value'):
                status,fresh=v.card(a['call']['text'],r,hands[r],q['evidence'],done,current)
                if status=='posted':current.append(dict(fresh,wave=w,share=r))
        done.extend(current);last=current
    return done

def same(g,bs,x):
    return {key(c) for c in bs if g.norm(c['value'])==x}

def mark(g,row,cut,branches):
    # Record retention of the original correct value. Do not decide whether a reader would answer it.
    answer=g.norm(row['answer'])
    board=row['waves'][-1]['board']
    original=same(g,board,answer)
    posts={key(c):c for c in board}
    found=[same(g,b,answer) for b in branches]
    a,b,c,d,e,f=map(bool,found)
    flags=set()
    if original:flags.add('original_present')
    if cut in original:flags.add('removed_value')
    if a and not b:flags.add('loss_next')
    if b and not c:flags.add('loss_deep')
    if d and not e:flags.add('readmit_next')
    if e and not f:flags.add('readmit_deep')
    if not a and b or not b and c or not d and e or not e and f:flags.add('gain_with_depth')
    if (b and not c)!=(e and not f):flags.add('different_deep_loss')
    if (a and not c)!=(d and not f):flags.add('different_loss')
    if c and not f:flags.add('reverse')
    if not c and f:
        flags.add('kept_by_recheck')
        flags.add('replaces_root' if cut in original else 'other_root')
        if not original:flags.add('value_initially_absent')
        if found[-1]&original:flags.add('recovered_original')
        if found[-1]-original:flags.add('new_source')
        if any(k[0]==cut[0] for k in found[-1]-original):flags.add('same_wave')
        if any(k[0]>cut[0] for k in found[-1]-original):flags.add('later_wave')
        if any(k[1]!=cut[1] for k in found[-1]-original):flags.add('different_author')
        if any(k[1]==cut[1] for k in found[-1]-original):flags.add('same_author')
        if any(x['value']==posts[cut]['value'] and key(x) not in posts for x in branches[-1]):flags.add('raw_value')
    return flags

def summarize(events):
    return {k:dict(positions=len(xs),questions=len({p for p,*_ in xs}),
                   episodes=len({(p,e,name) for p,e,name,w in xs}),
                   weighted=fsum(1/w for p,e,name,w in xs)) for k,xs in sorted(events.items())}

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    path=J/'audit61/groups8.py'
    assert path.resolve()==path and sha256(path.read_bytes()).hexdigest()==GPIN
    spec=importlib.util.spec_from_file_location('g',path)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    runs={};all_events=defaultdict(list);once=defaultdict(list)
    for seed in range(1,6):
        for arm in g.ARMS[:4]:
            assert not (J/'STOP').exists()
            proof,pin,updates=g.prove(arm,seed)
            name=proof['run'];events=defaultdict(list);t=Counter()
            for step in range(1,9):
                p=g.W/'results/clean_train'/name/('update_'+str(step))/'rollout.json'
                rows=g.read(p,proof['files'][p.relative_to(g.W).as_posix()])['rows']
                for r in rows:
                    q,gold=tasks[r['problem']]
                    correct=r['answer'] is not None and g.norm(r['answer']) in set(map(g.norm,gold))
                    assert correct==bool(r['em'])
                    board=r['waves'][-1]['board'];t.update(episodes=1,roots=len(board),correct=int(correct))
                    if not correct:continue
                    hands=v.hands_for(q)
                    t.update(correct_roots=len(board),target=int(bool(same(g,board,g.norm(r['answer'])))))
                    for card in board:
                        cut=key(card)
                        branches=[replay(v,q,hands,r,cut,depth,b) for b,depth in product((False,True),(0,1,len(r['waves'])))]
                        assert branches[0]==[c for c in board if key(c)!=cut]
                        for k in mark(g,r,cut,branches):
                            event=(r['problem'],r['episode'],name,len(board))
                            events[k].append(event);all_events[k].append(event)
                            if arm=='F-CS' or step!=1:once[k].append(event)
            runs[name]=dict(receipt=pin,counts=t,events=summarize(events))
        print('seed',seed,flush=True,file=sys.stderr)
    return dict(script=g.sha(Path(__file__)),groups=GPIN,runtime=g.RUNTIME,runs=runs,all=summarize(all_events),
                common_once=summarize(once),methods=METHODS,training_only=True,
                scope='Structural check on correct original outputs. No score, decoding, or inference about correctness after editing.')
if __name__=='__main__':print(json.dumps(main(),allow_nan=False,sort_keys=True))
