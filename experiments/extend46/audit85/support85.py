"""Separate same-reader repeats from cross-reader replacements on frozen training boards.
The switch gates previously rejected proposals only. No decoding or fresh scoring.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from pathlib import Path
import json, os, sys

J = Path('/workspace/arr_swarm/rounds/extend46')
PIN = 'c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
DUP = {'duplicate_pair', 'duplicate_reader_value', 'duplicate_value'}
MASKS = ('none', 'same', 'other', 'all')

def slot(c):
    return c['wave'], c['reader']

def replay(v, q, hands, row, orig, root, gate):
    assert gate in MASKS and root in orig
    past = []
    last = []
    for w, layer in enumerate(row['waves'], 1):
        assert w == layer['wave']
        now = []
        for a in layer['readers']:
            r = a['reader']
            k = w, r
            assert a['posted'] == (k in orig)
            if k == root:
                continue
            live = w == 1 or any(p['reader'] != r and p['value'] in a['triggers'] for p in last)
            if k in orig:
                if w <= root[0] or live:
                    now.append(orig[k])
            elif k > root and live and a['check'] in DUP:
                kind = 'same' if r == root[1] else 'other'
                if gate in ('all', kind):
                    status, card = v.card(a['call']['text'], r, hands[r], q['evidence'], past, now)
                    if status == 'posted':
                        now.append(dict(card, wave=w, share=r))
        past.extend(now)
        last = now
    return past

def branch(same, other, both):
    if both:
        return 'either' if same and other else 'same' if same else 'other' if other else 'joint'
    return 'blocked' if same or other else 'none'

def inspect(g, v, q, hands, row, orig, root, i):
    full = [replay(v,q,hands,row,orig,root,m) for m in MASKS]
    assert full[-1] == v.replay46(row,q,i,True)[0]
    sets = [{slot(c) for c in board} for board in full]
    hard = sets[0]
    assert hard <= set(orig) - {root}
    lost = set(orig) - hard - {root}
    assert all(hard <= s and root not in s and len(s)==len(b) for s,b in zip(sets,full))
    assert all(k[0] > root[0] for k in lost)
    out = Counter(roots=1,cascade=int(bool(lost)),lost=len(lost))
    saved = [s & lost for s in sets[1:]]
    rescue = branch(*map(bool,saved))
    out['root_'+rescue] += 1
    out['rescue'] += int(bool(saved[-1]))
    out['saved'] += len(saved[-1])
    out['deep'] += int(any(w>root[0]+1 for w,r in lost))
    for k in lost:
        kind = branch(*(k in s for s in saved))
        out['child_'+kind] += 1
        if k not in saved[-1]:
            continue
        out['immediate' if k[0]==root[0]+1 else 'later'] += 1
        out['returns_to_root_reader' if k[1]==root[1] else 'different_child_reader'] += 1
        a, = [a for a in row['waves'][k[0]-1]['readers'] if a['reader']==k[1]]
        supports = [c for c in full[-1] if c['wave']+1==k[0] and c['reader']!=k[1] and c['value'] in a['triggers']]
        assert supports and all(slot(c) not in hard for c in supports)
        fresh = [c for c in supports if slot(c) not in orig]
        out['direct' if fresh else 'indirect'] += 1
        if fresh:
            out['from_same'] += int(any(c['reader']==root[1] for c in fresh))
            out['from_other'] += int(any(c['reader']!=root[1] for c in fresh))
            out['same_cue'] += int(any(c['value']==orig[root]['value'] for c in fresh))
    if row['em']:
        target = g.norm(row['answer'])
        keep = [any(g.norm(c['value'])==target for c in b) for b in full]
        if not keep[0]:
            code = branch(*keep[1:])
            out['value_'+code] += 1
            out['restored'] += int(keep[3])
            out['overlap'] += int(keep[3] and bool(saved[-1]))
            out['value_from_root'] += int(keep[3] and g.norm(orig[root]['value'])==target)
    return out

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
                scope='Controlled duplicate eligibility on archived training proposals. No decoding or re-answer scores.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
