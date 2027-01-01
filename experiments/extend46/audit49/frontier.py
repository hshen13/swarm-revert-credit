"""How often does static erasure miss routing opportunities? Training diagnostics only.
Recompute reader eligibility on fixed edited boards. No new text, reward or answer is produced.
"""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import json,sys,importlib.util
from exposure import sha,read,W,J,norm
assert __debug__
D=Path(__file__).resolve().parent

def worker(ds,head):
    assert ds in ('wiki','musique','hotpot') and head.split('-')[0] in ('R0','RD')
    out=J/'fit48/verified'/ds/(head+'.json')
    gate=read(out)
    root=W/ds
    assert gate['dataset']==ds and gate['run']==head and gate['runtime']==sha(root/'runtime.sha256')
    assert not gate['review'] and gate['backend']=='trainer_forward48'
    assert all(sha(root/k)==h for k,h in gate['files'].items())
    assert sha(root/'checks'/(head+'.json'))==gate['report']
    verifier=root/'train/verify_train.py'
    spec=importlib.util.spec_from_file_location('ver',verifier)
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    report=read(root/'checks'/(head+'.json'))
    assert not report['errors'] and not report['review'] and report['verifier_sha256']==sha(verifier)
    f=root/'plan/clean/train.inputs.jsonl'
    assert sha(f)==read(root/'plan/clean/split_audit.json')['files_sha256'][f.name]
    data={q['id']:q for q in map(json.loads,f.read_bytes().splitlines())}
    assert len(data)==128 and all(set(q)=={'question','id','evidence'} for q in data.values())
    total=Counter()
    by_cut=defaultdict(Counter)
    episodes=defaultdict(set)
    questions=defaultdict(set)
    def record(feature,k=1):
        if k>0:
            total[feature]+=k
            by_cut[wave][feature]+=k
            episodes[feature].add(r['episode'])
            questions[feature].add(r['problem'])
    used=set()
    for step in range(1,9):
        u=root/'results/clean_train'/head/f'update_{step}'
        rows=read(u/'rollout.json')['rows']
        info=read(u/'scores.json')
        edits=iter(info['edits'])
        for r in rows:
            assert r['episode'] not in used
            used.add(r['episode'])
            q=data[r['problem']]
            hands=v.hands_for(q)
            docs=q['evidence']
            normal=[norm(doc) for doc in docs]
            @lru_cache(None)
            def reaches(value):
                keyword=norm(value)
                return {j for j,h in enumerate(hands) if keyword and any(keyword in normal[i] for i in h)}
            def route(b,w):
                frontier=defaultdict(list)
                for c in b:
                    if c['wave']!=w-1:continue
                    for z in reaches(c['value'])-{c['reader']}:
                        if c['value'] not in frontier[z]:frontier[z].append(c['value'])
                return frontier
            assert len(r['waves'])>=2
            board=r['waves'][-1]['board']
            writers={(w['wave'],a['reader']):a for w in r['waves'] for a in w['readers']}
            front={w:route(board,w) for w in range(2,5)}
            for w in range(2,5):
                claim={i:v.triggers(board,w,i,h,docs) for i,h in enumerate(hands)}
                assert {i:t for i,t in claim.items() if t}==front[w]
                if w<=len(r['waves']) and (w==2 or r['waves'][w-1]['readers']):
                    assert {i:a['triggers'] for (j,i),a in writers.items() if j==w}==front[w]
            for i,post in enumerate(board):
                wave=post['wave']
                e=next(edits)
                assert (e['episode'],e['wave'],e['reader'])==(r['episode'],wave,post['reader'])
                alt,trace=v.replay46(r,q,i,True)
                assert trace==e['trace']['rd']
                record('deletions')
                record('with_replacement',int(bool(trace['inserted'])))
                record('with_cascade',int(len(trace['removed'])>1))
                # Eligibility is conditional on asking for another round. At wave 2 no MORE decision intervenes.
                affected=False
                activated=False
                for w in range(wave+1,5):
                    orig=front[w]
                    edited=route(alt,w)
                    new=set(edited)-set(orig)
                    lost=set(orig)-set(edited)
                    common=set(orig)&set(edited)
                    changed=[j for j in common if orig[j]!=edited[j]]
                    new_content=[j for j in common if set(edited[j])-set(orig[j])]
                    if new or changed:affected=True
                    if new:activated=True
                    record("new_triggers_on_retained_reader",len(new_content))
                    record('new_eligible',len(new))
                    record('lost_eligible',len(lost))
                    record('changed_triggers',len(changed))
                    if w==2:
                        record('immediate_new',len(new))
                        record('immediate_lost',len(lost))
                        record('immediate_changed',len(changed))
                    if new or new_content:
                        assert any(c[0]==w-1 for c in trace["inserted"])
                    if new and w>=3:record('later_new',len(new))
                record('roots_new_or_changed',int(affected))
                record('roots_with_new_reader',int(activated))
                # Compare routed eligibility of the originally posted children, without asserting answer stability.
                for j in trace['removed']:
                    if j==i:continue
                    c=board[j]
                    w,z=c['wave'],c['reader']
                    assert w>wave
                    record('discarded_descendants')
                    record('discarded_with_recomputed_trigger',int(z in route(alt,w)))
                for c in alt:
                    w,z=c['wave'],c['reader']
                    if w<=wave:continue
                    assert z in route(alt,w)
        assert next(edits,None) is None
    assert len(used)==512
    return dict(ds=ds,head=head,receipt=sha(out),script=sha(Path(__file__)),support=sha(D/'exposure.py'),
                questions_seen=128,episodes_seen=512,totals=total,by_root_wave=by_cut,
                episodes={k:len(x) for k,x in episodes.items()},questions={k:len(x) for k,x in questions.items()},
                scope='static conditional routes with historical proposals only. No inference. Waves >= 3 require a fresh MORE decision.')
if __name__=='__main__':
    ds,head=sys.argv[1:]
    result=worker(ds,head)
    dest=D/f'{ds}-{head}.json'
    buf=(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==buf
    else:
        with dest.open('xb') as f:f.write(buf)
    print(sha(dest),result['totals'],result['questions'])
