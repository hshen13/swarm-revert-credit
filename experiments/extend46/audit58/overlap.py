"""Training-only overlap of group-credit support. No private identifiers leave memory."""
from pathlib import Path
from collections import Counter
import sys,os,json
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'audit56'))
from group_pair import g,o,collect,sha,read

def audit(arm):
    assert __debug__ and arm in ('F-GS','F-GP') and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    ref=J/'audit56/groups-wiki-s12.json'
    expected=read(ref)
    assert expected['script']==sha(J/'audit56/group_pair.py') and expected['runtime']==sha(Path('runtime.sha256'))
    assert expected['groups']==sha(Path(g.__file__)) and expected['outcome']==sha(Path(o.__file__))
    assert expected['verifier']==sha(Path('train/verify_train.py'))
    v=g.module('v',Path('train/verify_train.py'))
    tasks,_=v.sources()
    binary={q for q,(_,a) in tasks.items() if v.BINARY46 and len(a)==1 and o.norm(a[0]) in ('yes','no')}
    out=dict(scope='Descriptive only. The four diagnostic questions were identified in the first two training seeds.',
             arm=arm,script=sha(Path(__file__)),reference=sha(ref),runs={},diagnostic={})
    truth=[]
    schedule=None
    selected=None
    for seed in (1,2,3):
        name=arm+'-s'+str(seed)
        rec,affected,zeros,batches,flat,first,byq=collect(arm,seed,v,tasks,binary)
        if seed<3:
            assert json.loads(json.dumps(rec))==expected['runs'][name]
        if schedule is None:schedule=flat
        assert flat==schedule and set(byq)==set(tasks) and len(batches)==32
        items,=[b for b,steps in batches.items() if (6,4,1) in [s[:3] for s in steps]]
        assert len(items)==4 and all(s[:3] in ((6,4,1),(6,8,2)) for s in batches[items])
        if selected is None:selected=items
        assert selected==items
        hit=sum((byq[q] for q in items),Counter())
        hit['questions_with_signal']=sum(byq[q]['active']>0 for q in items)
        out['runs'][name]=rec
        out['diagnostic'][name]=hit
        truth.append(byq)
        print(name,rec['zero_steps'],rec['all_inactive_questions'],dict(hit))
    coverage={}
    for label,qs in [('binary',binary),('other',set(tasks)-binary),('all',set(tasks))]:
        counts=Counter()
        for q in qs:
            c=[r[q] for r in truth]
            for key in ('active','active_readers','active_answerer','em','any_alias'):
                counts[key+'_'+str(sum(bool(z[key]) for z in c))]+=1
            if not any(z['active'] for z in c):
                counts['always_silent_rollouts']+=sum(z['rollouts'] for z in c)
                counts['always_silent_em']+=sum(z['em'] for z in c)
                counts['always_silent_any_alias']+=sum(z['any_alias'] for z in c)
                counts['always_silent_em_questions']+=int(any(z['em'] for z in c))
        coverage[label]=dict(questions=len(qs),**counts)
    out['coverage']=coverage
    target=D/f'inactive-wiki-{arm}.json'
    raw=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if target.exists():assert target.read_bytes()==raw
    else:
        with target.open('xb') as f:f.write(raw)
    print(sha(target),coverage['all'])
if __name__=='__main__':audit(sys.argv[1])
