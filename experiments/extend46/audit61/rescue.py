"""Static rescue on committed, receipt-bound MuSiQue training rollouts. No generation or label access."""
import os,sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
J=D.parent
W=Path('/dev/shm/arr_swarm_extend46/fit50/musique')
RT='8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f,pin=None):
    b=f.read_bytes()
    assert pin is None or hashlib.sha256(b).hexdigest()==pin
    return json.loads(b)
def position(c):return c['wave'],c['reader']
def check(head,partial=False):
    assert __debug__ and Path.cwd()==W and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert head in {a+'-s'+s for a in ('S','F-CS','R0','RD') for s in '12345'}
    assert h(W/'runtime.sha256')==RT
    assert h(J/'audit53/availability.py')=='10c7609056c5a94ad72800bb4d1b0a1867741fb6c69652519a6979ae1bd46e38'
    assert h(J/'audit58/paths.py')=='4769c83e0b351c82939078037328657e12dc2e78531e7f57ffb4c426bfe6e634'
    sys.path[:0]=[str(J/'audit53'),str(J/'audit58')]
    import availability as baseline
    from paths import dependents
    from swarm.tasks import TaskInput
    from swarm.ours_v4 import sentences
    from swarm.learning46 import reconstruct,BINARY
    assert not BINARY
    v=baseline.module('frozen',W/'train/verify_train.py')
    assert not v.BINARY46
    src=W/'plan/clean/train.inputs.jsonl'
    records=list(map(json.loads,src.read_bytes().splitlines()))
    inputs={q['id']:q for q in records}
    assert len(records)==len(inputs)==128 and all(set(q)=={'id','question','evidence'} for q in records)
    home=W/'results/clean_train'/head
    if partial:
        assert head=='R0-s1'
        report=W.parents[1]/'mu61b.cQTB86/report.json'
        proof=read(report,'2cb0c3d72dfb7a419b8bf6826d78248adc4387d5f77507d837e391cdf20e9132')
        assert proof['status']=='incomplete' and not proof['errors'] and not proof['review']
        pins=[z['summary_sha256'] for z in proof['runs'][head]['updates']]
        assert len(pins)==6
    else:
        report=J/f'fit50/verified/musique/{head}.json'
        proof=read(report)
        assert proof['run']==head and proof['dataset']=='musique' and proof['runtime']==RT and not proof['review']
        assert proof['backend']=='trainer_union50' and proof['caps']==[64,32] and proof['rollouts']==512
        pins=[proof['files'][f'results/clean_train/{head}/update_{i}/summary.json'] for i in range(1,9)]
    distinct=defaultdict(set)
    boards=defaultdict(set)
    totals=Counter()
    checks=Counter()
    output=dict(head=head,partial=partial,script=h(Path(__file__)),runtime=RT,proof=h(report),inputs=h(src),steps=[],
                scope='Training-only event counts for hard cascade and RD using fixed proposals. No re-answering.')
    for step,sig in enumerate(pins,1):
        folder=home/f'update_{step}'
        info=read(folder/'summary.json',sig)
        assert info['step']==step and head==info['arm']+'-s'+str(info['seed_index'])
        rows=read(folder/'rollout.json',info['files']['rollout.json'])['rows']
        assert len(rows)==64
        shadow=J/f'audit50/shadow-musique-{head}-{step}.json'
        ref=read(shadow)
        assert ref['source']==sig and ref['runtime']==RT and ref['training_only']
        assert ref['script']==h(J/'audit50/shadow.py')
        count=Counter()
        for row in rows:
            q=inputs[row['problem']]
            problem=q['id']
            checks.update(baseline.analyze(row,q,v))
            task=TaskInput(problem,'T1',q['question'],tuple(q['evidence']),())
            numbered=[sentences(task,part) for part in task.policy_evidence_indices(16)]
            board=row['waves'][-1]['board']
            writes={(w['wave'],a['reader']):a for w in row['waves'] for a in w['readers']}
            original={position(c) for c in board}
            assert len(original)==len(board)
            lost=dependents(board,row['waves'])
            for i,x in enumerate(board):
                def event(key,n=1):
                    if n:
                        count[key]+=n
                        distinct[key].add(problem)
                        boards[key].add((problem,tuple((position(c),c['key'],c['value'],c['sentence']) for c in board),i))
                event('roots')
                hard=[c for k,c in enumerate(board) if i!=k and k not in lost[i]]
                rd,tr=reconstruct(task,numbered,row,i,True)
                assert hard==v.edit(board,{k:a['triggers'] for k,a in writes.items()},i,True)[0]
                assert rd==v.replay46(row,q,i,True)[0]
                new=[y for y in rd if position(y) not in original]
                assert all(writes[position(y)]['check'].startswith('duplicate_') for y in new)
                event('roots_with_insertion',int(bool(new)))
                event('inserted',len(new))
                if not lost[i]:continue
                event('hard_cascades')
                event('joint',int(bool(new)))
                event('hard_lost',len(lost[i]))
                event('deep',int(any(board[j]['wave']>x['wave']+1 for j in lost[i])))
                saved=0
                for j in lost[i]:
                    y=board[j]
                    parents=[c for c in rd if c['wave']==y['wave']-1 and c['reader']!=y['reader']
                             and c['value'] in writes[position(y)]['triggers']]
                    assert bool(parents)==(y in rd)
                    if new:event('descendants_with_insertion')
                    if not parents:continue
                    saved+=1
                    event('saved_original_descendants')
                    support=[c for c in parents if c in new]
                    event('saved_direct' if support else 'saved_indirect')
                    event('saved_with_root_value',int(any(z['value']==x['value'] for z in support)))
                    event('saved_via_third_reader',int(any(z['reader']!=x['reader'] for z in support)))
                    event('saved_beyond_next',int(y['wave']>x['wave']+1))
                event('roots_with_rescue',int(bool(saved)))
                event('fully_restored_roots',int(saved==len(lost[i])))
        for k in ('roots','hard_cascades','inserted','roots_with_insertion','roots_with_rescue','saved_original_descendants'):
            assert count[k]==ref['counts'][k]
        assert count['hard_cascades']-count['fully_restored_roots']==ref['counts']['repaired_cascades']
        totals.update(count)
        output['steps'].append(dict(summary=sig,shadow=h(shadow),counts=dict(count)))
    for k in ('roots','hard_cascades','joint','hard_lost','descendants_with_insertion','saved_direct','saved_indirect'):
        assert totals[k]==checks[k]
    assert checks['rescued_roots']==totals['roots_with_rescue']
    output.update(totals=dict(totals),baseline=dict(checks),questions={k:len(v) for k,v in distinct.items()},
                  board_and_root={k:len(v) for k,v in boards.items()})
    name='rescue-musique-'+head+('-u6' if partial else '')+'.json'
    raw=(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with (D/name).open('xb') as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    print(name,h(D/name),dict(totals),output['questions'],output['board_and_root'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    assert len(sys.argv)==2 or sys.argv[2:]==['--through-six']
    check(sys.argv[1],len(sys.argv)>2)
