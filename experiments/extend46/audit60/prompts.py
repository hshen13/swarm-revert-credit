"""Training inputs only. Does a retained immediate reply still have the same prompt?
Compare the A13 reader user text under static RD; never regenerate or score.
"""
from pathlib import Path
from collections import Counter,defaultdict
import os,json,hashlib
D=Path(__file__).resolve().parent
J=D.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def slot(c):return (c['wave'],c['reader'])

def measure():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    from swarm.tasks import TaskInput
    import swarm.ours_a13_relay as a
    from swarm.learning46 import reconstruct
    from swarm.ours_v4 import sentences,render_share
    runtime=sha(Path('runtime.sha256'))
    source=Path('plan/clean/train.inputs.jsonl')
    views=[json.loads(x) for x in source.read_bytes().splitlines()]
    assert len(views)==128 and all(set(q)=={'id','question','evidence'} for q in views)
    inputs={}
    for v in views:
        t=TaskInput(v['id'],'T1',v['question'],tuple(v['evidence']),())
        hands=t.policy_evidence_indices(16)
        lines=[sentences(t,h) for h in hands]
        shares=[render_share(t,h,l,prime=True) for h,l in zip(hands,lines)]
        inputs[t.id]=t,hands,lines,shares
    assert len(inputs)==128
    result=dict(script=sha(Path(__file__)),runtime=runtime,inputs=sha(source),runs={},availability={},
        scope='A13 user text of posted readers one wave later, within training only. Conditional on continuing. No new replies.')
    pooled=defaultdict(lambda:defaultdict(set))
    for seed in '123':
        f=J/f'audit53/availability-wiki-s{seed}.json'
        prior=read(f)
        assert prior['runtime']==runtime and prior['inputs']==sha(source)
        assert prior['script']==sha(J/'audit53/availability.py')
        assert set(prior['runs'])=={a+'-s'+seed for a in ('F-CS','S','RD','R0')}
        result['availability'][seed]=sha(f)
        for name,ref in sorted(prior['runs'].items()):
            receipt=J/f'fit50/verified/wiki/{name}.json'
            assert sha(receipt)==ref['receipt']
            proof=read(receipt)
            total=Counter()
            for i in range(1,9):
                rpath=Path('results/clean_train')/name/f'update_{i}/rollout.json'
                assert sha(rpath)==proof['files'][rpath.as_posix()]
                rows=read(rpath)['rows']
                assert len(rows)==64
                for row in rows:
                    q,hands,numbered,shares=inputs[row['problem']]
                    board=row['waves'][-1]['board']
                    writes={(w['wave'],r['reader']):r for w in row['waves'] for r in w['readers']}
                    def count(key):
                        total[key]+=1
                        for group in ('all',seed,name):pooled[group][key].add(q.id)
                    for j,parent in enumerate(board):
                        count('roots')
                        w=parent['wave']+1
                        children=[c for c in board if c['wave']==w]
                        if not children:continue
                        count('roots_with_next_post')
                        original=row['waves'][w-1]['board_before']
                        assert original==[c for c in board if c['wave']<w]
                        alt,_=reconstruct(q,numbered,row,j,True)
                        earlier=[c for c in alt if c['wave']<w]
                        visible_change=False
                        for c in children:
                            reader=c['reader']
                            if reader==parent['reader']:continue
                            count('next_other')
                            old=a.reader_triggers(q.evidence,hands[reader],original,reader,w)
                            assert old and old==writes[slot(c)]['triggers']
                            new=a.reader_triggers(q.evidence,hands[reader],earlier,reader,w)
                            relevant=parent['value'] in old
                            prefix='linked' if relevant else 'other'
                            count(prefix)
                            if c not in alt:
                                assert relevant and not set(old)&set(new)
                                count(prefix+'_removed')
                                if new:count('new_route')
                                continue
                            assert set(old)&set(new)
                            def req(b,links):
                                return a.reader_request(q,row['episode'],w,reader,shares[reader],b,links)
                            x,y=req(original,old),req(earlier,new)
                            assert x.action==y.action and x.seed==y.seed and x.system==y.system
                            if old==new:
                                mode='same_trigger_same_text' if x.text==y.text else 'same_trigger_new_text'
                            else:
                                mode='reordered' if set(old)==set(new) else 'new_trigger_set'
                                assert x.text!=y.text
                            count(prefix+'_'+mode)
                            visible_change|=x.text!=y.text
                        if visible_change:count('roots_with_changed_retained_prompt')
            assert total['roots']==ref['totals']['roots']
            result['runs'][name]=dict(counts=total,receipt=sha(receipt))
            print(name,dict(total),flush=True)
    result['distinct']={g:{k:len(v) for k,v in props.items()} for g,props in pooled.items()}
    prev=J/'audit57/prompts-wiki-s12.json'
    assert sha(prev)=='88ae72608cc5e9a2ffe4cbc50d553cb24a691a2d4c58da0d61aa245e1275d728'
    initial=read(prev)
    assert len(result['runs'])==12
    for key in ('runs','availability','distinct'):
        for group,prior in initial[key].items():
            if group!='all':assert result[key][group]==prior
    result['previous']=sha(prev)
    target=D/'prompts-wiki-s123.json'
    raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if target.exists():assert target.read_bytes()==raw
    else:
        with target.open('xb') as stream:stream.write(raw)
    print(sha(target))
if __name__=='__main__':measure()
