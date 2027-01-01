"""Read completed training traces only. Separate reward eligibility from answer EM."""
from collections import Counter
from pathlib import Path
import json,os,re,string,sys
from groups import read,sha,module,ARMS,J,D

def norm(x):
    x=x.lower().translate(str.maketrans("","",string.punctuation))
    return ' '.join(re.sub(r'\b(?:a|an|the)\b',' ',x).split())

def analyze(r,answers,is_binary,sc,weights):
    ep=r['episode']
    aliases={norm(s) for s in answers}
    values={norm(c['value']) for c in r['waves'][-1]['board']}
    match=r['answer'] is not None and norm(r['answer']) in aliases
    assert match==r['em']
    ok=match and (is_binary or norm(r['answer']) in values)
    level=sc['factual'][ep][0 if is_binary else 1]
    if not is_binary and not aliases & values:assert level==0
    final=r["waves"][-1]
    count=0
    for w in r["waves"]:
        for a in w.get("answerer_samples",[]):
            credit=weights.pop((ep,a['action']))
            assert credit==(float(ok)-level if w is final else 0)
            count+=1
    assert 1<=count<=3
    return Counter(rollouts=1,answerer_calls=count,em=int(match),credited=int(ok),
        correct_missing_exact_value=int(match and not ok),any_alias=int(bool(aliases&values)),level_zero=int(level==0),
        no_level_despite_alias=int(bool(aliases&values) and level==0),
        final_zero_advantage=int(float(ok)==level))

def main(ds,seed):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and ds in ('wiki','musique','hotpot')
    assert seed in list('12345') and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50')/ds
    f=D/f'groups-{ds}-s{seed}.json'
    base=read(f)
    assert base["script"]==sha(D/'groups.py') and base["runtime"]==sha(Path('runtime.sha256'))
    path=Path('train/verify_train.py')
    assert sha(path)==base["verifier"]
    v=module('v',path)
    tasks,_=v.sources()
    result=dict(scope='Committed training rewards only. Each trace counted once, irrespective of epochs.',
                script=sha(Path(__file__)),groups=sha(f),arms={})
    for arm in ARMS:
        name=arm+'-s'+seed
        p=J/f'fit50/verified/{ds}/{name}.json'
        data=base["arms"][arm]
        assert sha(p)==data["receipt"]
        assert all(sha(Path(k))==h for k,h in read(p)['files'].items())
        classes={k:Counter() for k in ('binary','other','zero_step_unique_rollouts')}
        for i in range(1,9):
            folder=Path('results/clean_train')/name/f'update_{i}'
            summary=read(folder/'summary.json')
            picks={task for step in summary["optimizer_steps"] if step['gradient_norm']==0 for task in step["tasks"]}
            scores=read(folder/'scores.json')
            outputs=[m for m in read(folder/'advantages.json')['outputs'] if m['reader'] is None]
            expected={(m['episode'],m['action']):m['advantage'] for m in outputs}
            assert len(expected)==len(outputs)
            for r in read(folder/'rollout.json')['rows']:
                question=r['problem']
                ans=tasks[question][1]
                binary=v.BINARY46 and len(ans)==1 and norm(ans[0]) in {'yes','no'}
                counted=analyze(r,ans,binary,scores,expected)
                classes['binary' if binary else 'other'].update(counted)
                if question in picks:classes['zero_step_unique_rollouts'].update(counted)
            assert not expected
        both=classes['binary']+classes['other']
        assert both["rollouts"]==512 and both["answerer_calls"]==data['counts']['answerer']
        assert 512-both['final_zero_advantage']==data['counts']['answerer_nonzero']
        assert both['em']==both['credited']+both['correct_missing_exact_value']
        assert not classes['binary']['correct_missing_exact_value']
        result['arms'][arm]=classes
        print(name,both['answerer_calls'],both['em'],both['correct_missing_exact_value'],classes['zero_step_unique_rollouts'])
    dest=D/f'outcome-{ds}-s{seed}.json'
    raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as stream:stream.write(raw)
    print(sha(dest))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main(*sys.argv[1:])
