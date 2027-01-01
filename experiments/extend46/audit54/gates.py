"""How often is static recursion unobservable under a board-value eligibility rule?
Only the four registered static interventions, on their own training trajectories.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,os,math,sys
from groups import read,sha,module,J,D
from outcome import norm

def one(v,task_db,prompts,r,scores,pos,credit,arm,count):
    question,gold=task_db[r['problem']]
    tags=prompts.aliases(gold)
    aliases={norm(a) for a in gold}
    binary=v.BINARY46 and len(gold)==1 and norm(gold[0]) in ('yes','no')
    base=r['waves'][-1]['board']
    values={norm(c["value"]) for c in base}
    group='binary' if binary else 'alias_present' if values&aliases else 'no_alias'
    stats=count[group]
    stats.update(rollouts=1,roots=len(base),correct=int(r['em']))
    t=scores['scoring']
    idx,table=t['union_index'],t['union_calls']
    links={(m['wave'],a['reader']):a['triggers'] for m in r['waves'] for a in m['readers']}
    def score(b,k,n):
        present={norm(c['value']) for c in b}
        mass=[math.exp(math.fsum(table[i]['tokens'])) for i in idx[k][n]]
        return sum(p for p,g in zip(mass,tags,strict=True) if binary or any(norm(a) in present for a in g))
    orig=score(base,'D',pos[0])
    assert orig==scores['factual'][r['episode']][int(not binary)]
    pos[0]+=1
    local=Counter()
    for i,c in enumerate(base):
        direct=base[:i]+base[i+1:]
        hard,_=v.edit(base,links,i,True)
        repl,_=v.replay46(r,question,i,False)
        rec,_=v.replay46(r,question,i,True)
        d,h,u=score(direct,'D',pos[0]),score(hard,'H',pos[0]),score(repl,'P',pos[0])
        z=u if repl==rec else score(rec,'P',pos[1])
        pos[0]+=1
        pos[1]+=int(repl!=rec)
        a,b,x,y=(orig-val for val in (d,h,u,z))
        assert credit.pop((r['episode'],c['wave'],c['reader']))=={'F-CS':a,'S':b,'R0':x,'RD':y}[arm]
        if group=='no_alias':
            assert orig==d==h==0
            assert all(bool(s)==bool(aliases & {norm(c['value']) for c in board}) for s,board in ((u,repl),(z,rec)))
        if hard==direct:assert a==b
        if rec==repl:assert x==y
        local.update(cascades=int(hard!=direct),repaired_cascades=int(rec!=repl),hard_changed=int(a!=b),
            repaired_changed=int(x!=y),interaction=int((b-a)!=(y-x)),r0_or_rd_nonzero=int(x!=0 or y!=0),
            any_recursive_change=int(a!=b or x!=y),hard_changed_over_001=int(abs(b-a)>.001),
            repaired_changed_over_001=int(abs(y-x)>.001))
    stats.update(local)
    for k in ('cascades','hard_changed','repaired_changed','any_recursive_change','r0_or_rd_nonzero'):
        stats['with_'+k]+=int(local[k]>0)

def main(ds,seed):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and ds in ('wiki','musique','hotpot')
    assert seed in list('12345') and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50')/ds
    path=Path('train/verify_train.py')
    f=D/f'groups-{ds}-s{seed}.json'
    data=read(f)
    assert sha(path)==data["verifier"] and data["runtime"]==sha(Path('runtime.sha256'))
    v=module('v',path)
    tasks,_=v.sources()
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    result=dict(scope='Static teacher credit only, observed training rows. No new answers or held-out scores.',
                script=sha(Path(__file__)),groups=sha(f),norm=sha(D/'outcome.py'),arms={})
    for arm in ('F-CS','S','R0','RD'):
        name=arm+'-s'+seed
        receipt=J/f'fit50/verified/{ds}/{name}.json'
        assert sha(receipt)==data['arms'][arm]['receipt']
        assert all(sha(Path(k))==h for k,h in read(receipt)['files'].items())
        total=defaultdict(Counter)
        for i in range(1,9):
            folder=Path('results/clean_train')/name/f'update_{i}'
            s=read(folder/'scores.json')
            calls=s['scoring']['union_index']
            pos=[0,len(calls['D'])]
            assigned={(m['episode'],m.get('wave'),m.get('reader')):m['advantage']
                      for m in read(folder/'advantages.json')['outputs'] if m.get('reader') is not None}
            for r in read(folder/'rollout.json')['rows']:
                one(v,tasks,prompts,r,s,pos,assigned,arm,total)
            assert pos==[len(calls['H']),len(calls['P'])] and len(calls['D'])==len(calls['H'])
            assert not any(assigned.values())
        result['arms'][arm]=total
        print(arm,total['no_alias'])
    out=D/f'gates-{ds}-s{seed}.json'
    raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if out.exists():assert out.read_bytes()==raw
    else:
        with out.open('xb') as stream:stream.write(raw)
    print(sha(out))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main(*sys.argv[1:])
