"""Group training trajectories, static re-crediting on their own measured teacher unions.
No new model calls. Cross-check step one against a separate main-arm implementation.
"""
from pathlib import Path
from collections import Counter,defaultdict
import sys,os,json,math
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'audit54'))
from groups import sha,read,module

def reassess(v,x,s,credit,tasks,prompts,i,tail):
    board=x['waves'][-1]['board']
    q,gold=tasks[x['problem']]
    binary=v.BINARY46 and len(gold)==1 and v.norm(gold[0]) in ('yes','no')
    groups=prompts.aliases(gold)
    index=s['scoring']['union_index']
    calls=s['scoring']['union_calls']
    def grade(b,arm,pos):
        values={v.norm(z['value']) for z in b}
        return sum(math.exp(math.fsum(calls[k]['tokens'])) for k,names in zip(index[arm][pos],groups,strict=True)
                   if binary or any(v.norm(a) in values for a in names))
    orig=grade(board,'D',i)
    assert orig==s['factual'][x['episode']][int(not binary)] and index['D'][i]==index['P'][i]==index['H'][i]
    i+=1
    edges={(w['wave'],a['reader']):a['triggers'] for w in x['waves'] for a in w['readers']}
    data=Counter(rollouts=1,em=int(x['em']))
    for j,card in enumerate(board):
        group=credit.pop((x['episode'],card['wave'],card['reader']))
        direct=board[:j]+board[j+1:]
        hard,_=v.edit(board,edges,j,True)
        flat,_=v.replay46(x,q,j,False)
        repaired,info=v.replay46(x,q,j,True)
        u=orig-grade(direct,'D',i)
        z=orig-grade(hard,'H',i)
        a=orig-grade(flat,'P',i)
        b=a if flat==repaired else orig-grade(repaired,'P',tail)
        tail+=flat!=repaired
        i+=1
        assert (hard!=direct or z==u) and (repaired==flat or hard!=direct)
        data.update(roots=1,group=group!=0,card=u!=0,ewr=z!=0,r0=a!=0,rd=b!=0,
                    cascade=direct!=hard,repaired_cascade=flat!=repaired,
                    changed=u!=z,changed_readmit=a!=b,rescues=len(repaired)-len(info['inserted'])-len(hard),
                    sign_reversal=u*z<0,sign_reversal_readmit=a*b<0,
                    zero_to_nonzero=u==0 and z!=0,nonzero_to_zero=u!=0 and z==0,
                    zero_to_nonzero_readmit=a==0 and b!=0,nonzero_to_zero_readmit=a!=0 and b==0,
                    opposite_group_card=u*group<0,opposite_group_ewr=z*group<0,
                    zero_group_with_recursive_signal=group==0 and z!=u,changed_abs_over_001=abs(z-u)>.001)
    return data,i,tail

def main(arm):
    assert __debug__ and arm in ('F-GS','F-GP') and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    f=D/f'inactive-wiki-{arm}.json'
    original=read(f)
    assert original['script']==sha(D/'overlap.py')
    v=module('v',Path('train/verify_train.py'))
    tasks,_=v.sources()
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    res=dict(scope='Static training only. Computed rewards on the same generated actions, no policy comparison.',
             script=sha(Path(__file__)),source=sha(f),runtime=sha(Path('runtime.sha256')),arm=arm,runs={})
    allq=defaultdict(Counter)
    active=set()
    for seed in '123':
        name=f'{arm}-s{seed}'
        ref=original['runs'][name]
        proof=J/f'fit50/verified/wiki/{name}.json'
        r=read(proof)
        assert sha(proof)==ref['receipt'] and r['runtime']==res['runtime'] and all(sha(Path(k))==z for k,z in r['files'].items())
        updates=[]
        for t in range(1,9):
            folder=Path('results/clean_train')/name/f'update_{t}'
            rows=read(folder/'rollout.json')['rows']
            info=read(folder/'summary.json')
            s=read(folder/'scores.json')
            out=read(folder/'advantages.json')['outputs']
            _,audit=v.board_credit(arm,rows,tasks,s,info,prompts)
            assert audit['path']=='trainer_union50'
            active.update(m['problem'] for m in out if m['advantage']!=0)
            credit={(m['episode'],m['wave'],m['reader']):m['advantage'] for m in out if m['reader'] is not None}
            ix=s['scoring']['union_index']
            n,tail=0,len(ix['D'])
            counts=Counter()
            for j,x in enumerate(rows):
                assert ix['D'][n]==ix['G'][j]
                stat,n,tail=reassess(v,x,s,credit,tasks,prompts,n,tail)
                counts.update(stat)
                allq[x['problem']].update(stat)
            assert n==len(ix['D'])==len(ix['H']) and tail==len(ix['P'])
            assert len(credit)==sum(len(w['readers']) for x in rows for w in x['waves'])-counts['roots']
            if arm=='F-GP':assert not any(credit.values())
            updates.append(counts)
        total=sum(updates,Counter())
        assert total['group']==ref['counts']['posted_nonzero'] and total['roots']==ref['counts']['posted']
        assert total['em']==ref['all_questions']['em'] and total['rollouts']==512
        print(name,dict(total),flush=True)
        res['runs'][name]=dict(counts=total,first=updates[0],union=r['union_sha256'],receipt=sha(proof))
    assert set(tasks)==set(allq)
    silent=set(tasks)-active
    quiet=sum((allq[q] for q in silent),Counter())
    check=original['coverage']['all']
    assert len(silent)==check.get('active_0',0) and quiet['em']==check.get('always_silent_em',0)
    assert quiet['rollouts']==check.get('always_silent_rollouts',0)
    res.update(silent=dict(quiet),silent_questions=len(silent),distinct_questions={
       k:sum(c[k]>0 for c in allq.values()) for k in ('changed','changed_readmit','zero_to_nonzero',
       'sign_reversal','zero_group_with_recursive_signal','cascade')})
    dest=D/f'contrast-wiki-{arm}.json'
    content=(json.dumps(res,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==content
    else:
        with dest.open('xb') as stream:stream.write(content)
    print(sha(dest),'silent',dict(quiet),res['distinct_questions'])
if __name__=='__main__':main(sys.argv[1])
