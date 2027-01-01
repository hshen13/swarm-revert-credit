"""After training only: does cascade deletion remove the last overt answer span?
No test files, new inference, new objectives, ranking, or item-level exports.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys,os,json,math
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'audit54'))
from groups import sha,read,module
from outcome import norm

def spans(value,aliases):
    # Require contiguous normalized words within one field, not arbitrary substrings.
    text=" "+norm(value)+" "
    return any(" "+s+" " in text for s in aliases if s)

def tally(row,question,gold,v,seen):
    p=row["problem"]
    board=row["waves"][-1]["board"]
    links={(w['wave'],a['reader']):a['triggers'] for w in row['waves'] for a in w['readers']}
    aliases={norm(s) for s in gold}
    exact=lambda b:any(norm(c['value']) in aliases for c in b)
    binary=v.BINARY46 and len(gold)==1 and norm(gold[0]) in ('yes','no')
    label='binary' if binary else 'alias_present' if exact(board) else 'no_alias'
    n=Counter(rollouts=1,roots=len(board),correct=int(row['em']))
    visible=lambda b:any(spans(c[field],aliases) for c in b for field in ('key','value','sentence'))
    focus=label=='no_alias'
    if focus:
        n['has_empty_alias']+=int('' in aliases)
        n['question_span']+=int(spans(question['question'],aliases))
        assert (row['answer'] is not None and norm(row['answer']) in aliases)==bool(row['em'])
        fields={k for k in ('key','value','sentence') if any(spans(c[k],aliases) for c in board)}
        board_span=bool(fields)
        assert visible(board)==board_span
        key='visible' if board_span else 'not_visible'
        n[key]+=1
        n[key+'_correct']+=int(row['em'])
        n['sentence_only']+=int(fields=={'sentence'})
        n['sentence_only_correct']+=int(fields=={'sentence'} and row['em'])
        n['visible_outside_question']+=int(board_span and not n['question_span'])
        n['visible_outside_question_correct']+=int(board_span and not n['question_span'] and row['em'])
    for i,c in enumerate(board):
        direct=board[:i]+board[i+1:]
        hard,_=v.edit(board,links,i,True)
        if hard==direct:continue
        n['cascades']+=1
        if not focus:continue
        re,_=v.replay46(row,question,i,False)
        rd,_=v.replay46(row,question,i,True)
        for rule,left,right in [('hard',direct,hard),('repaired',re,rd)]:
            alive=visible(left)
            lost=alive and not visible(right)
            # Empty eligible alias sets imply zero score under the frozen teacher rule.
            supported=exact(left) or exact(right)
            if rule=='hard':assert not supported
            n[rule+'_admitted_alias']+=int(supported)
            n[rule+'_last_span_lost']+=int(lost)
            n[rule+'_lost_zero_both']+=int(lost and not supported)
            n[rule+'_lost_correct']+=int(lost and row['em'])
            n[rule+'_lost_correct_absent_question']+=int(lost and row['em'] and not n['question_span'])
    for k in list(n):
        if n[k]:
            seen[label,k].add(p)
            if k=='cascades' or '_lost' in k:n['episodes_'+k]=1
    return label,n

def pack(seen):
    return {g:{k:len(s) for (label,k),s in seen.items() if label==g} for g in sorted(set(k[0] for k in seen))}
def main(ds,seed,pair):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and ds in ('wiki','musique','hotpot')
    assert seed in list('12345') and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50')/ds
    arms={'direct':['F-CS','S'],'readmit':['R0','RD']}[pair]
    runtime=sha(Path('runtime.sha256'))
    proofs={}
    for arm in arms:
        run=arm+'-s'+seed
        f=J/f'fit50/verified/{ds}/{run}.json'
        r=read(f)
        assert (r['backend'],r['run'],r['runtime'],r['dataset'])==('trainer_union50',run,runtime,ds)
        assert r['rollouts']==512 and r['optimizer_steps']==64 and not r['review']
        assert all(sha(Path(k))==v for k,v in r['files'].items())
        proofs[run]=r
    assert len({(r['initial'],r['union_sha256'],r['dev'],tuple(r['caps'])) for r in proofs.values()})==1
    ver=Path('train/verify_train.py')
    v=module('v',ver)
    tasks,_=v.sources()
    out=dict(scope='Training only. Retrospective lexical coverage, never a causal effect or held score.',
             dataset=ds,seed=int(seed),pair=pair,runtime=runtime,verifier=sha(ver),
             script=sha(Path(__file__)),norm=sha(J/'audit54/outcome.py'),runs={})
    both=defaultdict(set)
    plan=None
    baseline=None
    for run,ref in proofs.items():
        seen=defaultdict(set)
        batches=[]
        seq=[]
        totals=defaultdict(Counter)
        for i in range(1,9):
            folder=Path('results/clean_train')/run/f'update_{i}'
            rows=read(folder/'rollout.json')['rows']
            assert len(rows)==64
            batch=defaultdict(Counter)
            if i==1:
                trace=[(r['episode'],r['waves'][-1]['board'],r['answer']) for r in rows]
                if baseline is None:baseline=trace
                assert baseline==trace
            for row in rows:
                p=row['problem']
                seq.append((p,row["replicate"]))
                q,gold=tasks[p]
                label,n=tally(row,q,gold,v,seen)
                batch[label].update(n)
                totals[label].update(n)
            batches.append(dict(step=i,summary=sha(folder/'summary.json'),stats=batch))
        assert len(set(seq))==512 and len(set(k[0] for k in seq))==128
        if plan is None:plan=seq
        assert plan==seq
        for k,b in seen.items():both[k].update(b)
        out['runs'][run]=dict(receipt=sha(J/f'fit50/verified/{ds}/{run}.json'),steps=batches,
                              stats=totals,distinct=pack(seen))
        print(run,totals['no_alias'],flush=True)
    out['distinct']=pack(both)
    target=D/f'surface-{ds}-s{seed}-{pair}.json'
    blob=(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if target.exists():assert target.read_bytes()==blob
    else:
        with target.open('xb') as f:f.write(blob)
    print(sha(target),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main(*sys.argv[1:])
