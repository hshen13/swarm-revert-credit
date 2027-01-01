"""Second computation of direct vs recursive signed credit on accepted group data.
Solve reachability by intersecting parent cut sets. No calls to the edit implementation.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,math,os,sys
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'audit54'))
from outcome import norm,sha,read,module

def dependents(board,waves):
    causes={(w['wave'],a['reader']):set(a['triggers']) for w in waves for a in w['readers']}
    cuts={}
    removed=defaultdict(set)
    for k,y in enumerate(board):
        parents=[cuts[t] for t,x in enumerate(board) if x['wave']==y['wave']-1 and
                 x['reader']!=y['reader'] and x['value'] in causes[y['wave'],y['reader']]]
        cuts[k]={k}
        if parents:cuts[k]|=set.intersection(*parents)
        for t in cuts[k]-{k}:removed[t].add(k)
    return removed

def run(arm):
    assert __debug__ and arm in ('F-GS','F-GP') and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    v=module('frozen',Path('train/verify_train.py'))
    tasks,_=v.sources()
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    tok=AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True)
    aliases={}
    for q,(_,answers) in tasks.items():
        groups=defaultdict(set)
        for a in answers:groups[tuple(tok.encode('ANSWER: '+a,add_special_tokens=False))].add(norm(a))
        aliases[q]=len(answers)==1 and norm(answers[0]) in ('yes','no'),list(groups.values())
    source=D/f'contrast-wiki-{arm}.json'
    evidence=read(source)
    assert evidence['script']==sha(D/'contrast.py') and sha(Path('runtime.sha256'))==evidence['runtime']
    final=dict(scope='Hard cascade only on archived training logits. No regenerated answers.',
         reference=sha(source),script=sha(Path(__file__)),runs={})
    byquestion=defaultdict(set)
    for name,ref in evidence['runs'].items():
        proof=J/f'fit50/verified/wiki/{name}.json'
        assert sha(proof)==ref['receipt']
        rec=read(proof)
        stats={k:Counter() for k in ('binary','alias_lost','alias_retained','no_direct_alias','unchanged_board')}
        for n in range(1,9):
            folder=Path('results/clean_train')/name/f'update_{n}'
            def get(x):
                file=folder/(x+'.json')
                assert sha(file)==rec['files'][file.as_posix()]
                return read(file)
            ss=get('scores')
            tab=ss['scoring']
            idx=tab['union_index']
            cursor=0
            for r in get('rollout')['rows']:
                q=r['problem']
                binary,groups=aliases[q]
                base=ss['factual'][r['episode']][int(not binary)]
                board=r['waves'][-1]['board']
                drop=dependents(board,r['waves'])
                def value(which,deleted):
                    visible={norm(z['value']) for t,z in enumerate(board) if t not in deleted}
                    keys=idx[which][cursor]
                    mask={j for j,g in enumerate(groups) if binary or visible&g}
                    assert len(keys)==len(groups)
                    prob=sum(math.exp(math.fsum(tab['union_calls'][key]['tokens'])) for j,key in enumerate(keys) if j in mask)
                    return mask,prob
                assert value('D',set())[1]==value('H',set())[1]==base
                for k,root in enumerate(board):
                    cursor+=1
                    before,card=value('D',{k})
                    after,hard=value('H',{k}|drop[k])
                    assert after<=before
                    if not drop[k]:
                        kind='unchanged_board'
                        assert hard==card
                    elif binary:kind='binary'
                    elif after!=before:kind='alias_lost'
                    elif before:kind='alias_retained'
                    else:kind='no_direct_alias'
                    a=base-card
                    b=base-hard
                    flip=(a<0<b or a>0>b)
                    events=dict(roots=1,cascade=int(bool(drop[k])),card=int(a!=0),ewr=int(b!=0),
                           changed=int(a!=b),changed_abs_over_001=int(abs(a-b)>.001),sign_reversal=int(flip),
                           positive_to_negative=int(a>0>b),negative_to_positive=int(a<0<b),
                           nonzero_to_zero=int(a!=0==b),zero_to_nonzero=int(a==0!=b),
                           deeper=int(any(board[t]['wave']-root['wave']>1 for t in drop[k])),
                           same_reader_returns=int(any(board[t]['reader']==root['reader'] for t in drop[k])),
                           entire_gate_lost=int(bool(before and not after)),retained_changed=int(hard!=card and before==after))
                    stats[kind].update(events)
                    for key,val in events.items():
                        if val:byquestion[kind,key].add(q)
                cursor+=1
            assert cursor==len(idx['D'])==len(idx['H'])
        allrows=sum(stats.values(),Counter())
        for k in ('roots','cascade','card','ewr','changed','changed_abs_over_001','sign_reversal','nonzero_to_zero','zero_to_nonzero'):
            assert allrows[k]==ref['counts'].get(k,0),(name,k)
        final['runs'][name]=stats
    pooled={k:sum((v[k] for v in final['runs'].values()),Counter()) for k in stats}
    final['distinct']={k:{a:len(byquestion[k,a]) for a in pooled[k]} for k in pooled}
    for k in ('cascade','changed','sign_reversal','zero_to_nonzero'):
        assert len(set().union(*(byquestion[tag,k] for tag in pooled)))==evidence['distinct_questions'][k]
    raw=(json.dumps(final,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    out=D/f'paths-wiki-{arm}.json'
    if out.exists():assert out.read_bytes()==raw
    else:
        with out.open('xb') as f:f.write(raw)
    print(sha(out))
    for k in pooled:print(k,dict(+pooled[k]),'questions with flip',final['distinct'][k].get('sign_reversal',0))
if __name__=='__main__':run(sys.argv[1])
