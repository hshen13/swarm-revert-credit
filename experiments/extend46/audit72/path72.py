"""Recount all single-root loss sets on accepted training graphs. No inference.
Rejected proposals are not vertices. Validate RD separately via replay46.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from math import fsum
import json,os,sys

J=Path('/workspace/arr_swarm/rounds/extend46')
CREDIT='3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f'


def solve(parents):
    """For each deletion return reachable, lost, and contested proper descendants."""
    cones=[]
    losses=[]
    boundary=[]
    for i,ps in enumerate(parents):
        if len(set(ps))!=len(ps) or any(type(j) is not int or not 0<=j<i for j in ps):
            raise ValueError('expected distinct earlier parents')
        reach=some=0
        all_lost=(1<<i)-1 if ps else 0
        for j in ps:
            reach|=cones[j]
            some|=losses[j]
            all_lost&=losses[j]
        cones.append(reach|(1<<i))
        losses.append(all_lost|(1<<i))
        boundary.append(some & ~all_lost)
    result=[(set(),set(),set()) for _ in parents]
    for t,column in enumerate((cones,losses,boundary)):
        for child,mask in enumerate(column):
            mask &= ~(1<<child)
            while mask:
                bit=mask&-mask
                result[bit.bit_length()-1][t].add(child)
                mask^=bit
    return result


def graph(board,links):
    out=[]
    for i,c in enumerate(board):
        if i and board[i-1]['wave']>c['wave']:raise ValueError('unordered board')
        active=links[c['wave'],c['reader']]
        ps=[j for j,p in enumerate(board[:i]) if p['wave']+1==c['wave']
            and p['reader']!=c['reader'] and p['value'] in active]
        if (not ps)!=(c['wave']==1):raise ValueError('unreachable original post')
        out.append(ps)
    return out


def features(v,row,q,events):
    board=row['waves'][-1]['board']
    links={(w['wave'],a['reader']):a['triggers'] for w in row['waves'] for a in w['readers']}
    parents=graph(board,links)
    for i,(reachable,lost,contested) in enumerate(solve(parents)):
        problem,ep,_,rc,_,metrics,delta=next(events)
        assert problem==row['problem'] and ep==row['episode']
        kept,shared=v.edit(board,links,i,True)
        assert kept==[c for j,c in enumerate(board) if j!=i and j not in lost]
        assert sorted(contested)==shared and contested<=reachable-lost and bool(contested)==bool(reachable-lost)
        assert lost<=reachable and rc['hard_lost']==len(lost)
        _,trace=v.replay46(row,q,i,True)
        rd=set(trace['removed'])-{i}
        assert rd<=lost and len(lost-rd)==rc['saved_original_descendants']
        root=board[i]['wave']
        later={j for j in reachable if board[j]['wave']>root+1}
        deep=bool(later&lost)
        rddeep=bool(later&rd)
        assert deep==bool(rc['deep']) and len((lost-rd)&later)==rc['saved_beyond_next']
        x,y=delta['S_vs_FCS'],delta['RD_vs_R0']
        assert (not x or lost) and (not y or rd)
        protected=reachable-lost
        counts=dict(posts=1,multiple_parents=int(len(parents[i])>1),
            reachable_roots=int(bool(reachable)),reachable_pairs=len(reachable),
            hard_roots=int(bool(lost)),hard_pairs=len(lost),hard_deep=int(deep),
            fallback_roots=int(bool(protected)),fallback_pairs=len(protected),
            frontier_pairs=len(contested),protected_later_pairs=len(protected&later),
            preserved_all=int(bool(reachable) and not lost),preserved_some=int(bool(protected and lost)),
            potential_deep=int(bool(later)),prevented_deep=int(bool(later) and not deep),
            rd_roots=int(bool(rd)),rd_pairs=len(rd),rd_deep=int(rddeep),
            rescued_roots=int(bool(lost-rd)),rescued_pairs=len(lost-rd),
            distinct_mechanisms_cooccur=int(bool(protected and lost-rd)))
        for mode,amount,far in (('hard',x,deep),('rd',y,rddeep)):
            counts[mode+'_changed']=int(amount!=0)
            counts[mode+'_changed_shallow']=int(not far and amount!=0)
            counts[mode+'_changed_deep']=int(far and amount!=0)
            counts[mode+'_flips']=metrics['hard_sign_flips' if mode=='hard' else 'repaired_sign_flips']
            counts[mode+'_flips_deep']=int(far)*counts[mode+'_flips']
            counts[mode+'_changed_protected']=int(bool(amount and protected))
        yield problem,counts,(abs(x),abs(x) if deep else 0,abs(y),abs(y) if rddeep else 0)


def summarize(items):
    totals=Counter()
    support=defaultdict(set)
    cols=[[],[],[],[]]
    for problem,counts,mass in items:
        totals.update(counts)
        for k,n in counts.items():
            if n:support[k].add(problem)
        for a,x in zip(cols,mass,strict=True):a.append(x)
    return dict(counts=dict(totals),questions={k:len(support[k]) for k in totals},
                abs_delta=dict(zip(('hard','hard_deep','rd','rd_deep'),map(fsum,cols),strict=True)))


def run(k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and k in (3,4,5)
    src=J/'audit62/credit_signal.py'
    assert sha256(src.read_bytes()).hexdigest()==CREDIT
    sys.path.insert(0,str(src.parent))
    import credit_signal as a
    assert Path(a.__file__).resolve()==src
    g=a.setup()
    v,tasks,_=g.validate_runtime()
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    source=Path(snapshot(v.BASE))
    assert source.name==v.REV and len(tasks)==128
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(source,local_files_only=True))
    result=dict(source=g.sha(Path(__file__).resolve()),credit=CREDIT,runtime=g.RUNTIME,
        dataset='musique',training_only=True,scope='Static trigger paths. No re-answer, label-side evaluation or gradient.',
        seeds=[],runs={})
    all_events=[]
    unique=[]
    shared=[]
    for seed in range(1,k+1):
        sample=[]
        first=None
        for arm in a.MODES:
            head=f'{arm}-s{seed}'
            proof,pin,updates=g.prove(arm,seed)
            events=[]
            signal=J/f'audit62/signal-musique-{head}.json'
            signal_pin=g.sha(signal)
            ref=g.read(signal,signal_pin)
            assert ref['receipt']==pin and ref['script']==CREDIT and ref['runtime']==g.RUNTIME
            assert len(ref['steps'])==len(updates)==8
            for step,u in enumerate(updates,1):
                def read(name):
                    path=f'results/clean_train/{head}/update_{step}/{name}.json'
                    return g.read(g.W/path,proof['files'][path])
                rows=read('rollout')['rows']
                scores=read('scores')
                outputs=read('advantages')['outputs']
                assert u['summary_sha256']==ref['steps'][step-1]['summary'] and len(rows)==64
                _,observed=g.index_actions(rows,outputs,seed,step,list(tasks)[16*(step-1):16*step])
                g.check_credits(arm,rows,tasks,scores,observed)
                measured=a.measure(v,prompts,tasks,arm,rows,scores,observed)
                batch=[item for row in rows for item in features(v,row,tasks[row['problem']][0],measured)]
                assert next(measured,None) is None
                if step==1:
                    if first is None:
                        first=batch
                        shared.extend(batch)
                        unique.extend(batch)
                    else:assert first==batch
                else:unique.extend(batch)
                events.extend(batch)
            current=summarize(events)
            tally=current['counts']
            sig=ref['strata']['all']
            for own,old in [('posts','roots'),('hard_deep','deep'),('hard_pairs','hard_lost'),
                            ('rescued_pairs','saved_original_descendants'),('hard_changed','S_vs_FCS_changed'),
                            ('rd_changed','RD_vs_R0_changed')]:
                assert tally[own]==sig['counts'][old]
            for own,old in [('hard','S_vs_FCS'),('rd','RD_vs_R0')]:
                assert current['abs_delta'][own]==sig['contrasts'][old]['sum_abs']
            result['runs'][head]=dict(receipt=pin,signal=signal_pin,**current)
            sample.extend(events)
        all_events.extend(sample)
        result['seeds'].append(summarize(sample))
    result.update(all=summarize(all_events),common_once=summarize(unique),first_only=summarize(shared))
    return result


if __name__=='__main__':
    print(json.dumps(run(int(sys.argv[1])),sort_keys=True,allow_nan=False))
