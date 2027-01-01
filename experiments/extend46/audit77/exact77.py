"""Conditional unit-loss opportunity with common anchors, adapted from contrast73. No new scores, inference or evaluation."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from fractions import Fraction as F
import os,json,sys,math
J=Path('/workspace/arr_swarm/rounds/extend46')
DEPTH='60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955'
SIGNAL='3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f'
NAMES=('hard','rd','interaction')


def contrast(cells):
    """Cancel identical, complete teacher request tuples within an update only."""
    weights=Counter()
    total=F(0)
    for sign,(value,key) in cells:
        if sign not in (1,-1):raise ValueError('coefficient')
        if value is None:
            if not key:raise ValueError('missing without open gate')
            weights[key]+=sign
        else:
            if value<0 or not math.isfinite(value):raise ValueError('invalid score')
            total+=sign*F(value)
    return ('unresolved' if any(weights.values()) else
            'zero' if not total else 'positive' if total>0 else 'negative')


def identify(cells):
    h1,h,r1,r=cells
    hard=[(1,h1),(-1,h)]
    rd=[(1,r1),(-1,r)]
    return contrast(hard),contrast(rd),contrast(rd+[(-s,c) for s,c in hard])


def cell(cat,cards,cache):
    keys=cat.gate(cards)
    if not any(keys):return 0.0,()
    ids=cat.prompts.encode(cat.v.policy_text(cat.q,cards,final=True))
    visible=[]
    for ok,target in zip(keys,cat.suffixes,strict=True):
        if not ok:continue
        h=sha256(json.dumps([ids,target],separators=(',',':')).encode()).hexdigest()
        visible.append((h,len(ids),len(target)))
    seq=tuple(visible)
    if not all(x in cache for x in seq):return None,seq
    return sum(cache[x] for x in seq),seq

def scan(a,d,v,prompts,tasks,rows,info,scores,observed):
    index=scores['scoring']['union_index']
    flat=scores['scoring']['union_calls']
    cache={}
    for rec in flat:
        key=rec['inputs_sha256'],rec['prompt_tokens'],rec['completion_tokens']
        value=math.exp(math.fsum(rec['tokens']))
        assert cache.setdefault(key,value)==value
    n=0
    tail=len(index['D'])
    measured=iter(a.measure(v,prompts,tasks,info['arm'],rows,scores,observed))
    for row in rows:
        problem,ep=row['problem'],row['episode']
        q,aliases=tasks[problem]
        board=row['waves'][-1]['board']
        cat=d.Catalog(v,prompts,q,aliases,flat)
        n+=1
        for i,c in enumerate(board):
            p,e,_,rc,_,_,delta=next(measured)
            assert p==problem and e==ep
            idx=n
            extra=rc['hard_lost']>rc['saved_original_descendants']
            idx_r=tail if extra else n
            tail+=int(extra)
            n+=1
            if not rc['deep']:continue
            h1,h,r1,r=cards=[d.replay(v,row,q,i,repair,depth) for repair in (False,True) for depth in (1,None)]
            assert h1!=h
            d.structure(board,i,h1,h)
            d.structure(board,i,r1,r)
            cells=[cell(cat,x,cache) for x in cards]
            for k,keys in ((1,index['H'][idx]),(3,index['P'][idx_r])):
                assert cells[k][0]==cat.value(cards[k],keys)
            missing=[x for x in (cells[0],cells[2]) if x[0] is None]
            counts=Counter(deep=1,deep_rd=int(r1!=r),rescued=int(bool(rc['saved_original_descendants'])),
                static_interaction=int(bool(delta['interaction'])),both_one_unknown=int(len(missing)==2),
                same_one_input=int(len(missing)==2 and missing[0][1]==missing[1][1]),
                same_one_board=int(h1==r1),same_full_board=int(h==r))
            result=identify(cells)
            for k,kind in zip(NAMES,result,strict=True):counts[k+'_'+kind]+=1
            counts['cancelled']=int(bool(missing) and result[-1]=='zero')
            for k,(one,full) in zip(('hard','rd'),((cells[0],cells[1]),(cells[2],cells[3]))):
                counts[k+'_full_off_one_on']=int(bool(one[1]) and not full[1])
                counts[k+'_both_off']=int(not one[1] and not full[1])

            # Coefficients of L(RD)-L(R1)-L(H)+L(H1) for one common anchor.
            # Collapse only identical inputs WITHIN this root, never across draws.
            def upper(seq):
                z=Counter()
                for item,sgn in zip(seq,(1,-1,-1,1),strict=True):z[item]+=sgn
                return sum(max(0,n) for n in z.values())
            bnd=upper([json.dumps(x,sort_keys=True,allow_nan=False) for x in cards])
            inputs=[tuple(prompts.encode(v.policy_text(q,x,final=True))) for x in cards]
            ub=upper(inputs)
            assert 0<=ub<=bnd<=2 and 3<=len(board)<=64
            assert (h1==r1)==(h==r)
            assert bnd==0 if h1==r1 else bnd==1 if r1==r else bnd==2
            assert inputs[0]!=inputs[1] and ((r1!=r)==(inputs[2]!=inputs[3]))
            full_pair=sum(m!=n for m,n in zip(inputs[:2],inputs[2:],strict=True))
            counts['deep']=1
            counts['both_diff']=int(full_pair==2)
            counts['hard_only']=int(h1!=h and r1==r)
            counts['one_diff']=int(full_pair==1)
            yield problem,counts,(len(board),bnd,ub)
    assert next(measured,None) is None
    assert n==len(index['D']) and tail==len(index['P'])


def summary(events):
    z=Counter()
    for p,c,_,_ in events:z.update(c)
    def report(which):
        x=[(p,c,n,up[which]) for p,c,(n,*up),w in events if up[which]]
        val=sum((F(bound,n) for _,_,n,bound in x),F(0))
        return dict(roots=len(x),questions=len({p for p,_,_,_ in x}),
                    cap_unit_one=sum(u==1 for _,_,_,u in x),cap_unit_two=sum(u==2 for _,_,_,u in x),
                    numerator=val.numerator,denominator=val.denominator,
                    unresolved=sum(c['interaction_unresolved'] for p,c,_,_ in x))
    def mass(key):
        r=sum((F(c[key],info[0]) for p,c,info,w in events),F(0))
        return [r.numerator,r.denominator]
    return dict(counts=dict(z),questions=len({p for p,c,x,w in events}),board=report(0),
                prompt=report(1),hard_total=mass('deep'),rd_total=mass('deep_rd'))

def main(k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and k in (4,5) and not (J/'STOP').exists()
    for path,h in [('audit62/credit_signal.py',SIGNAL),('audit63/depth63.py',DEPTH)]:
        assert sha256((J/path).read_bytes()).hexdigest()==h
    sys.path[:0]=[str(J/'audit62'),str(J/'audit63')]
    import credit_signal as a,depth63 as d
    assert Path(a.__file__).resolve()==J/'audit62/credit_signal.py' and Path(d.__file__).resolve()==J/'audit63/depth63.py'
    g=a.setup()
    v,tasks,_=g.validate_runtime()
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    source=Path(snapshot(v.BASE))
    assert source.name==v.REV and len(tasks)==128 and not v.BINARY46
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(source,local_files_only=True))
    all_events=[]
    once=[]
    firsts=[]
    finals=set()
    result=dict(dataset='musique',training_only=True,scope='Only hard-deep roots. Counts on fixed proposals, no new scores.',
        source=g.sha(Path(__file__).resolve()),signal=SIGNAL,depth=DEPTH,runtime=g.RUNTIME,runs={},seeds=[])
    summarize=summary
    groups={}
    for seed in range(1,k+1):
        for arm in d.ARMS:
            head=f'{arm}-s{seed}'
            proof,pin,updates=g.prove(arm,seed)
            finals.add(proof['after'])
            groups[head]=(proof,pin,updates)
    for seed in range(1,k+1):
        first=None
        sample=[]
        source=J/('audit63/depth-musique-'+'+'.join(f'{arm}-s{seed}' for arm in d.ARMS)+'.json')
        archive=g.read(source,g.sha(source))
        assert archive['script']==DEPTH and archive['signal_script']==SIGNAL
        for arm in d.ARMS:
            head=f'{arm}-s{seed}'
            proof,pin,updates=groups[head]
            ref=archive['runs'][head]
            assert ref['receipt']==pin and len(updates)==8
            run=[]
            w=g.INITIAL
            for step,u in enumerate(updates,1):
                def read(name):
                    path=f'results/clean_train/{head}/update_{step}/{name}.json'
                    return g.read(g.W/path,proof['files'][path])
                info=read('summary')
                assert info['before']['weights']==w
                rows=read('rollout')['rows']
                scores=read('scores')
                outputs=read('advantages')['outputs']
                assert len(rows)==64 and info['step']==step and info['arm']==arm
                _,observed=g.index_actions(rows,outputs,seed,step,list(tasks)[16*(step-1):16*step])
                g.check_credits(arm,rows,tasks,scores,observed)
                batch=[(p,c,x,w) for p,c,x in scan(a,d,v,prompts,tasks,rows,info,scores,observed)]
                old=ref['steps'][step-1]
                assert len(batch)==old['hard_deep'] and sum(c['deep_rd'] for _,c,_,_ in batch)==old['rd_deep']
                if step==1:
                    if first is None:
                        first=batch
                        firsts.extend(batch)
                        once.extend(batch)
                    else:assert first==batch
                else:once.extend(batch)
                run.extend(batch)
                w=info['after']['weights']
            assert w==proof['after']
            sample.extend(run)
            result['runs'][head]=dict(receipt=pin,**summarize(run))
        all_events.extend(sample)
        result['seeds'].append(dict(proof=g.sha(source),**summarize(sample)))
    result.update(all=summarize(all_events),common_once=summarize(once),first_only=summarize(firsts))
    assert not (J/'STOP').exists()
    return result


if __name__=='__main__':
    print(json.dumps(main(int(sys.argv[1])),sort_keys=True,allow_nan=False))
