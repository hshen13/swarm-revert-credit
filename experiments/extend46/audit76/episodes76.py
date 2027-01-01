"""Uniform training episode, then uniform root post. CPU only, no model evaluation.
Do not export question identities, text, examples, private labels or scores per item.
"""
from collections import Counter,defaultdict
from pathlib import Path
from math import fsum,isfinite,isclose
from hashlib import sha256
import os,sys,json

J=Path('/workspace/arr_swarm/rounds/extend46')
CREDIT='3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f'
ARMS=('F-CS','S','R0','RD')
X,Y,I=KEYS=('S_vs_FCS','RD_vs_R0','interaction')
PARTS=('unaffected','cascade_only','same_slots','different_slots','rescue')

def near(x,y):
    assert isfinite(x) and isfinite(y) and isclose(x,y,abs_tol=1e-11,rel_tol=1e-13),(x,y)

def subset(row):
    lost,saved,joint,asym=(row[name] for name in ('hard_lost','saved','joint','asym'))
    assert 0<=saved<=lost and (not saved or joint) and (not asym or joint)
    if not lost:
        assert not joint and not any(row[z] for z in KEYS)
        return PARTS[0]
    if not joint:
        assert not row[I]
        return PARTS[1]
    if saved:return PARTS[4]
    return PARTS[3 if asym else 2]

def unpack(v,tasks,rows,stream):
    batch=[]
    for r in rows:
        roots=[]
        board=r['waves'][-1]['board']
        assert len({(c['wave'],c['reader']) for c in board})==len(board)
        assert all(1<=c['wave']<=4 and 0<=c['reader']<16 for c in board)
        for i,_ in enumerate(board):
            p,ep,_,rc,dc,_,d=next(stream)
            assert p==r['problem'] and ep==r['episode']
            lost,saved=rc['hard_lost'],rc['saved_original_descendants']
            deep=bool(rc['deep'])
            rdeep=False
            if deep:
                _,log=v.replay46(r,tasks[p][0],i,True)
                rdeep=any(board[j]['wave']>board[i]['wave']+1 for j in log['removed'])
            x,y,z=(d[key] for key in KEYS)
            assert y-x==z
            near(d['RD_vs_S']-d['R0_vs_FCS'],z)
            a=dict(hard_lost=lost,saved=saved,joint=dc['joint'],asym=dc['joint_insertion_asymmetry'],
                   deep=deep,rd_deep=rdeep,**{k:d[k] for k in KEYS})
            a['part']=subset(a)
            if a['part']=='same_slots':assert dc['inserted']>0
            if lost==saved:assert y==0
            roots.append(a)
        batch.append((r['problem'],roots))
    assert next(stream,None) is None
    return batch

def paired(values):
    rows=list(values.values())
    assert len(rows)>1 and len({len(z) for z in rows})==1 and rows[0]
    net=[fsum(z)/len(z) for z in rows]
    v=fsum(net)
    return dict(mean=v/len(net),leave_one=[(v-max(net))/(len(net)-1),(v-min(net))/(len(net)-1)],
                positive_questions=sum(z>0 for z in net),negative_questions=sum(z<0 for z in net))

def metric(data,key,part=None):
    values=[];by=defaultdict(list);ut=defaultdict(list)
    weights=[];abs_weights=[];abs_net=[];total=0;hit=0;nonnull=0;pos=neg=0
    for q,board in data:
        n=len(board)
        x=[r[key] for r in board if part is None or r['part']==part]
        values.extend(x)
        total+=len(x)
        hit+=int(any(x))
        nonnull+=int(bool(x))
        signed=fsum(x)
        pos+=int(signed>0)
        neg+=int(signed<0)
        by[q].append(signed/(n or 1))
        ut[q].append(signed)
        weights.append(by[q][-1])
        abs_weights.append(fsum(map(abs,x))/(n or 1))
        abs_net.append(abs(by[q][-1]))
    r=paired(by)
    near(r['mean'],fsum(weights)/len(data))
    s=fsum(values)
    size=fsum(map(abs,values))
    return dict(**r,roots=total,positive=sum(z>0 for z in values),negative=sum(z<0 for z in values),
                episodes_present=nonnull,episodes_changed=hit,positive_episodes=pos,negative_episodes=neg,
                sum_signed=s,sum_abs=size,root_mean=s/total if total else None,
                abs_mean=fsum(abs_weights)/len(data),mean_abs_net=fsum(abs_net)/len(data),
                per_board_sum=paired(ut)['mean'])

def summarize(data,questions,expected):
    counts=Counter(p for p,_ in data)
    assert len(set(questions))==len(questions)>1 and counts==Counter({q:expected for q in questions})
    n=len(data)
    totals=Counter()
    for _,board in data:
        totals['roots']+=len(board)
        totals['empty']+=not board
        for field,flag in [('hard_deep','deep'),('rd_deep','rd_deep'),('rescued_roots','saved'),('cascade','hard_lost')]:
            m=sum(bool(r[flag]) for r in board)
            totals[field]+=m
            totals['episodes_'+field]+=bool(m)
    out=dict(episodes=n,questions=len(questions),per_question=expected,**totals,
             contrasts={k:metric(data,k) for k in KEYS},
             interaction_parts={name:metric(data,I,name) for name in PARTS})
    out['event_mean']={field:fsum(sum(bool(r[flag]) for r in board)/(len(board) or 1)
                       for _,board in data)/n for field,flag in
                       [('hard_deep','deep'),('rd_deep','rd_deep'),('rescued_roots','saved'),('cascade','hard_lost')]}
    for key in ('mean','per_board_sum','sum_signed'):
        a,b,c=(out['contrasts'][k][key] for k in KEYS)
        near(b-a,c)
    for key in ('mean','per_board_sum','sum_signed','roots','abs_mean','sum_abs','positive','negative'):
        near(fsum(z[key] for z in out['interaction_parts'].values()),out['contrasts'][I][key])
    return out


def run(k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and k in (4,5) and not (J/"STOP").exists()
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
        dataset='musique',training_only=True,scope='Uniform episode and then uniform root. Empty boards score zero. No new answers.',
        seeds={},runs={})
    assert a.MODES==ARMS
    pooled=[]
    firsts=[]
    for seed in range(1,k+1):
        sample=[]
        first=None

        for arm in a.MODES:
            head=f'{arm}-s{seed}'
            proof,pin,updates=g.prove(arm,seed)
            data=[]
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
                batch=unpack(v,tasks,rows,a.measure(v,prompts,tasks,arm,rows,scores,observed))
                assert sum(len(roots) for p,roots in batch)==sum(ref['steps'][step-1]['strata'].values())
                if step==1:
                    if first is None:
                        first=batch
                        firsts.extend(batch)
                    else:assert first==batch
                data.extend(batch)
            current=summarize(data,list(tasks),4)
            for key in KEYS:
                q=current['contrasts'][key]
                old=ref['strata']['all']['contrasts'][key]
                assert q['positive']+q['negative']==old['changed']
                for metric in ('sum_abs','sum_signed'):assert q[metric]==old[metric]
            assert g.sha(signal)==signal_pin
            result['runs'][head]=dict(receipt=pin,signal=signal_pin,stats=current)
            sample.extend(data)
        pooled.extend(sample)
        result['seeds'][str(seed)]=summarize(sample,list(tasks),16)
    result.update(pooled=summarize(pooled,list(tasks),16*k),first=summarize(firsts,list(tasks)[:16],4*k))
    assert not (J/'STOP').exists()
    return result


if __name__=='__main__':print(json.dumps(run(int(sys.argv[1])),sort_keys=True,allow_nan=False))
