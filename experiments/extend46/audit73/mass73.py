"""Anonymous exact concentration and sensitivity for accepted training proposals only."""
from collections import Counter,defaultdict
from math import fsum
from hashlib import sha256
from pathlib import Path
import json,os,sys

J=Path('/workspace/arr_swarm/rounds/extend46')
CREDIT='3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f'
CONTRASTS=('S_vs_FCS','RD_vs_R0','interaction')


def concentration(vals):
    ranked=sorted(vals,reverse=True)
    total=fsum(ranked)
    if not total:return None
    return dict(max_share=ranked[0]/total,needed_for_half=next(i for i in range(1,len(ranked)+1)
                if fsum(ranked[:i])>=total/2))


def mass(x):
    by=defaultdict(list)
    for p,v in x:by[p].append(v)
    vals=[v for _,v in x if v]
    total=fsum(vals)
    size=fsum(map(abs,vals))
    large=[abs(v) for v in vals if abs(v)>.001]
    net=[fsum(z) for z in by.values()]+[0]*(128-len(by))
    return dict(changed=len(vals),positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),
                gt_1em3=len(large),sum_abs=size,sum_signed=total,
                affected_questions=len({p for p,v in x if v}),
                material_questions=len({p for p,v in x if abs(v)>.001}),
                pos_questions=sum(v>0 for v in net),neg_questions=sum(v<0 for v in net),
                abs_share_gt_1em3=fsum(large)/size if size else None,
                root_event=concentration(map(abs,vals)),
                question=concentration(fsum(map(abs,z)) for z in by.values()),
                leave_one=[total-max(net),total-min(net)])


def summarize(events):
    return dict(roots=len(events),contrasts={k:mass([(p,x[k]) for p,_,_,x in events]) for k in CONTRASTS})


def paired(events):
    direct=[(p,x['interaction']) for p,deep,saved,x in events if saved]
    other=[(p,x['interaction']) for p,deep,saved,x in events if not saved]
    deep=[(p,x['interaction']) for p,deep,saved,x in events if deep]
    return dict(restored=mass(direct),no_restoration=mass(other),deep=mass(deep))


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
        dataset='musique',training_only=True,scope='Fixed proposal credit differences. Equal question partition, no inference.',
        seeds=[],runs={})
    all_events=[]
    unique=[]
    shared=[]
    for seed in range(1,k+1):
        sample=[]
        first=None
        once=[]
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
                batch=[(p,bool(rc['deep']),bool(rc['saved_original_descendants']),x) for p,_,_,rc,_,_,x in measured]
                assert len(batch)==sum(len(row['waves'][-1]['board']) for row in rows)
                assert len(batch)==sum(ref['steps'][step-1]['strata'].values())
                assert next(measured,None) is None
                if step==1:
                    if first is None:
                        first=batch
                        once.extend(batch)
                        shared.extend(batch)
                        unique.extend(batch)
                    else:assert first==batch
                else:
                    unique.extend(batch)
                    once.extend(batch)
                events.extend(batch)
            current=summarize(events)
            for key in CONTRASTS:
                for metric in ('changed','gt_1em3','sum_abs','sum_signed','affected_questions'):
                    assert current['contrasts'][key][metric]==ref['strata']['all']['contrasts'][key][metric]
            result['runs'][head]=dict(receipt=pin,signal=signal_pin,roots=len(events))
            sample.extend(events)
        all_events.extend(sample)
        result['seeds'].append(dict(all=summarize(sample),common_once=summarize(once)))
    result.update(all=summarize(all_events),common_once=summarize(unique),first_only=summarize(shared),
                  interaction_once=paired(unique))
    return result


if __name__=='__main__':
    print(json.dumps(run(int(sys.argv[1])),sort_keys=True,allow_nan=False))
