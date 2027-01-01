"""Training exposures only. Do not treat paired exposures as independent examples."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import os,sys,json
D=Path(__file__).resolve().parent
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha256((D/'credit_signal.py').read_bytes()).hexdigest()=='3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f'
import credit_signal as a
assert Path(a.__file__).resolve()==D/'credit_signal.py'
g=a.setup()
LABELS=('hard','deep','restored','indirect','restored_changed','deep_changed','interaction','recursive')
def profile(head,v,tasks,prompts):
    arm,seed=head.rsplit('-s',1)
    assert arm in a.MODES and seed in ('1','2','3','4','5')
    ref,pin,updates=g.prove(arm,int(seed))
    path=D/f'signal-musique-{head}.json'
    sig=g.sha(path)
    data=g.read(path,sig)
    assert data['head']==head and data['receipt']==pin and data['script']==g.sha(D/'credit_signal.py')
    assert data['training_only'] is True and len(data['steps'])==8
    events=[]
    sets={t:set() for t in LABELS}
    totals={t:Counter() for t in LABELS}
    initial=None
    for i,update in enumerate(updates,1):
        def read(k):
            path=f'results/clean_train/{head}/update_{i}/{k}.json'
            return g.read(g.W/path,ref['files'][path])
        rows=read('rollout')['rows']
        scores=read('scores')
        assert not scores['binary_policy']
        calls,values=g.index_actions(rows,read('advantages')['outputs'],int(seed),i,list(tasks)[16*(i-1):16*i])
        g.check_credits(arm,rows,tasks,scores,values)
        assert update['summary_sha256']==data['steps'][i-1]['summary']
        batch=list(a.measure(v,prompts,tasks,arm,rows,scores,values))
        if i==1:
            initial=(ref['union_sha256'],[(p,ep,k,rc,delta) for p,ep,k,rc,_,_,delta in batch])
        for p,ep,k,rc,_,metrics,delta in batch:
            flags=(rc['hard_lost'],rc['deep'],rc['saved_original_descendants'],rc['saved_indirect'],
                   rc['saved_original_descendants'] and delta['interaction'],rc['deep'] and delta['interaction'],
                   delta['interaction'],delta['RD_vs_R0'])
            for key,active in zip(LABELS,flags,strict=True):
                if active:
                    sets[key].add(p)
                    totals[key].update(roots=1,first=int(i==1),gates_off=metrics['all_gates_off'])
        events.extend(batch)
    for label,part in (('all',events),('any_rescue',[e for e in events if e[3]['saved_original_descendants']]),
                       ('deep',[e for e in events if e[3]['deep']])):
        assert a.summarize(part,events[0][-2])==data['strata'][label]
    return initial,sets,dict(signal=sig,receipt=pin,counts=totals)

def main(seed,which):
    assert seed in ('1','2','3','4','5') and which in ('2','4')
    dest=D/f'overlap-musique-{which}-s{seed}.json'
    assert not dest.exists()
    v,tasks,_=g.validate_runtime()
    assert not v.BINARY46 and len(tasks)==128
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    src=Path(snapshot(v.BASE))
    assert src.name==v.REV
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(src,local_files_only=True))
    heads=[arm+'-s'+seed for arm in (('R0','RD') if which=='2' else a.MODES)]
    initial=None
    sets,refs={},{}
    for head in heads:
        first,sets[head],refs[head]=profile(head,v,tasks,prompts)
        if initial is None:initial=first
        assert first==initial
    table={}
    for label in LABELS:
        cells=Counter(''.join('1' if p in sets[h][label] else '0' for h in heads) for p in tasks)
        assert sum(cells.values())==128
        table[label]=cells
    out=dict(script=g.sha(Path(__file__)),scope='MuSiQue training only. Bit positions in heads order. No example IDs.',
             runtime=g.RUNTIME,heads=heads,first_union=initial[0],runs=refs,questions=table)
    with dest.open('xb') as f:
        f.write((json.dumps(out,indent=2,allow_nan=False,sort_keys=True)+'\n').encode())
        f.flush()
        os.fsync(f.fileno())
    print(dest.name,g.sha(dest),table)
if __name__=='__main__':main(*sys.argv[1:])
