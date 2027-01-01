"""CPU-only reuse audit. Run from a private mirror of the pinned development sources.
Synthetic answers from the existing deterministic script; no weights or labels.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import os,sys,json
H=Path(__file__).resolve()
A=H.parent
T=A.parent
J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46')
PRIORS={'qwen':'a3c27816faa093e4840592595568d5e4b081cfc318aee37463aec3cdfa523843',
        'mini':'4c653ec958882be8e55ecf5729b888f508908ed61e012fc26da218482c57181f'}
sha=lambda p:sha256(p.read_bytes()).hexdigest()

def main(model):
    assert __debug__ and T.parent==R and T.name.startswith('tok78.') and not (J/'STOP').exists()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
    assert Path.cwd()==R/('fit50/wiki' if model=='qwen' else 'mini50/mini')
    ref=J/'answer57'/(model+'.json')
    assert sha(ref)==PRIORS[model]
    old=json.loads(ref.read_bytes())
    sys.path[:0]=[str(T/'audit66'),str(A)]
    import supplement_budget as budget,reuse78 as check
    w=budget.one_wave
    b=w.b
    assert Path(b.__file__).resolve()==T/'answer57/bound.py' and b.source_hash()==old['source']
    from execute53 import assignments,INPUT
    from check_native53 import Simulated
    from transformers import AutoTokenizer
    profile=old['profiles']['base']
    assert profile['mode']==profile['run']=='base'
    assert sha(Path('runtime.sha256'))==profile['runtime_sha256']
    snap=b.identity54.snapshot(model)
    tok=AutoTokenizer.from_pretrained(snap,local_files_only=True,trust_remote_code=False)
    assert b.identity54.tokenizer_identity(tok,snap)==profile['tokenizer']
    api=b.api_for(Path.cwd())
    items,_=assignments(api)
    views={}
    for i,item in enumerate(items[:8]):
        a=item.policy_input()
        views[i]=dict(id=a.id,question=a.question,evidence=list(a.evidence))
    digest=b.digest
    pack=b.design.design([dict(question=i,cluster=i) for i in views],salt=digest('CPU rehearsal only'),
                         seeds=[2],ordinals=[0],readers_per_wave=4)
    assert INPUT==old['split'] and pack['commitment_sha256']==old['design']
    fixture=dict(profile,simulation='Rule output. Never an active model.')
    sheet,index=b.sheet(fixture,pack,views,design_pin=pack['commitment_sha256'],seed=2,
                        activation_pin=digest('No activation, rehearsal only.'),split_pin=INPUT)
    policy=digest(sheet)
    assert policy==old['simulated']['base']['policy']
    def engine():return Simulated(tok,fixture['tokenizer']['stops'],'base')
    result=dict(model=model,prior=PRIORS[model],script=sha(H),validator=check.source(),
                supplement=w.source(),budget=sha(Path(budget.__file__)),simulation=True,model_calls=0,
                scope='Native tokenizer and deterministic scripted development responses. No inference.',
                protocols={})
    for p,blocks in index.items():
        ledger=Counter()
        baseline=Counter()
        trace=[]
        for i,plan in enumerate(blocks):
            view=views[plan[0]['question']]
            args=api,tok,sheet,policy,fixture,view,plan,p,i
            rows,blob,bill=b._block(*args,engine=engine())
            pin=digest(blob)
            assert b._block(*args,old=blob,seal=pin)==(rows,blob,bill)
            baseline.update(bill['observed'])
            baseline.update(assigned=len(rows),posted=sum(bill['posted']),upper=bill['upper']['calls'],
                            static_reused=bill['static_reused'])
            trace.append([rows,[[z['action'],z['text'],z['seed']] for g in blob['calls']['groups'] for z in g]])
            ext=api,tok,view,plan,p,rows,blob
            extra=w._block(*ext,engine=engine())
            epin=digest(extra)
            assert w._block(*ext,saved=extra,seal=epin)==extra
            options=dict(base_seal=pin,extra_seal=epin)
            inc=budget.audit(plan,rows,blob,extra,**options)
            summary=check.audit(plan,rows,blob,extra,**options)
            assert summary['supplement_calls']==inc['new']
            assert summary['base_calls']==bill['observed']['calls']
            for k in check.TOKENS:assert summary[k]==bill['observed'][k]+inc[k]
            ledger.update(summary)
        expected=old['simulated']['base']['protocols'][p]
        assert dict(baseline)==expected['counts'] and digest(trace)==expected['trace']
        result['protocols'][p]=dict(base_trace=expected['trace'],counts=dict(ledger))
    assert not (J/'STOP').exists() and sha(ref)==PRIORS[model]
    return result

if __name__=='__main__':print(json.dumps(main(sys.argv[1]),allow_nan=False,sort_keys=True))
