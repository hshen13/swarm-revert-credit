"""Numerical checks for a future queued GPU pilot. No launcher, data or label access.

Collect prescribed suffix log probabilities through one NEXT-token request
per target token. The earlier prompt_logprobs path is deliberately unused.
The sampled token is never fed back. Measure caches and retain every suffix,
including the final native stop. No quality inference is made by this probe.
"""
from collections import Counter
from pathlib import Path
from time import monotonic
import sys,math
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'relay54'))
import synth,activation,identity54 as ident
from activation import check,digest

MANIFEST="1008b626054d619f34870a3e5a77a0753d3ae46ef03ff10ab82add2fa6df307b"
POLICY="ef620912c2619f923ca812a436efdd805b37189e0aba336ec38e442e580664bd"

def prepared(rows,expected):
    m=synth.manifest(rows)
    activation.validate_manifest(m,expected)
    check(digest(activation.policy())==POLICY,"qualification settings changed")
    return m

def flags(label,rows):
    # Independently determine the submitted mask from actual slot assignments.
    route=label.removesuffix('_repeat')
    check(route in ('off','on','mix','inverse','readers'),"unregistered route")
    result=[]
    for row in rows:
        slot=row['slot']
        source=slot in row['source_slots']
        eligible=slot is not None
        result.append(bool(route=='on' or (eligible and (
             route=='readers' or (route=='mix' and source) or (route=='inverse' and not source)))))
    return result

def stream(engine,Request,rows,manifest,label):
    enabled=flags(label,rows)
    check(engine.reset_cache(),"cache reset failed")
    check(engine.lora is not None,"expected a loaded serving handle, even for the off mask")
    stats=Counter()
    data=[dict(x,adapter=None,logp=[]) for x in manifest]
    start=monotonic()
    # Identical group structure for all ten vLLM conditions.
    for t in range(max(x['completion_tokens'] for x in rows)):
        pending=[i for i,x in enumerate(rows) if t<x['completion_tokens']]
        requests=[]
        for i in pending:
            x=rows[i]
            ids=x['prompt_ids']+x['completion_ids'][:t]
            token=x['completion_ids'][t]
            requests.append(Request(x['problem'],x['episode'],x['action'],'',x['seed'],1,
                                    temperature=1.,adapter=enabled[i],input_ids=ids,
                                    logprob_token_ids=(token,)))
        replies=engine.generate(requests,temperature=1.)
        for i,q,r in zip(pending,requests,replies,strict=True):
            x=rows[i]
            check(r['adapter'] is q.adapter and q.adapter is enabled[i],"effective adapter flag mismatch")
            if t:check(data[i]['adapter'] is r['adapter'],"adapter changed during suffix")
            data[i]['adapter']=r['adapter']
            check(q.prompt_score_tokens==0 and q.logprobs is None and r['temperature']==1. and r['cap']==1,
                  "wrong scoring mode")
            check((r['problem'],r['episode'],r['action'],r['seed'])==(x['problem'],x['episode'],x['action'],x['seed']),
                  "request identity mismatch")
            check(r['prompt_ids']==x['prompt_ids']+x['completion_ids'][:t] and
                  r['prompt_tokens']==len(r['prompt_ids']) and len(r['completion_ids'])==r['completion_tokens']==1,
                  "wrong prefix or length")
            target=x['completion_ids'][t]
            check(q.logprob_token_ids==(target,) and len(r['token_logprobs'])==1,"wrong target")
            lp=r['token_logprobs'][0][target]
            check(math.isfinite(lp) and lp<=0,"bad log probability")
            data[i]['logp'].append(lp)
            cached=r['cached_prompt_tokens']
            check(type(cached) is int and 0<=cached<=r['prompt_tokens'],"invalid cache accounting")
            stats.update(requests=1,cached=cached,prompt=r['prompt_tokens'],decoded=1,
                         adapted=int(r['adapter']),initial_cached=cached if not t else 0)
        stats.update(waves=1)
    check(stats['requests']==sum(x['completion_tokens'] for x in manifest),"incomplete probe")
    return data,dict(stats,elapsed_wall_seconds=monotonic()-start)

def hf_reference(policy,source,rows,m):
    """Torch and PEFT are imported only from the locked GPU environment."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from swarm.policy import completion_logprobs
    reference=load_file(source/ident.WEIGHT,device='cpu')
    actual=get_peft_model_state_dict(policy)
    check(len(reference)==256 and actual.keys()==reference.keys(),"wrong adapter inventory")
    check(all(torch.equal(reference[k],v.detach().cpu()) for k,v in actual.items()),"HF weights differ")
    model=policy.eval()
    layers=[layer for layer in model.modules() if hasattr(layer,'lora_A') and hasattr(layer,'lora_B')]
    check(len(layers)==128,"unexpected LoRA layer count")
    def score():
        result=[]
        for x,identity in zip(rows,m,strict=True):
            active={not z.disable_adapters for z in layers}
            check(len(active)==1 and not model.training,"partially disabled or training model")
            values=completion_logprobs(model,x['prompt_ids'],x['completion_ids'],temperature=1.).tolist()
            result.append(dict(identity,adapter=next(iter(active)),logp=values))
        return result
    with torch.inference_mode():
        with model.disable_adapter():
            off=score()
        on=score()
    return dict(hf_off=off,hf_on=on)

def measure(policy,engine,rows,*,binding,identity,record):
    """Require authenticated binding, a journal callback and one live adapter.

    The caller builds the engine using the pinned stack and the A42 diagnostic
    worker extension. record(label, artifact) must use exclusive new paths in
    a private location. An exception, fail or inconclusive result bars release.
    """
    from swarm.engine import Request
    from swarm.tasks import TaskInput
    from types import SimpleNamespace
    check(identity['mode']=='reader' and identity['model']=='qwen' and identity['dataset']=='wiki',
          'unqualified policy')
    check(ident.bind(engine,**binding)==identity,'binding changed before collection')
    import swarm.ours_a13_relay as a13
    api=SimpleNamespace(**{**vars(a13),'TaskInput':TaskInput})
    m=prepared(rows,MANIFEST)
    check(rows==synth.build(api,engine.tokenizer,engine.stops,identity['caps']),"drifted synthetic probes")
    source=ident.source(binding['root'],binding['receipts'],binding['run'],
                        receipt_sha256=identity['adapter']['receipt_sha256'])
    start=monotonic()
    runs=hf_reference(policy,source,rows,m)
    hf_elapsed=monotonic()-start
    record('hf',dict(runs=runs,wall_seconds=hf_elapsed,identity=identity))
    for name in activation.RUNS[2:]:
        data,budget=stream(engine,Request,rows,m,name)
        slots=None
        if any(x['adapter'] for x in data):
            slots,=engine.llm.collective_rpc('a42_adapter_slots',args=(engine.lora.lora_int_id,))
        record(name,dict(rows=data,budget=budget,slots=slots))
        if slots is not None:
            check(slots['adapter_in_slot'] and slots['nonzero_modules']>0,"adapter absent from worker")
        runs[name]=data
    check(ident.bind(engine,**binding)==identity and prepared(rows,MANIFEST)==m,'identity or requests changed')
    result=activation.audit(m,runs,manifest_sha256=MANIFEST)
    record('result',result)
    check(result['status']=='pass' and result['passed'],'numerical qualification failed or inconclusive')
    return result
