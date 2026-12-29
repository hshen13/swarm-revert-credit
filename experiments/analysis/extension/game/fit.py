"""One isolated training run followed by an unscored decision table."""
import gzip, sys, time, shutil
from core import *
from swarm.runtime import guarded

def signature(net):
    h=hashlib.sha256()
    import torch
    for name,p in net.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def store_adapter(policy,name):
    # For long generation, save vLLM naming directly without another disk copy.
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    from safetensors import safe_open
    state=get_peft_model_state_dict(policy.net,save_embedding_layers=False)
    prefix="base_model.model.model.layers."
    assert len(state)==256 and all(k.startswith(prefix) for k in state)
    dest=Path('adapters')/name
    tmp=dest.parent/(name+'.writing')
    tmp.mkdir(parents=True,exist_ok=True)
    policy.net.peft_config['default'].save_pretrained(str(tmp))
    out={'base_model.model.model.language_model.layers.'+k[len(prefix):]:v.detach().cpu().contiguous() for k,v in state.items()}
    save_file(out,str(tmp/'adapter_model.safetensors'),metadata={'format':'pt'})
    with safe_open(tmp/'adapter_model.safetensors',framework='pt',device='cpu') as f:
        assert set(f.keys())==set(out)
        for k,x in out.items():
            assert (x==f.get_tensor(k)).all()
    assert not dest.exists()
    tmp.rename(dest)
    return {p.name:hashof(p.read_bytes()) for p in dest.iterdir()}
def main():
    import torch
    from model import Policy
    name=sys.argv[1]
    base=name=='base'
    if not base:
        arm,num=name.rsplit('-s',1)
        seed=int(num)
        assert seed in SEEDS and arm in ARMS
    path=Path('results')/(name+'.json')
    if path.exists(): raise ValueError('sealed run')
    pol=Policy()
    started=time.monotonic()
    initial=signature(pol.net)
    stats=[]
    if not base:
        order=task.generate('train')
        assert len(order)==256
        random.Random(202612269).shuffle(order)
        optimizer=torch.optim.AdamW(pol.params,lr=2e-5,weight_decay=0.)
        for j in range(16):
            start=time.monotonic()
            batch,records=collect(pol,order[j*16:(j+1)*16],arm,seed,j+1)
            steps=[]
            for epoch in range(2):
                for h in (0,8):
                    steps.append(pol.optimize([v for v in batch if h<=v[0]<h+8],optimizer))
            elapsed=time.monotonic()-start
            stats.append(dict(step=j+1,records=records,optimization=steps,elapsed=elapsed))
            print(name,'update',j+1,'steps',len(steps),'seconds',round(elapsed,2),
                  'peak',torch.cuda.max_memory_allocated(),flush=True)
        assert len(stats)==16 and sum(len(x['optimization']) for x in stats)==64
    final=signature(pol.net)
    if base: assert initial==final
    if name.startswith('solo-') and not os.environ.get('COOP_STORE_ALL'):
        export=store_adapter(pol,name)
    elif not base and os.environ.get('COOP_STORE_ALL'):
        export=store_adapter(pol,name)
    else: export={}
    # Generate predictions after the final optimizer step. No checkpoint selection.
    train_time=time.monotonic()-started
    train_cost=len(pol.cost)
    rows=decisions(pol,task.generate('test'))
    assert len(rows)==256 and len(set((r['block'],r['request']) for r in rows))==256
    trace=Path('results/traces')/(name+'.json.gz')
    trace.parent.mkdir(parents=True,exist_ok=True)
    data=pack(dict(stats=stats,cost=pol.cost,train_cost_batches=train_cost))
    temp=trace.with_suffix('.tmp')
    temp.write_bytes(gzip.compress(data,compresslevel=6,mtime=0))
    assert gzip.decompress(temp.read_bytes())==data
    temp.replace(trace)
    result=dict(name=name,initial=initial,final=final,adapter=export,trace_sha=hashof(trace.read_bytes()),
                stack=pol.stack,seconds_training=train_time,seconds_total=time.monotonic()-started,
                load=pol.load,steps=0 if base else 64,rows=rows,peak=torch.cuda.max_memory_allocated(),
                plan=hashof(Path('freeze.sha256').read_bytes()))
    print(name,'committed',commit(path,result),flush=True)
if __name__=='__main__': guarded(main)
