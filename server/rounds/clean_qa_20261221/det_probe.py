"""Test replay stability on fixed training actions without changing the main experiment."""
import gzip, json, hashlib, os, sys, contextlib
from pathlib import Path
from swarm.runtime import guarded
from swarm import clean_train as c
from swarm.training import token_advantages, ppo_loss

def digest(objects):
    h=hashlib.sha256()
    for name,t in objects:
        h.update(name.encode())
        if t is None:
            h.update(b'absent')
        else:
            import torch
            h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def resolve(d,name):
    p=d/name
    data=p.read_bytes() if p.exists() else gzip.decompress(Path(str(p)+'.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest()==json.loads((d/'summary.json').read_bytes())['files'][name]
    return json.loads(data)
def inputs():
    d=Path("results/clean_train/S-s1/update_1")
    rows=resolve(d,"rollout.json")["rows"]
    weights=resolve(d,"advantages.json")["outputs"]
    calls={c.a24.call_key(call):call for row in rows for call in c.a19.stage_d.all_calls(row)}
    actions=[(calls[c.a24.call_key(w)],tuple(w["advantage"]) if isinstance(w["advantage"],list) else w["advantage"]) for w in weights]
    _,shards=c.a24.partition(rows,actions)
    batch=[(call,w) for call,w in shards[0][1] if call["completion_ids"] and (any(w) if isinstance(w,tuple) else w)]
    return list(c.a12.training_replay_batches(c.BASE,batch))
def pass_through(trainer,batches,strict):
    import torch
    torch.use_deterministic_algorithms(strict)
    model,optim,params,pad=trainer
    optim.zero_grad(set_to_none=True)
    scores=[]
    for group in batches:
        with torch.no_grad(): old,oldmask=c.a12.replay(model,group,pad,"right")
        logp,mask=c.a12.replay(model,group,pad,"right")
        assert torch.equal(mask,oldmask)
        adv=token_advantages(logp,mask,group)
        loss=ppo_loss(logp[mask],old[mask],adv).sum()/64
        loss.backward()
        scores.append((float(loss.detach()),digest([("old",old[mask]),("logp",logp[mask])])))
    gs={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
    value=float(torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
    return dict(norm=value,forward=scores,backward=digest(gs.items())),gs
def run(trainer,batches,mode):
    import torch
    context=torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH) if mode=="math" else contextlib.nullcontext()
    with context:
        x,a=pass_through(trainer,batches,mode!='default')
        y,b=pass_through(trainer,batches,mode!='default')
    diff=[k for k in a if not torch.equal(a[k],b[k])]
    return dict(first=x,second=y,different_tensors=len(diff),first_difference=diff[:2],
                max_abs_diff=max([float((a[k]-b[k]).abs().max()) for k in diff]+[0.0]))
def check_restore(trainer,path):
    import torch
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict
    m,opt,params,_=trainer
    state=load_file(path/"adapter_model.safetensors")
    weights=get_peft_model_state_dict(m)
    assert len(state)==len(weights)==len(params)==256 and all(torch.equal(t,weights[k].cpu()) for k,t in state.items())
    expected=torch.load(path/"optimizer.pt",map_location="cpu",weights_only=True)
    actual=opt.state_dict()
    assert expected["param_groups"]==actual["param_groups"]
    assert len(actual['state'])==256 and actual['state'].keys()==expected['state'].keys()
    for i,st in expected["state"].items():
        assert st.keys()==actual["state"][i].keys() and st["step"].item()==16
        assert all(torch.equal(t,actual["state"][i][key].cpu()) for key,t in st.items())
    return {"adapter_tensors":len(weights),"optimizer_parameters":len(actual["state"]),"loaded_steps":16}
def main():
    import torch
    torch.backends.cudnn.benchmark=False
    rows=inputs()
    chosen=rows[:3]
    which=sys.argv[1]
    path=Path("restart/adapters/clean_train/S-s1/update_2") if which.startswith("restore") else None
    trainer=c.a19.load_trainer(c.BASE,path)
    model=trainer[0]
    result={"branch":which,"pytorch":torch.__version__,"seed":torch.initial_seed(),
            "lora":digest((n,v) for n,v in model.named_parameters() if v.requires_grad),
            "groups":len(chosen),"actions":sum(map(len,chosen))}
    if path: result["restore"]=check_restore(trainer,path)
    print(json.dumps(result),flush=True)
    for mode in (["default","strict","math"] if not path else ["strict"]):
        try:
            result[mode]=run(trainer,chosen,mode)
        except RuntimeError as ex:
            if "determin" not in str(ex).lower():raise
            result[mode]={"error":str(ex)}
        print(mode,json.dumps(result[mode]),flush=True)
    target=Path("results/determinism")/(which+".json")
    with target.open("x") as f:json.dump(result,f,sort_keys=True,indent=2)
if __name__=="__main__":guarded(main)
