"""Synthetic restart via PEFT and torch on CPU. No base weights or examples.
Run two separate processes: native81.py save DIR then native81.py resume DIR.
DIR is new private scratch space, with the pinned config available offline.
"""
from pathlib import Path
from hashlib import sha256
import json,os,sys
from importlib.util import spec_from_file_location,module_from_spec
ME=Path(__file__).resolve()
H='fde7b03a374f05d39f5b7abf9b43f418c05082c14270d0cd594b95d9d2eafc62'
CFG='59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180'
ROOT=Path('/dev/shm/arr_swarm_extend46')
REV='42433e90dad95123ab87729fd7011e7110629556'
STATIC=Path('/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots')/REV/'config.json'
REFERENCE={
    'code/swarm/clean_train.py':'2a7c21af1ca4a8984022590ddf6d6aeee59f9d9b9dab2ffbc3d8bf962cc8fb8b',
    'code/swarm/ours_a12.py':'6c48edae8e0702755a31fe5becc15052789e14c26fe647af9f1b99d1596137a7',
    'cal47/preflight.py':'5bb7c68515312f02df2e22080e7c580c600b4b5f682c40c5442b0fdf0b0c1830'}
def pin(f):
    h=sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1048576),b''):h.update(b)
    return h.hexdigest()
def shape(name):
    mod=name.split('.')[-4]
    d={'q_proj':(2048,2048),'k_proj':(2048,256),'v_proj':(2048,256),'o_proj':(2048,2048),
       'gate_proj':(2048,6144),'up_proj':(2048,6144),'down_proj':(6144,2048)}
    w,b=d[mod]
    return (16,w) if '.lora_A.' in name else (b,16)
def scalar(i,t):
    return (((i+1)*13+t*7)%997+1)/1024 * (-1 if (i+t)%3==0 else 1)

def execute(mode,d):
    assert __debug__ and mode in ('save','resume') and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert os.environ['HF_HUB_OFFLINE']==os.environ['TRANSFORMERS_OFFLINE']=='1'
    assert d.resolve()==d and d.parent.parent==ROOT and d.name=='scratch' and d.parent.name.startswith('native81.')
    assert d.is_dir() and not d.stat().st_mode&0o077 and not d.parent.stat().st_mode&0o077
    assert Path.cwd()==ROOT/'mini50/mini' and all(pin(Path(k))==h for k,h in REFERENCE.items())
    assert pin(STATIC)==CFG and pin(ME.with_name('mini81.py'))==H
    spec=spec_from_file_location('mini81',ME.with_name('mini81.py'))
    m=module_from_spec(spec);spec.loader.exec_module(m)
    assert m.REVISION==REV
    raw=json.loads(STATIC.read_bytes())
    assert [raw[k] for k in ['model_type','num_hidden_layers','hidden_size','intermediate_size',
                             'num_attention_heads','num_key_value_heads','head_dim']]==['llama',42,2048,6144,16,2,128]
    import torch,peft,transformers,safetensors
    from safetensors.torch import load_file
    from transformers import LlamaConfig,AutoModelForCausalLM
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1819)
    cfg=LlamaConfig.from_dict(raw)
    with torch.device('meta'):
        base=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32,attn_implementation='sdpa')
        peft_cfg=peft.LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,bias='none',target_modules=list(m.MODULES),
                                task_type=peft.TaskType.CAUSAL_LM)
        model=peft.get_peft_model(base,peft_cfg).train()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert set(n for n,p in named)==set(m.layout()) and len(named)==588
    for i,(n,p) in enumerate(named):
        assert p.is_meta and tuple(p.shape)==shape(n)
        holder=model.get_submodule(n.rsplit('.',1)[0])
        holder.weight=torch.nn.Parameter(torch.full(p.shape,0. if mode=='resume' else (i+1)/65536,dtype=torch.float32,device='cpu'))
    assert all((p.device.type=='cpu')==p.requires_grad for p in model.parameters())
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params=[p for _,p in named]
    opt=torch.optim.AdamW(params,lr=2e-5)
    def step(t):
        opt.zero_grad(set_to_none=True)
        for i,p in enumerate(params):p.grad=torch.full_like(p,scalar(i,t))
        opt.step()
        opt.zero_grad(set_to_none=True)
    def rng():
        return sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    meta=dict(script=pin(ME),probe=H,config=CFG,reference=REFERENCE,synthetic=True,base='meta',
              input='per-tensor constant dense gradients',actual_model_forward_calls=0,
              torch=str(torch.__version__),peft=peft.__version__,transformers=transformers.__version__,
              safetensors=safetensors.__version__,cpu_threads=torch.get_num_threads(),device='cpu')
    cp=d/'checkpoint'
    names=['adapter_config.json','adapter_model.safetensors','optimizer.pt']
    record=d/'before.json'
    def binds():
        return dict(protocol=m.digest(meta),checkpoint=m.digest({n:pin(cp/n) for n in names}),
                    next_inputs=m.digest([(n,list(p.shape),scalar(i,9)) for i,(n,p) in enumerate(named)]),
                    next_rng=rng())
    if mode=='save':
        assert not list(d.iterdir())
        for t in range(1,9):step(t)
        saved=m.observe(model,opt)
        cp.mkdir(mode=0o700)
        model.save_pretrained(cp,safe_serialization=True,save_embedding_layers=False)
        torch.save(opt.state_dict(),cp/'optimizer.pt')
        assert set(p.name for p in cp.iterdir())<=set(names)|{'README.md'}
        assert m.observe(model,opt)==saved
        torch.manual_seed(9108)
        expected=binds()
        step(9)
        normal=m.observe(model,opt)
        assert saved['step']==8 and normal['step']==9
        with record.open('xb') as f:
            f.write(json.dumps(dict(meta=meta,saved=saved,expected=expected,normal=normal),sort_keys=True).encode())
        return
    before=json.loads(record.read_bytes())
    assert before['meta']==meta
    torch.manual_seed(9108)
    assert before['expected']==binds()
    state=load_file(cp/'adapter_model.safetensors',device='cpu')
    assert len(state)==588
    peft.set_peft_model_state_dict(model,state)
    opt.load_state_dict(torch.load(cp/'optimizer.pt',map_location='cpu',weights_only=True))
    torch.manual_seed(9108)
    observed=binds()
    restored=m.observe(model,opt)
    assert restored==before['saved']
    step(9)
    continued=m.observe(model,opt)
    result=m.compare(before['saved'],restored,before['normal'],continued,expected=before['expected'],observed=observed)
    assert result['step_before']==8 and result['step_after']==9
    # Check a wrong mapping of two identically shaped Adam slots without writing a second checkpoint.
    p,q=params[0],next(q for q in params[1:] if q.shape==params[0].shape)
    opt.state[p],opt.state[q]=opt.state[q],opt.state[p]
    broken=m.observe(model,opt)
    assert broken['slots']!=continued['slots'] and broken['weights']==continued['weights']
    try:m.compare(before['saved'],restored,before['normal'],broken,expected=before['expected'],observed=observed)
    except ValueError:pass
    else:raise AssertionError('swapped Adam moments accepted')
    return dict(metadata=meta,synthetic_only=True,qualification=False,probe=result,
                pins=observed,uninterrupted=before['normal'],continued=continued,saved=before['saved'],
                restored=restored,swapped_rejected=True,log=pin(record),
                checkpoint_bytes={n:(cp/n).stat().st_size for n in names})
if __name__=='__main__':
    data=execute(sys.argv[1],Path(sys.argv[2]))
    if data is not None:print(json.dumps(data,allow_nan=False,sort_keys=True))
