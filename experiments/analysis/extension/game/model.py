"""One-token policy shared between rollout, PPO and controlled readout."""
from functools import lru_cache
import math, time
from pathlib import Path
from core import *
from swarm.runtime import MODEL_CATALOG, prompt_ids, snapshot, SEED
KEY="qwen35_9b"
REV="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
assert MODEL_CATALOG[KEY]['revision']==REV
def check_shape(keys,probs):
    assert len(keys)==len(probs)
    for (_,legal),p in zip(keys,probs):
        assert len(p)==4 and abs(sum(p)-1)<1e-5 and min(p)>=0
        assert not any(v for i,v in enumerate(p) if i not in legal)
class Policy:
    def __init__(self):
        import torch, transformers, peft
        from swarm.policy import load_policy
        started=time.monotonic()
        self.stack=dict(revision=REV,torch=str(torch.__version__),transformers=transformers.__version__,
                        peft=peft.__version__,precision='bf16',mask='allowed letter',device=torch.cuda.get_device_name(0))
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True)
        self.tok=transformers.AutoTokenizer.from_pretrained(snapshot(KEY),local_files_only=True)
        letters=[self.tok.encode(c,add_special_tokens=False) for c in "ABCD"]
        assert all(len(t)==1 for t in letters) and len({t[0] for t in letters})==4
        self.alphabet=[t[0] for t in letters]
        self.net=load_policy(KEY,'cuda')
        self.net.eval()
        self.params=[p for p in self.net.parameters() if p.requires_grad]
        assert self.params and all('lora_' in k for k,p in self.net.named_parameters() if p.requires_grad)
        self.load=time.monotonic()-started
        self.cost=[]
    @lru_cache(maxsize=30000)
    def ids(self,text):
        return prompt_ids(self.tok,text,thinking=False)
    def logp(self,keys):
        import torch
        lens=[len(self.ids(k[0])) for k in keys]
        w=max(lens)
        ids=torch.tensor([self.ids(k[0])+[self.tok.pad_token_id]*(w-n) for k,n in zip(keys,lens)],device='cuda')
        assert w<=1024
        ends=torch.tensor(lens,device='cuda')-1
        row=torch.arange(len(keys),device='cuda')
        hook=self.net.get_output_embeddings().register_forward_pre_hook(
             lambda module,args:(args[0][row,ends][:,None,:],))
        try:
            logits=self.net(input_ids=ids,use_cache=False,logits_to_keep=0).logits
        finally:
            hook.remove()
        values=logits[:,0,self.alphabet].float()
        mask=torch.tensor([[i not in k[1] for i in range(4)] for k in keys],device='cuda')
        return values.masked_fill(mask,float('-inf')).log_softmax(-1)
    def __call__(self,keys):
        import torch
        out=[]
        self.net.eval()
        with torch.no_grad():
            for i in range(0,len(keys),12):
                batch=keys[i:i+12]
                t=time.monotonic()
                p=self.logp(batch).exp().tolist()
                check_shape(batch,p)
                out.extend(p)
                self.cost.append(dict(n=len(batch),prompt=[len(self.ids(k[0])) for k in batch],
                                      elapsed=time.monotonic()-t,hash=hashof(pack(batch))))
        return out
    def optimize(self,data,optimizer):
        import torch
        self.net.train()
        optimizer.zero_grad(set_to_none=True)
        # Sum advantages for identical (question view, action) at equal old logp.
        # Clipping is nonlinear across signs. Keep the two signs separate.
        buckets=defaultdict(float)
        for _,k,c,w,old in data:
            buckets[k,c,old,w>0]+=w
        keys=list(dict.fromkeys(rec[0] for rec in buckets))
        lossval=0.
        for i in range(0,len(keys),6):
            part=keys[i:i+6]
            logp=self.logp(part)
            losses=[]
            for (k,c,old,_),weight in buckets.items():
                if k in part:
                    ratio=(logp[part.index(k),c]-old).exp()
                    losses.append(-torch.minimum(ratio*weight,ratio.clamp(.8,1.2)*weight))
            loss=torch.stack(losses).sum()/64
            if not torch.isfinite(loss): raise ValueError('non-finite objective')
            loss.backward()
            lossval+=loss.item()
        if not keys:
            for p in self.params: p.grad=torch.zeros_like(p)
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True).item()
        optimizer.step()
        return dict(loss=lossval,norm=norm,keys=len(keys),actions=len(data),
                    prompt_tokens=sum(len(self.ids(k[0])) for k in keys))
    def parity(self):
        import torch
        x=task.generate('check')[0]
        keys=[query(x,'A'),query(x,'B',1),query(x,'C',3),query(x,'D',(2,0)),query(x,'solo')]
        batch=self(keys)
        errors=[]
        with torch.no_grad():
            for (text,valid),ref in zip(keys,batch):
                ids=torch.tensor([self.ids(text)],device='cuda')
                vals=self.net(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1,self.alphabet].float()
                vals[[i for i in range(4) if i not in valid]]=float('-inf')
                errors.append(max(abs(a-b) for a,b in zip(ref,vals.softmax(-1).tolist())))
        print('pad error',errors,flush=True)
        if max(errors)>.06: raise RuntimeError('right-padding parity')
        return errors
