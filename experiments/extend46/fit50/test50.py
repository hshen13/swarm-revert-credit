"""CPU numerical check, then a replay of failed training rollouts with synthetic logits only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json,os,math,sys,importlib.util,copy
import torch
from swarm import teacher48 as teacher, clean_train as train, learning46 as reward
from swarm.runtime import snapshot
from transformers import AutoTokenizer
assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and __debug__
torch.set_num_threads(2)
torch.manual_seed(209)
class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device='cpu'
        self.embed=torch.nn.Embedding(15,10)
        self.head=torch.nn.Linear(10,15)
    def get_output_embeddings(self):
        return self.head
    def forward(self,input_ids,use_cache,logits_to_keep):
        assert not use_cache and not self.training and not torch.is_grad_enabled()
        return SimpleNamespace(logits=self.head(self.embed(input_ids).cumsum(dim=1)))

policy=Toy()
queries=[[dict(prompt_ids=[1,2]+[4]*k,completion_ids=[2,3]+[5]*j,temperature=1.)
          for j in range(1+k%3)] for k in range(13)]
trainer=(policy,None,None,0)
res=teacher.score_board_queries(trainer,None,queries,None)
assert policy.training and not policy.head._forward_pre_hooks
for group,record in zip(queries,res["trainer_calls"],strict=True):
    for c,r in zip(group,record,strict=True):
        prefix=c["prompt_ids"].copy()
        for t,v in zip(c["completion_ids"],r["tokens"],strict=True):
            gold=-torch.nn.functional.cross_entropy(policy.head(policy.embed(torch.tensor(prefix)).sum(dim=0)),
                                                     torch.tensor(t)).item()
            assert abs(gold-v)<1e-5,(gold,v)
            prefix.append(t)
assert all(p.grad is None for p in policy.parameters())
print('pass teacher numerical reference and state restoration',flush=True)
if len(sys.argv)==1:sys.exit(0)
def synthetic(policy,batch,pad):
    n=torch.tensor([len(c['completion_ids']) for c,_ in batch])
    mask=torch.arange(int(n.max()))[None,:]<n[:,None]
    return torch.full(mask.size(),-1.0), mask
teacher.right_padded_replay=synthetic
spec=importlib.util.spec_from_file_location('ver',Path('train/verify_train.py'))
ver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ver)
tasks,fixed=ver.sources()
items=train.training_items(list(tasks))
tok=AutoTokenizer.from_pretrained(snapshot(train.BASE),local_files_only=True)
prompts=ver.PromptCheck(tok)
rows=json.loads(Path(sys.argv[1]).read_bytes())["rows"]
assert len(rows)==64
seen=set()
for arm in sorted(set(ver.ARMS) | {'SHUFFLE','MATCH'}):
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        dest=Path(tmp)
        _,credit=reward.prepare_credit(arm,tok,trainer,rows,items,None,dest,card_only=arm=='F-CS')
        scores=json.loads((dest/'scores.json').read_bytes())
        credit['scores']['path']=f'results/clean_train/{arm}-s1/update_2/scores.json'
        summary=dict(seed_index=1,step=2,credit=credit,files={f:ver.file_sha(dest/f) for f in ('scores.json','advantages.json')})
        _,d=ver.board_credit(arm,rows,tasks,scores,summary,prompts)
        assert d['path']=='trainer_union50'
        print('training fixture, mock likelihoods',arm,d['boards'],flush=True)
        data=scores['scoring']
        seen.add(data['union_sha256'])
        assert len({v['inputs_sha256'] for v in data['union_calls']})==len(data['union_calls'])
        if arm=='F-CS':
            def corrupt(key,sc):
                if key=='physical':sc['union_calls'][0]['tokens'][0]-=.25
                if key=='logical':sc['trainer_calls'][0][0]['tokens'][0]-=.25
                if key=='path':sc['union_index']['P'][0][0]+=1
                if key=='batch':sc['microbatches'][0][0]+=1
                if key=='identity':sc['union_calls'][0]['inputs_sha256']='0'*64
                if key!='physical':
                    sc['union_sha256']=ver.digest([sc['union_calls'],sc['union_index'],sc['microbatches']])
            for key in ('logical','physical','path','batch','identity'):
                wrong=copy.deepcopy(scores)
                corrupt(key,wrong['scoring'])
                try:ver.board_credit(arm,rows,tasks,wrong,summary,prompts)
                except ValueError as ex:print('rejected',key,str(ex)[:90],flush=True)
                else:raise AssertionError("unnoticed change")
assert len(seen)==1
print('same union on all arms',seen.pop(),len(data['union_calls']),flush=True)
