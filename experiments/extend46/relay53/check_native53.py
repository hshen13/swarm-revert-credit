"""Isolated 48-case blind CPU integration. Synthetic responses, never a model inference result."""
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json,os,sys

from execute53 import HERE,run,replay,h,digest,BRANCHES,PROTOCOLS
from engine53 import native_stops,render
sys.path.insert(0,str(HERE.parent/"prompt52"))
from policy import Scripted

class Simulated:
    """Return engine-shaped records with actual chat template and native token IDs."""
    def __init__(self,tokenizer,stops,mode):
        self.tok=tokenizer
        self.lora=None if mode=="base" else SimpleNamespace(lora_int_id=1,lora_name="synthetic")
        self.stops=stops
        self.script=Scripted()
        self.group=0
    def generate(self,qs,temperature):
        assert temperature==.7
        self.group+=1
        out=[]
        for q in qs:
            assert q.problem not in q.text
            txt=self.script.predict(q)
            prompt=render(self.tok,q)
            ids=self.tok.encode(txt,add_special_tokens=False)+[self.stops[0]]
            assert len(ids)<=q.cap
            out.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,cap=q.cap,
                adapter=bool(self.lora and q.adapter),thinking=False,temperature=temperature,
                prompt_ids=prompt,completion_ids=ids,prompt_tokens=len(prompt),completion_tokens=len(ids),
                cached_prompt_tokens=0,text=txt,finish="stop",start=self.group,end=self.group+0.1))
        return out

def profile(api,tok,stops,caps,label,mode,where):
    engine=Simulated(tok,stops,mode)
    common=dict(stack=dict(scripted=True,tokenizer=label),n=48,batch=24)
    args=api,tok,stops,mode,caps
    seal=run(*args,engine,where,**common)
    totals=defaultdict(Counter)
    initial={}
    ids=[]
    first_changes=0
    traces=[]
    for start,protocol,rows,budget in replay(*args,where,seal,**common):
        for arm in BRANCHES:
            totals[protocol].update(budget[arm])
            for r in rows[arm]:
                assert r["em"] is r["f1"] is None
                calls=r["audit52"]["calls"]
                traces.append([protocol,arm,r["problem"],[(x["action"],x["seed"],x["response"]["text"])
                                                          for x in calls]])
                if arm in ("factual","rerun"):
                    index=(arm,r["problem"])
                    pre=[(x["request_sha256"],x["response"]["text"]) for x in calls
                         if x["action"].startswith("wave:1:")]
                    assert len(pre)==16
                    if protocol=="natural":
                        initial[index]=pre
                    else:
                        prev=initial.pop(index)
                        assert [x[0] for x in prev]==[x[0] for x in pre]
                        first_changes+=sum(a!=b for a,b in zip(prev,pre,strict=True))
        if protocol=="natural":ids.extend(r["problem"] for r in rows["factual"])
    assert not initial and first_changes==0 and len(ids)==len(set(ids))==48
    assert set(totals)==set(PROTOCOLS)
    return dict(seal=seal,trace=digest(traces),initial_differences=first_changes,counts=totals)

def main(name):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["HF_HUB_OFFLINE"]=="1"
    from swarm.tasks import TaskInput
    import swarm.ours_a13_relay as original
    from swarm.ours_a13 import QWEN
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    from parity import CODEBOOK
    revision,checksum=CODEBOOK[name]
    path=Path(snapshot(QWEN)) if name=="qwen" else Path("/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots")/revision
    assert path.name==revision and h((path/"tokenizer.json").read_bytes())==checksum
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    stops=native_stops(path,tok)
    api=SimpleNamespace(**{**vars(original),"TaskInput":TaskInput})
    caps=(32,16) if name=="qwen" else (64,32)
    result=dict(scope="First 48 development assignments. Scripted responses. Tokenizer only. No policy results.",
                revision=revision,tokenizer=checksum,stops=stops,caps=caps,script=h(Path(__file__).read_bytes()),
                manifest=h((HERE/"native.sha256").read_bytes()),runtime=h(Path("runtime.sha256").read_bytes()))
    with TemporaryDirectory(prefix="native53-") as t:
        result["simulation"]=profile(api,tok,stops,caps,revision,"base",Path(t)/"pred")
    buf=(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    dest=HERE/(name+".json")
    if dest.exists():assert buf==dest.read_bytes()
    else:
        with dest.open("xb") as stream:stream.write(buf)
    print(name,h(buf),result["simulation"])
if __name__=="__main__":main(sys.argv[1])
