"""Offline A13 and Qwen tokenizer rehearsal. No labels, model forward or learned adapter."""
from collections import Counter
from hashlib import sha256
from types import SimpleNamespace
from pathlib import Path
import os,sys,json,inspect
HERE=Path(__file__).resolve()
D=HERE.parent
sys.path.insert(0,str(D))
def h(p):return sha256(p.read_bytes()).hexdigest()
assert __debug__
assert h(D/'common88.py')=='2c242ce64b18c4d03a6b2858cbb4f18dcaf83e356953ddacb51275fe9073d312'
assert h(D/'scripted88.py')=='03a66f00cdbb2a0c2edf1d37ba4910d0b7bdd35fabeb77b2b5be4c37863846db'
import common88 as r
from scripted88 import Scripted,VIEWS
from common88 import digest,c
RT='8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'
REV='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
TOK='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
OMIT={'all':[],'without_even':list(range(0,16,2)),'without_odd':list(range(1,16,2))}
def authority(engine):
    assert type(engine) is Fixture and engine.lora is None
    return digest(['synthetic readout only',TOK,REV])
class Fixture:
    def __init__(self,tok,stops,arm):
        self.stops=stops
        self.lora=SimpleNamespace(lora_name=arm,lora_int_id=1) if arm is not None else None
        self.tok=tok
        self.script=Scripted(omit=OMIT.get(arm,[]))
    def generate(self,queries,temperature):
        assert temperature==.7
        items=[]
        for q in queries:
            assert q.problem not in q.text
            text=self.script.predict(q)
            inp=r.engine53.render(self.tok,q)
            out=self.tok.encode(text,add_special_tokens=False)+[self.stops[0]]
            assert len(out)<=q.cap
            items.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,cap=q.cap,
                adapter=self.lora is not None and q.adapter,thinking=False,temperature=.7,prompt_ids=inp,
                completion_ids=out,prompt_tokens=len(inp),completion_tokens=len(out),cached_prompt_tokens=0,
                text=text,finish='stop',start=0.,end=1.,sequence_start=0.,sequence_end=1.,wall_seconds=1.))
        return items

def panel(api,tok,stops,v,p,k):
    caps=(64,32)
    arms={a:digest(['rule reader fixture',a,b]) for a,b in OMIT.items()}
    eng=Fixture(tok,stops,None)
    answerer=authority(eng)
    approved=digest(r.design(v,p,0,k,arms,'reader',caps,stops,answerer))
    records={}
    for a,profile in arms.items():
        plan=c.commitment(v,p,0,k,'reader',caps,stops,profile)
        records[a]=c.run(api,api.check_card,tok,stops,v,p,0,k,'reader',caps,profile,plan,
                          engine=Fixture(tok,stops,a))
    seals={a:digest(z) for a,z in records.items()}
    args=api,api.check_card,tok,stops,v,p,0,k,arms,'reader',caps,answerer,approved,records,seals
    got=r.run(*args,engine=eng,attest=authority)
    replay=r.run(*args,saved=json.loads(json.dumps(got)),seal=digest(got))
    assert got==replay and not any(t['different_generation'] for t in got['noise'].values())
    counts=Counter(panels=1,searches=len(arms),fresh=got['fresh']['calls'],search_calls=got['native']['calls'],
            search_tokens=got['native']['total_tokens'],fresh_tokens=got['fresh']['total_tokens'],
            exact_empty=int(got['proof']['audit']['empty']))
    for row in records.values():
        t=row['report']
        counts.update(accepted=t['accepted'],overflow=t['overflow'],proposals=t['proposals'],rejected=t['rejected'])
    for pair in got['pairs']:
        counts.update(pairs=1)
        for kind,t in pair['checks'].items():
            assert not (t['same_input'] and t['different_generation'])
            counts[kind+'_changed']+=int(not t['same_input'])
    return counts

def main():
    w=Path.cwd()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
    assert w==Path('/dev/shm/arr_swarm_extend46/fit50/musique') and h(w/'runtime.sha256')==RT
    import swarm.ours_a13_relay as a13
    from swarm.ours_v4 import check_card
    from swarm.tasks import TaskInput
    from swarm import runtime
    from swarm.ours_a13 import QWEN
    from transformers import AutoTokenizer
    for obj,name in [(a13,'ours_a13_relay'),(TaskInput,'tasks'),(check_card,'ours_v4')]:
        assert Path(inspect.getfile(obj)).resolve()==w/f'code/swarm/{name}.py'
    api=SimpleNamespace(**{**vars(a13),'TaskInput':TaskInput,'check_card':check_card})
    root=Path(runtime.snapshot(QWEN))
    assert root.name==REV and h(root/'tokenizer.json')==TOK
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    stops=r.engine53.native_stops(root,tok)
    result=dict(synthetic=True,model_calls=0,tokenizer=TOK,revision=REV,source=h(HERE),runtime=RT,
                controls=r.source(),cases=len(VIEWS),schedules={})
    for protocol in ('fixed','natural'):
        table={}
        for k in (0,1,2,4):
            counts=Counter()
            for v in VIEWS:
                assert not Path('/workspace/arr_swarm/rounds/extend46/STOP').exists()
                counts.update(panel(api,tok,stops,v,protocol,k))
            assert counts['fresh']==len(VIEWS)*len(OMIT)*len(r.KINDS)
            table[k]=counts
        result['schedules'][protocol]=table
    return result
if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,allow_nan=False))
