"""Frozen cross-domain inference. Launch in the pinned relay working directory."""
from pathlib import Path
from dataclasses import asdict,replace
from contextlib import contextmanager
import sys,os,shutil,tempfile,json,gzip,time
D=Path(__file__).resolve().parent
OUT=D/'out'
sys.path.insert(0,str(Path.cwd()))
from relay import readout as r
import run_eval as ev
from clean_io import sha,digest,commit,read,lines,checkpoint_digest
from swarm.ours_a13_relay import run_batch
from swarm.ours_v3 import check_answer
from selection import ARMS,views
SETS=('hotpot','wiki')
SOLO=tuple('Solo-s'+str(i) for i in range(1,4))
BASE='base'
def guard():
    assert __debug__ and not (D/'STOP').exists() and shutil.disk_usage(D).free>40400000000
def source(h):
    if h==BASE:return None,None,None
    if h in SOLO:
        s='RLOO-s'+h[-1]
        root=Path.cwd().parent/'solo'
        cfg=read(root/'results/solo_eval/runs'/(s+'-default-8192')/'plan.json')
        p=root/'adapters/solo_train'/s/'update_8'
        expected=cfg['serving_export']
    else:
        root=r.OLD/'results/eval'/h
        assert sha(root/'generated.json')==r.PINS[h][0]
        cfg=read(root/'plan.json')
        p=r.checkpoint(h)
        expected={**cfg['adapter'],'adapter_model.safetensors':r.PINS[h][1]}
    assert checkpoint_digest(p)==cfg['adapter']
    return p,cfg['adapter'],expected
@contextmanager
def route(engine,h):
    from swarm.ours_a12 import select_adapter
    from swarm.ours_a42 import qwen_serving_adapter
    assert engine.lora is None
    if h==BASE:
        assert engine.reset_cache()
        yield
        return
    step=(*r.ARMS,*SOLO).index(h)
    p,saved,expected=source(h)
    with tempfile.TemporaryDirectory(prefix='cross-'+h+'-') as tmp:
        for name in saved:shutil.copyfile(p/name,Path(tmp)/name)
        assert checkpoint_digest(Path(tmp))==saved
        exp=qwen_serving_adapter(Path(tmp))
        assert checkpoint_digest(exp)==expected
        select_adapter(engine,exp,step)
        try:
            assert engine.lora.lora_int_id==step and engine.lora.lora_path==str(exp)
            yield
        finally:select_adapter(engine,None,step)
def items(ds):
    path=D/'inputs'/ds/'items.json'
    assert sha(path)==read(path.parent/'receipt.json')['items_sha256']
    data=read(path)
    assert len(data)==300 and all(set(x)=={'id','question','evidence'} for x in data)
    return [ev.Visible(x['id'],x['question'],tuple(x['evidence'])) for x in data]
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists()
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(gzip.compress(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode(),compresslevel=2,mtime=0))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)
def load(p):
    with gzip.open(p,'rb') as f:return json.load(f)
class Tape:
    def __init__(self,h,engine=None,records=None,tokenizer=None):
        self.h,self.engine,self.tok=h,engine,tokenizer
        self.records=[] if records is None else records
        self.at=0
    def generate(self,requests):
        if self.engine is not None:
            calls=self.engine.generate(requests)
            for q,c in zip(requests,calls,strict=True):
                assert c['episode']==q.episode
                self.records.append(dict(ev.serial_metadata(c),request=digest(asdict(q)),text=c['text'],completion_ids=c['completion_ids']))
        out=[]
        for q in requests:
            c=self.records[self.at];self.at+=1
            assert c['request']==digest(asdict(q))
            assert all(c[k]==getattr(q,k) for k in ('problem','action','seed','cap','thinking'))
            assert c['adapter']==(self.h!=BASE) and not q.thinking and c['temperature']==(.7 if q.temperature is None else q.temperature)
            assert self.h==BASE or q.adapter
            ids=c['completion_ids']
            assert 0<len(ids)==c['completion_tokens']<=q.cap and digest(ids)==c['completion_sha256']
            assert c['finish'] in ('length','stop') and 0<=c['cached_prompt_tokens']<=c['prompt_tokens']<=40960-q.cap
            if self.tok:
                from swarm.runtime import prompt_ids
                tok,stops=self.tok
                prompt=list(prompt_ids(tok,q.text,False,system=q.system))
                assert len(prompt)==c['prompt_tokens'] and digest(prompt)==c['prompt_sha256']
                assert tok.decode(ids[:-1] if ids[-1] in stops else ids,skip_special_tokens=False)==c['text']
            out.append(dict(c,start=0,end=0,sequence_start=0,sequence_end=0,episode=q.episode))
        return out
def project(tape,part):
    rows=run_batch(tape,[(q,0,dict(triggered_relay=True,initial_board=(),score_outcome=False,train_answerer=tape.h!=BASE)) for q in part],16)
    results=[]
    for item,row in zip(part,rows,strict=True):
        deal=ev.first_deal(item)
        assert row['problem']==item.id and row['em'] is None and row['f1'] is None
        assert row['episode']==f'I8:A1:16:{item.id}:0'
        waves=row['waves']
        assert not waves[0]['board_before'] and len(waves[0]['readers'])==16
        for w in waves:
            assert all(c['paragraph'] in deal[c['reader']] for c in w['board'])
        def slate(w):return [{k:c[k] for k in ('key','value','sentence')} for c in w['board']]
        cs=[c for c in tape.records if c['problem']==item.id]
        assert check_answer(cs[-1]['text'])==row['answer'] and 'answerer' in cs[-1]['action']
        results.append(dict(id=item.id,first=slate(waves[0]),last=slate(waves[-1]),waves=len(waves),
                 text=cs[-1]['text'],cut=any(c['finish']=='length' for c in cs),calls=len(cs),
                 prompt_tokens=sum(c['prompt_tokens'] for c in cs),completion_tokens=sum(c['completion_tokens'] for c in cs)))
    assert sum(x['calls'] for x in results)==len(tape.records)
    return results

def run(h,ds,mode,entries,proc,size,engine=None,tok=None):
    results=[];proof=[]
    for j in range(0,len(entries),size):
        guard()
        part=entries[j:j+size]
        p=OUT/mode/ds/h/f'{j:04d}.gz'
        header=dict(phase=mode,ds=ds,arm=h,start=j,plan=sha(OUT/'plan.json'))
        new=not p.exists()
        if new:
            assert engine is not None and not (OUT/'sealed.json').exists()
            tape=Tape(h,engine=engine)
            res=proc(tape,part)
            write(p,dict(header=header,records=tape.records,results=res,check=digest([tape.records,res])))
        record=load(p)
        assert record['header']==header and record['check']==digest([record['records'],record['results']])
        if not new or tok:
            tape=Tape(h,records=record['records'],tokenizer=tok)
            assert digest(proc(tape,part))==digest(record['results'])
        assert tape.at==len(tape.records)
        proof.append(sha(p))
        results.extend(record['results'])
        if new and (j%(size*15)==0 or j+size>=len(entries)):print(time.strftime('%H:%M:%S'),mode,ds,h,j+len(part),'/',len(entries),flush=True)
    assert len(results)==len(entries)
    assert len(list(p.parent.glob('*.gz')))==len(proof)
    commit(p.parent/'done.json',dict(n=len(results),sha=digest(proof),out=digest(results)))
    return results
def live(h,ds,engine=None,tok=None):
    return run(h,ds,'live',items(ds),project,6,engine,tok)
def check():
    from swarm.runtime import MODEL_CATALOG,SEED
    assert MODEL_CATALOG[r.BASE]['revision']==r.REV and SEED==20261126 and ev.WIDTH==16
    plan=dict(sha=sha(D/'freeze.sha256'),model=r.REV,seed=SEED,batches=[6,48,48],weights={h:source(h)[1:] for h in (*r.ARMS,*SOLO)})
    for ds in SETS:
        for x in items(ds):ev.first_deal(x)
    commit(OUT/'plan.json',plan)
    print('verified',sha(OUT/'plan.json'),flush=True)
def gpu(mode,action):
    guard()
    assert not (OUT/'sealed.json').exists()
    from swarm.ours_a12 import resident_engine
    engine=resident_engine(r.BASE,async_scheduling=False,logits_processors=['swarm.ours_a16_logits:FirstTokenProcessor'])
    try:
        assert engine.lora is None and engine.reset_cache()
        commit(OUT/'stack.json',dict(stack=engine.stack,template=r.probe(engine.tokenizer)))
        action(engine)
    finally:engine.close()
    commit(OUT/(mode+'.json'),dict(plan=sha(OUT/'plan.json'),stack=sha(OUT/'stack.json')))
def swarms(engine):
    for h in r.ARMS:
        if all((OUT/'live'/ds/h/'done.json').exists() for ds in SETS):continue
        with route(engine,h):
            for ds in SETS:live(h,ds,engine)
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    check()
    if sys.argv[1]=='live':gpu('live',swarms)
    else:assert sys.argv[1]=='check'
