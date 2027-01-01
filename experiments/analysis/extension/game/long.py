"""Full-evidence single agent. Generate and seal, retain all failed responses."""
import sys, re, time, gzip
from core import *
from swarm.runtime import guarded
def parse(text,thinking):
    if thinking:
        if '</think>' not in text: return None
        text=text.rsplit('</think>',1)[-1]
    lines=[l.strip() for l in text.splitlines() if l.strip()]
    if not lines: return None
    m=re.fullmatch(r'(?:FINAL\s*:\s*)?([ABCD])[.]?',lines[-1].replace('*','').replace(chr(96),'').strip(),re.I)
    return None if not m else 'ABCD'.index(m.group(1).upper())
def main():
    from swarm.engine import Engine,Request
    model,mode=sys.argv[1:]
    assert model in ['base']+['solo-s'+str(s) for s in SEEDS] and mode in ('on','off')
    name=model+'-'+mode
    parent=json.loads((Path('results')/(model+'.json')).read_bytes())
    ck=None
    if model!='base':
        ck=Path('adapters')/model
        assert parent['adapter'] and parent['adapter']=={p.name:hashof(p.read_bytes()) for p in ck.iterdir()}
    rows=task.generate('test')
    assert len(rows)==256
    batches=Path('results/batches')/name
    batches.mkdir(parents=True,exist_ok=True)
    plan=hashof(Path('freeze.sha256').read_bytes())
    engine=Engine('qwen35_9b',True,max_context=10240,adapter_path=ck.resolve() if ck else None,
                  max_num_seqs=64,async_scheduling=False)
    try:
        out=[]; manifest={}
        for i in range(0,len(rows),16):
            path=batches/f'{i:03d}.json.gz'
            part=rows[i:i+16]
            reqs=[Request(str(i+j),name+'-'+str(i+j),'solve',task.prompt(x,'long'),
                        init_seed(77104,mode,i+j),8192,thinking=mode=='on',adapter=ck is not None)
                  for j,x in enumerate(part)]
            fingerprint=hashof(pack([engine.input_ids(r) for r in reqs]))
            if not path.exists():
                t=time.monotonic()
                calls=engine.generate(reqs,temperature=.7)
                data=pack(dict(plan=plan,model=parent['final'],name=name,calls=calls,
                               elapsed=time.monotonic()-t,prompts=fingerprint))
                tmp=path.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(data,mtime=0))
                assert data==gzip.decompress(tmp.read_bytes())
                tmp.replace(path)
            batch=json.loads(gzip.decompress(path.read_bytes()))
            assert (batch['plan'],batch['model'],batch['name'],batch['prompts'])==(plan,parent['final'],name,fingerprint)
            manifest[path.name]=hashof(path.read_bytes())
            for x,r,c in zip(part,reqs,batch['calls'],strict=True):
                assert engine.input_ids(r)==c['prompt_ids'] and r.seed==c['seed'] and r.cap==c['cap']
                assert c['thinking']==r.thinking and bool(c['adapter'])==r.adapter
                assert len(c['completion_ids'])==c['completion_tokens'] and c['finish'] in ('stop','length')
                out.append(dict(block=x['block'],request=x['request'],answer=parse(c['text'],r.thinking),
                    cut=c['finish']=='length',tokens=c['completion_tokens'],prompt_tokens=c['prompt_tokens']))
            print(name,'items',len(out),flush=True)
        assert len(out)==len(rows)
        commit(f'results/long/{name}.json',dict(rows=out,name=name,plan=plan,stack=engine.stack,batches=manifest))
    finally: engine.close()
if __name__=='__main__': guarded(main)
