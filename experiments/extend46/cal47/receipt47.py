"""Independent cross-check of the trainer report and its files. No raw examples exported."""
import json,hashlib,sys,os
from pathlib import Path
J=Path(__file__).resolve().parent
W=Path.cwd().resolve()
ds,h=sys.argv[1:]
assert __debug__ and ds in ('musique','hotpot','wiki')
assert W==Path('/dev/shm/arr_swarm_extend46/fit47')/ds
def read(p):return json.loads(p.read_bytes())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fh:
        for block in iter(lambda:fh.read(1048576),b''):h.update(block)
    return h.hexdigest()
def put(p,o):
    b=(json.dumps(o,ensure_ascii=True,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
    if p.exists():
        assert p.read_bytes()==b
        return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as fh:
        fh.write(b);fh.flush();os.fsync(fh.fileno())
r=W/'checks'/(h+'.json')
report=read(r)
assert not report['errors'] and report['status'] in ('incomplete','pass','review')
assert report['runs'][h]['status']=='complete' and report['retokenized_factual_prompts']>0
arm,seed=h.rsplit('-s',1)
assert int(seed) in range(1,6 if ds=='musique' else 4)
assert (ds,arm,int(seed)) in [tuple(x) for x in read(J.parent/'fit_plan.json')['jobs']]
home=W/'results/clean_train'/h
ck=W/'adapters/clean_train'/h
last=ck/'update_8'
final=read(home/'update_8/summary.json')
assert final['checkpoint']=={f:sha(last/f) for f in ('adapter_config.json','adapter_model.safetensors')}
elapsed=0.
for i in range(1,9):
    d=home/f'update_{i}'
    info=read(d/'summary.json')
    assert info['arm']==arm and info['seed_index']==int(seed) and info['step']==i and info['rollouts']==64
    assert len(info['optimizer_steps'])==8 and all(sha(d/n)==v for n,v in info['files'].items())
    elapsed+=info['elapsed_this_attempt']
paths=sorted(f for parent in (ck,home) for f in parent.rglob('*') if f.is_file() and f.name!='run.lock')
assert all(f.resolve()==f and f.is_relative_to(W) for f in paths)
manifest={str(f.relative_to(W)):sha(f) for f in paths}
entry=dict(dataset=ds,run=h,initial=read(home/'update_1/summary.json')['before']['weights'],
            after=final['after']['weights'],checkpoint=final['checkpoint'],runtime=sha(W/'runtime.sha256'),
            report=sha(r),rollouts=512,optimizer_steps=64,elapsed=elapsed,files=manifest,
            sizes=sum(p.stat().st_size for p in paths),review=report['review'])
out=J/'verified'/ds/(h+'.json')
for p in out.parent.glob('*.json'):
    assert read(p)['initial']==entry['initial']
put(out,entry)
print('verified',ds,h,sha(out),int(elapsed),entry['sizes'],flush=True)
assert not report['review'], 'review required before next training ticket'
