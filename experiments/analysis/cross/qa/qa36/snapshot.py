"""Commit only a complete, verified trajectory and its final weights to durable storage."""
from pathlib import Path
import hashlib,tarfile,sys,os,json,shutil,tempfile
from install import D,SHM,PINS,store,sha
def read(p):return json.loads(p.read_bytes())
def collect(dataset,h,work):
    root=D/dataset
    assert work==Path.cwd().resolve() and work==SHM/dataset and dataset in PINS
    assert h in {a+'-s'+str(s) for a in ('S','F-CS','F-GS') for s in (1,2,3)}
    ck=work/'adapters/clean_train'/h
    log=work/'results/clean_train'/h
    info=read(root/'reports'/(h+'.json'))
    assert info['runs'][h]['status']=='complete' and not info['errors']
    final=read(log/'update_8/summary.json')
    assert final['checkpoint']=={n:sha(ck/'update_8'/n) for n in ('adapter_config.json','adapter_model.safetensors')}
    for i in range(1,9):
        rec=read(log/f'update_{i}/summary.json')
        assert rec['step']==i and rec['rollouts']==64 and len(rec['optimizer_steps'])==8
        assert all(sha(log/f'update_{i}'/n)==v for n,v in rec['files'].items())
    bundle=root/'archive'/(h+'.tar.gz')
    bundle.parent.mkdir(parents=True,exist_ok=True)
    paths=sorted([x for parent in (log,ck) for x in parent.rglob('*') if x.is_file() and x.name!='run.lock'])
    hashes={str(p.relative_to(work)):sha(p) for p in paths}
    if not bundle.exists():
        assert shutil.disk_usage(D).free>40500000000
        with tempfile.NamedTemporaryFile(dir=bundle.parent,delete=False) as tmp:temp=Path(tmp.name)
        with tarfile.open(temp,'w:gz',compresslevel=2) as tf:
            for p in paths:
                assert p.resolve()==p
                tf.add(p,arcname=str(p.relative_to(work)),recursive=False)
        os.replace(temp,bundle)
    with tarfile.open(bundle,'r|gz') as tf:
        recovered={m.name:hashlib.sha256(tf.extractfile(m).read()).hexdigest() for m in tf if m.isfile()}
    assert recovered==hashes
    receipt=dict(dataset=dataset,head=h,checkpoint=final['checkpoint'],weights=final['after']['weights'],
                 source=PINS[dataset],code=sha(root/'runtime.sha256'),capture=sha(bundle),size=bundle.stat().st_size,
                 steps=64,questions=128,rollouts=512,initial=read(log/'update_1/summary.json')['before']['weights'],
                 duration=sum(read(log/f'update_{i}/summary.json')['elapsed_this_attempt'] for i in range(1,9)))
    store(root/'verified'/(h+'.json'),(json.dumps(receipt,indent=2)+'\n').encode())
    print('archived',dataset,h,receipt['size'],receipt['duration'],receipt['capture'],flush=True)
if __name__=='__main__':collect(sys.argv[1],sys.argv[2],Path.cwd())
