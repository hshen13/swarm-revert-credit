"""MiniCPM CPU preparation only. No training, qualification, or evaluation authorization."""
from pathlib import Path
import hashlib, importlib.util, json, os, sys

D=Path(__file__).resolve().parents[1]
R=Path('/dev/shm/arr_swarm_extend46')
sys.path.insert(0,str(D/'cal47'))
from tune_fit import read_tree, validate, once, sha, encode
def previous(which):
    spec=importlib.util.spec_from_file_location(which,D/which/'upgrade.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def build():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    old,h=read_tree(R/'fit47/mini')
    assert h=='8c501ce50781ee2e0a7f0fe9c733603b0cefc0592e889b294219e237b2d0b017'
    validate(old)
    ignored='results/adapter_a42/qwen35_9b/summary.json'
    assert sha(old[ignored])=='c0a603992f4bd0935df39e5eeff12dc9ee2eb919733971018d81cf377884da6e'
    assert not any(p.startswith(('adapters/','results/clean_train/','results/adapter_a42/')) for p in old if p!=ignored)
    assert 'plan/preflight47.json' not in old
    f=old.copy()
    del f[ignored]
    old48,new=map(previous,('fit48','fit50'))
    gate='plan/mini46.json'
    proof=json.loads(f[gate])
    assert proof['model']['revision']=='42433e90dad95123ab87729fd7011e7110629556'
    assert b'QWEN, GEMMA = "minicpm5_2b"' in f['code/swarm/ours_a13.py']
    check='train/verify_train.py'
    learn='code/swarm/learning46.py'
    f[check]=new.audit(old48.audit(f[check].decode())).encode()
    f[learn]=new.trainer(once(f[learn].decode(),'from .ours_a25_train import score_board_queries',
                             'from .teacher48 import score_board_queries')).encode()
    for v in ('48','50'):
        k='code/swarm/teacher'+v+'.py'
        assert k not in f
        f[k]=(D/('fit'+v)/Path(k).name).read_bytes()
    updated={}
    for k,b in f.items():
        if old.get(k)!=b:
            compile(b,k,'exec')
            updated[k]=dict(before=sha(old[k]) if k in old else None,after=sha(b))
            proof['after'][k]=sha(b)
    proof.update(source_manifest50=h,source_proof50=sha(old[gate]),scorer50='trainer_union50')
    assert all(sha(f[k])==v for k,v in proof['after'].items())
    assert b'gate["manifest_sha256"]==file_sha(Path("plan/mini46.json"))' in f[check]
    assert b'parameters=588,steps=8' in f[check]
    assert b'gate["cpu_sha256"] == digest(ROOT/"plan/preflight47.json")' in f['code/swarm/clean_train.py']
    f[gate]=encode(proof)
    # caps47.json documents the source. New chain explicitly records every later override.
    f['plan/restart50.json']=encode(dict(source=h,proof=sha(f[gate]),old_proof=sha(old[gate]),
        changed=updated,excluded={ignored:sha(old[ignored])},script=sha(Path(__file__).read_bytes()),parent=sha(f['plan/caps47.json']),
        requires=['cal47 mini development pass','fresh CPU preflight','CUDA adapter qualification',
                  'new teacher and resume checks','independent locked schedule before training']))
    target=R/'mini50/mini'
    assert target.resolve()==target and not target.exists()
    for name,b in f.items():
        p=target/name
        assert p.resolve()==p and target in p.parents
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as out:out.write(b)
    with (target/'runtime.sha256').open('xb') as out:
        out.write(''.join(f"{sha(b)}  {k}\n" for k,b in sorted(f.items())).encode())
    files,h2=read_tree(target)
    assert files==f and read_tree(R/'fit47/mini')[1]==h
    print('MiniCPM CPU staging only',len(files),h2)

if __name__=='__main__':build()
