"""Independent CPU-only sealed-state audit. No imports of project code or model execution.
Read only after both queue jobs have exited and the hold marker and STOP are in force.
Run from the project root on the server using /usr/bin/python3 -IBS - via stdin.
"""
import fcntl, os, json, hashlib, shutil
from pathlib import Path as P
from datetime import datetime, timezone
J=P('/workspace/arr_swarm/rounds/extend46')
R=P('/dev/shm/arr_swarm_extend46/fit50')
V=J/'fit50/verified'
LAST='musique/F-GP-s5'
HOLD='4ee2895d398774c203860bd79f8b734fd1eeb461f3bee6332d7bfb8155067b0b'
PINS={'paper_pause94/hold94.py':HOLD,
      'paper_pause94/ARMED.json':'abbd3541ff93e719e123917ec04121bae7baf901b291ae7a44f2cf677c4b983c',
      'jobs.txt':'490e5ec54dda0ad3356694f334c4b6755391bc95dc249ca3156e0936deeec023',
      'fit50/train50.sh':'7736d7e47b9880d01a5488b8053776bf268b7799193b629f033d52721da12837',
      'fit50/locked.sha256':'6a679a0c2c16f067b64d3f7805b07e7f714773234ec2afd0b45914f655fb1cc7',
      'cal47/dev47.done':'d54307655c0a8dd662cc434166a5681764e0e94e6909e3ca79e70afed8e0a47a',
      'fit50/wiki.done':'be5e9402b75a3acc8d8bf2a2b5997de3a8fc8df8ab377d7c665f6cbbbf56cef2'}
OLD='b17169d7af55a7c496707fc7f110581e96c35c406a799bf655456f7a3885b0b5'
def checkfile(p):
    assert p.resolve(strict=True)==p and p.is_file(),str(p)
    return p
def digest(p):
    h=hashlib.sha256()
    with checkfile(p).open('rb') as f:
        s=os.fstat(f.fileno())
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    a=p.stat()
    assert (s.st_dev,s.st_ino,s.st_mtime_ns,s.st_size)==(a.st_dev,a.st_ino,a.st_mtime_ns,a.st_size)
    return h.hexdigest()
def sealed():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and P.cwd()==J
    for f,pin in PINS.items():assert digest(J/f)==pin,f
    markers={}
    for f in ('STOP','paper_pause94/HELD.json'):
        info=json.loads(checkfile(J/f).read_bytes())
        assert info['script']==HOLD and info['job']=='rest50' and info['scope']=='pause before HotpotQA'
        assert info['event'] in ('last receipt present','last verification in progress or complete')
        markers[f]=info
    assert markers['STOP']['event']==markers['paper_pause94/HELD.json']['event']
    for name,expected in [('holdhotpot94',0),('rest50',1)]:
        assert not (J/f'queue/{name}.running').exists()
        assert int(checkfile(J/f'queue/{name}.exit').read_text())==expected
        log=checkfile(J/f'logs/{name}.log').read_bytes()
        assert b'Traceback (most recent call last)' not in log
        if name=='rest50':
            assert b'verified musique F-GP-s5 ' in log and b'train hotpot ' not in log
        markers[name]=dict(exit=expected,log=hashlib.sha256(log).hexdigest())
    for p in (V/'hotpot',R/'hotpot/results/clean_train',R/'hotpot/adapters/clean_train',J/'fit50/rest.done'):
        assert not p.exists() and not p.is_symlink(),str(p)
    return markers
def audit():
    start=sealed()
    jobs=[f'{d}/{arm}-s{s}' for d,arm,s in (l.split() for l in (J/'jobs.txt').read_text().splitlines())]
    target={j for j in jobs if j.split('/')[0] in ('musique','wiki')}
    assert len(jobs)==len(set(jobs))==76 and len(target)==58 and [j for j in jobs if not j.startswith("wiki/")][-19]==LAST
    assert sum(k.startswith('musique/') for k in target)==40
    assert {p.relative_to(V).as_posix()[:-5] for p in V.glob('*/*.json')}==target
    weights=set();pins={};nbytes=nfiles=0
    for key in sorted(target):
        d,head=key.split('/')
        w=R/d
        p=V/(key+'.json')
        pins[key]=digest(p)
        receipt=json.loads(p.read_bytes())
        assert (receipt['dataset'],receipt['run'],receipt['backend'])==(d,head,'trainer_union50')
        assert not receipt['review'] and (receipt['rollouts'],receipt['optimizer_steps'])==(512,64)
        assert receipt['runtime']==digest(w/'runtime.sha256')
        assert receipt['report']==digest(w/'checks'/(head+'.json'))
        names={z.relative_to(w).as_posix() for t in ('adapters','results') for z in (w/t/'clean_train'/head).rglob('*') if z.is_file() and z.name!='run.lock'}
        assert names==set(receipt['files']) and len(names)==58
        size=0
        for name in sorted(names):
            assert digest(w/name)==receipt['files'][name],(key,name)
            size+=(w/name).stat().st_size
        assert size==receipt['sizes'] and digest(p)==pins[key]
        nfiles+=len(names);nbytes+=size
        final='adapters/clean_train/'+head+'/update_8/'
        assert receipt['checkpoint']=={n:receipt['files'][final+n] for n in ('adapter_config.json','adapter_model.safetensors')}
        weights.add(receipt['checkpoint']['adapter_model.safetensors'])
    assert len(weights)==58 and nfiles==3364
    prior=json.dumps({k:v for k,v in pins.items() if k!=LAST},sort_keys=True,separators=(',',':')).encode('ascii')
    assert hashlib.sha256(prior).hexdigest()==OLD and sealed()==start
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),state=start,files=nfiles,bytes=nbytes,
         counts={'musique':40,'wiki':18,'hotpot':0},prior57=OLD,final_receipt=pins[LAST],receipts=pins,
         free=[shutil.disk_usage(x).free for x in (J,R)]),sort_keys=True))
if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and P.cwd()==J
    with checkfile(J/'owner.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        audit()
