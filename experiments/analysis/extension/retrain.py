"""Optional regeneration on one dedicated Linux GPU with an already cached model."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,json
if not __debug__:raise RuntimeError('Enable assertions')
E=Path(__file__).resolve().parent
R=E.parent
F=R/'followup'
out=R/'rerun'
sys.path[:0]=[str(R),str(F)]
from verify_extension import sha,read,integrity
from gpu import environment

def command(d,*args,cpu=False,limit=None):
    base=F if d.name=='game' else d
    e=environment(base,cpu)
    e.update(MAX_TRIES='1',NUMPY_MADVISE_HUGEPAGE='0',VLLM_TUNED_CONFIG_FOLDER=str(base/'profile04'))
    for k in ('TMPDIR','XDG_CACHE_HOME'):Path(e[k]).mkdir(parents=True,exist_ok=True)
    assert not (d/'STOP').exists()
    cmd=[sys.executable,'-B',*args]
    if limit:cmd=['timeout','-k','25s',str(limit)+'s',*cmd]
    return subprocess.run(cmd,cwd=d,env=e,check=True)

def files(d):
    origin=E/d.name
    for p in sorted(origin.rglob('*')):
        name=p.relative_to(origin)
        if name.parts[0] in ('results','receipts','offline'):continue
        if p.suffix in ('.py','.md') or p.name in ('pins.json','stage.json'):
            dest=d/name
            assert p.is_file() and not p.is_symlink() and not dest.exists()
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dest)
            assert sha(p)==sha(dest)

def qa(d):
    # Preserve the separate phase barriers. The QA copy sees no held material here.
    source=F/'results'
    a,b,c=(read(source/n) for n in ['verify.json','verify_training.json','blind_receipt.json'])
    assert a['passed'] and a['n_questions']==8400 and a['n_held_arms']==28
    assert a['all_held_generation_mtimes_before_scoring'] and a['full_held_inventory']
    assert b['status']=='pass' and b['complete_runs']==18 and not b['errors']
    assert c['verified_rows']==8400 and not c['held_labels_opened']
    assert a['verifier_sha256']==sha(F/'eval/verify_runs.py')
    assert b['verifier_sha256']==sha(F/'train/verify_train.py')
    assert c['script_sha256']==sha(F/'blind_audit.py')
    command(d,'ram_plan.py','prepare',cpu=True)
    command(d,'ram_driver.py')
    assert read(d/'results/final_receipt.json')['n']==900

def game(d):
    for n in ('results','adapters','results/traces','results/long'):
        (d/n).mkdir(parents=True,exist_ok=True)
    command(d,'dev.py')
    pins={p.relative_to(d).as_posix():sha(p) for p in d.rglob('*') if p.is_file()}
    with (d/'freeze.sha256').open('x') as f:
        for name,sig in sorted(pins.items()):
            f.write(f'{sig}  {name}\n')
    sig=sha(d/'freeze.sha256')
    def check():
        assert sha(d/'freeze.sha256')==sig and all(sha(d/name)==v for name,v in pins.items())
        assert all(sha(F/n)==u['published_sha256'] for n,u in read(d/'pins.json').items())
        assert shutil.disk_usage(d).free>43_180_000_000
    fits=['base']+[f'{a}-s{i}' for i in (1,2,3) for a in ('group','card','repair')]
    solos=[f'solo-s{i}' for i in (1,2,3)]
    for name in fits+solos:
        check()
        command(d,'fit.py',name,limit=6900)
        assert (d/'results'/(name+'.json')).is_file()
    for name in ['base',*solos]:
        for mode in ('off','on'):
            for attempt in range(4):
                check()
                try:command(d,'long.py',name,mode,limit=6900)
                except subprocess.CalledProcessError as error:
                    if error.returncode!=124 or attempt==3:raise
                else:break
            assert (d/'results/long'/(name+'-'+mode+'.json')).is_file()
    check()
    command(d,'seal.py',cpu=True)
    command(d,'analyze.py',cpu=True)
    command(d,E/'extra/division.py',d,cpu=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=['qa','game'])
    args=parser.parse_args()
    integrity()
    import fcntl
    assert sys.platform=='linux' and out.resolve()==out
    assert not os.environ.get('COOP_STORE_ALL')
    os.umask(0o077)
    out.mkdir(exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        dest=out/args.study
        dest.mkdir(mode=0o700)
        files(dest)
        (game if args.study=='game' else qa)(dest)
