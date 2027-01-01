"""Isolated local stages for Linux. Setup binds only to a verified fresh parent study."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys, hashlib, tempfile, re
here=Path(__file__).resolve().parent
root=here.parent
parent=root/'followup'
work=root/'work'
sys.path.insert(0,str(parent))
from gpu import environment
from summarize import require
modes='direct-512,default-1024,default-8192,thinking-8192'
arms=('gate','solo','mechanism','relay','residual')
launch=('run_gate.py','launch_solo.py','dispatch.py','dispatch.py','dispatch.py')
def read(p):return json.loads(p.read_bytes())
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def vector(x):return (json.dumps(x,sort_keys=True,indent=2)+'\n').encode()
def copy(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(data)
def verified_records(folder):
    v=read(folder/'verify.json')
    b=read(folder/'blind_receipt.json')
    t=read(folder/'verify_training.json')
    require(t['status']=='pass' and t['complete_runs']==18 and not t['errors'],'followup training audit')
    require(b['verified_rows']==8400 and not b['held_labels_opened'],'pre-score inventory')
    require(v['passed'] and v['full_held_inventory'] and v['n_held_arms']==len(v['runs'])==28 and
            v['all_held_generation_mtimes_before_scoring'] and v['n_questions']==8400,'followup evaluation')
    r={a['arm']:a for a in v['runs']}
    require(len(r)==28 and set(b['runs'])==set(r),'arm inventory')
    for k,a in r.items():
        require(a['n']==300 and a['role']=='held' and
                a['generated_sha256']==b['runs'][k]['manifest_sha256'],'receipt and verification disagree')
    return r
original=verified_records(parent/'evidence')

def pin_logic(old,records,out,arm):
    """Bind isolated staging copies to rerun receipts. Preserve the historical pins in the archive."""
    names=list(read(here/'mechanism/world_adapters.json'))
    assert len(names)==9
    if arm=='mechanism':
        refs={n:{'archive':records[n]['sha256'],'serving':records[n]['export']} for n in names}
        payload=vector(refs)
        copy(out/'world_adapters.json',payload)
        before=sha(here/'mechanism/world_adapters.json')
        assert old.count(before)==1
        return old.replace(before,digest(payload))
    if arm in ('relay','residual'):
        for name in [*names,'base']:
            if arm=='residual' and not name.startswith('S-s'):continue
            before=original[name]
            after=records[name]
            pairs=[(before['generated_sha256'],after['generated_sha256'])]
            if name!='base':
                pairs.append(tuple(x['export']['adapter_model.safetensors'] for x in (before,after)))
            for first,last in pairs:
                assert old.count(first)==1 and re.fullmatch('[0-9a-f]{64}',last)
                old=old.replace(first,last)
    return old

def verify_parent():
    """Require a newly graded, intact, full follow-up, including the pre-score receipt."""
    source=parent/'results'
    records=verified_records(source)
    p=read(source/'verify.json')
    assert p['verifier_sha256']==sha(parent/'eval/verify_runs.py')
    assert read(source/'blind_receipt.json')['script_sha256']==sha(parent/'blind_audit.py')
    assert read(source/'verify_training.json')['verifier_sha256']==sha(parent/'train/verify_train.py')
    for n,a in records.items():
        src=source/'eval'/n
        require(a['generated_sha256']==sha(src/'generated.json') and
                a['scores_sha256']==sha(src/'scores.json'),'source receipts changed')
        if 'sha256' in a:
            assert all(sha(parent/'adapters/clean_train'/n/'update_8'/file)==h for file,h in a['sha256'].items())
    assert sha(parent/'plan/clean/split.json')==p['split_sha256']
    assert read(parent/'plan/clean/split_audit.json')==read(parent/'evidence/split_audit.json')
    for f,h in read(parent/'evidence/split_audit.json')['files_sha256'].items():
        require(sha(parent/'plan/clean'/f)==h,'split input changed')
    return records

def frozen(p):
    for row in (p/'freeze.sha256').read_text(encoding='utf8').splitlines():
        expected,n=row.split('  ',1)
        assert (p/n).resolve().is_relative_to(p) and sha(p/n)==expected,n

def stage(p,arm,records,test=False):
    assert not p.exists() and arm in arms
    files=[*parent.glob('code/swarm/*.py'), *parent.glob('eval/*.py'), *parent.glob('plan/*.json'),
           *parent.glob('profile04/*.json'),parent/'results/adapter_a42/qwen35_9b/summary.json',
           parent/'train/verify_train.py',parent/'blind_audit.py',parent/'verify_exports.py']
    if not test:
        if arm!='mechanism':files.extend((parent/'plan/clean').glob('*.*'))
        if arm in ('gate','solo'):
            files.append(parent/'data/raw/musique_train.jsonl')
    for f in files:
        dst=p/f.relative_to(parent)
        dst.parent.mkdir(parents=True,exist_ok=True)
        assert not f.is_symlink() and f.is_file() and not dst.exists()
        shutil.copyfile(f,dst)
        assert sha(f)==sha(dst)
    for f in sorted((here/arm).glob('*')):
        if f.suffix not in ('.py','.json') or f.name=='world_adapters.json':continue
        data=f.read_bytes()
        if f.name in ('readout.py','run_worlds.py','audit_branches.py'):
            data=pin_logic(data.decode(),records,p/arm,arm).encode()
        copy(p/arm/f.name,data)
    for n in ('queue','logs','tmp','code/.cache/tmp'):
        (p/n).mkdir(parents=True,exist_ok=True)
    if arm=='gate':
        command(p,'gate/patch.py','--apply',cpu=True)
        command(p,'gate/patch.py',cpu=True)
    entries=sorted(f'{sha(f)}  {f.relative_to(p).as_posix()}\n' for f in p.rglob('*') if f.is_file() and '.cache' not in f.parts)
    copy(p/'freeze.sha256',''.join(entries).encode())
    frozen(p)

def env(p,cpu):
    e=environment(p,cpu)
    cache=p/'code/.cache'
    e.update(PYTHONUTF8='1',PYTHONIOENCODING='utf8',VLLM_TUNED_CONFIG_FOLDER=str(p/'profile04'),
        XDG_CACHE_HOME=str(cache),VLLM_CACHE_ROOT=str(cache/'vllm'),
        TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
        TMPDIR=str(cache/'tmp'),SOLO_MODES=modes)
    return e
def command(p,*args,cpu=True,capture=False):
    q=subprocess.run([sys.executable,'-B',*args],cwd=p,env=env(p,cpu),capture_output=capture,
                     text=True,encoding='utf8')
    if q.returncode and capture:
        sys.stderr.write(q.stderr[-4000:])
    q.check_returncode()
    return q

def gate_provenance():
    pairs=read(here/'gate/byte_map.json')
    history=read(parent/'code_provenance.json')
    assert len(pairs)==11
    for n,r in pairs.items():
        assert history[n]['original_sha256']==r['original_sha256']
        assert history[n]['published_sha256']==r['published_sha256']==sha(parent/n)
    print('Gate source identities reconciled:',len(pairs))

def synthetic():
    gate_provenance()
    count=skip=0
    with tempfile.TemporaryDirectory() as tmp:
        for arm in arms:
            p=Path(tmp).resolve()/arm
            stage(p,arm,original,test=True)
            for f in sorted((p/arm).glob('test_*.py')):
                testpath=here/arm/f.name if f.name=='test_mechanism.py' else f
                res=command(p,testpath,capture=True)
                if arm=='gate':
                    payload=json.loads(res.stdout.strip().splitlines()[-1])
                    assert payload['cpu']=='pass' and payload['weights_checked']==70
                    print('Gate: compared 70 synthetic weights and rejected two corrupted records')
                    continue
                tests=int(re.search(r'Ran (\d+) tests?',res.stderr)[1])
                ignored=re.search(r'skipped=(\d+)',res.stderr)
                ignored=int(ignored[1]) if ignored else 0
                assert ignored==0 or (os.name!='posix' and arm=='solo' and ignored==1)
                count+=tests-ignored
                skip+=ignored
                print(f.name,'passed',tests-ignored,'skipped',ignored)
            frozen(p)
            if arm=='gate':
                stale=p/'code/swarm/ours_a25_train.py'
                with stale.open('ab') as f:f.write(b'\n')
                q=subprocess.run([sys.executable,'-B','gate/patch.py'],cwd=p,env=env(p,True),capture_output=True)
                assert q.returncode!=0 and b'installed file changed' in q.stderr
    assert count+skip==27
    print('Synthetic suite:',count,'passed,',skip,'skipped')

def main():
    if not __debug__:raise RuntimeError('Do not use -O')
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('test','prepare',*arms,'analyze'))
    name=parser.parse_args().stage
    if name=='test':
        synthetic()
        return
    import fcntl
    assert work.resolve()==work and sys.platform=='linux'
    work.mkdir(exist_ok=True)
    with (work/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        gate_provenance()
        if name=='prepare':
            records=verify_parent()
            assert not any((work/a).exists() for a in arms)
            for a in arms:
                stage(work/a,a,records)
            copy(work/'inventory.json',vector({a:sha(work/a/'freeze.sha256') for a in arms}))
            return
        inv=read(work/'inventory.json')
        assert set(inv)==set(arms)
        for a in arms:
            assert sha(work/a/'freeze.sha256')==inv[a]
        if name=='analyze':
            command(work,here/'analyze_closed.py',*arms)
            return
        p=work/name
        frozen(p)
        if name=='solo':require((work/'gate/queue/study.exit').read_text().strip()=='0','Run gate first')
        marker=p/'queue/study.running'
        exitfile=p/'queue/study.exit'
        require(not marker.exists() and not exitfile.exists(),'Occupied study or completed run')
        worker=None
        copy(marker,str(os.getpid()).encode())
        try:
            if name=='gate':
                worker=subprocess.Popen([sys.executable,'-B','verify_exports.py','--watch'],cwd=p,env=env(p,True))
            command(p,name+'/'+launch[arms.index(name)],cpu=False)
        finally:
            marker.unlink()
            if worker is not None: require(worker.wait()==0,'Export verification failed')
        if name=='gate':
            command(p,'gate/audit.py','--final')
        frozen(p)
        copy(exitfile,b'0\n')

if __name__=='__main__':
    main()
