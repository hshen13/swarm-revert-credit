"""A single new fit per seed. Use only the shared queue. Resume interrupted batches, with bounded leases."""
from pathlib import Path
import subprocess,os,sys,time,fcntl,shutil,json,datetime
P=Path.cwd()
assert __debug__ and P.name=='solo' and P.parent.name=='acl_interventions_20261224'
mode_list=['direct-512','default-1024','default-8192','thinking-8192']
os.environ['SOLO_MODES']=','.join(mode_list)
PY=[sys.executable,'-Bu']
def log(event,**fields):
    line=dict(event=event,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),free=shutil.disk_usage('.').free,**fields)
    with open('logs/ledger.jsonl','a') as f: print(json.dumps(line),file=f,flush=True)
    print(line,flush=True)
def guard(space=40500000000):
    assert not Path("STOP").exists()
    assert shutil.disk_usage('.').free>space,'disk reserve'
    subprocess.run(['sha256sum','--quiet','-c','freeze.sha256'],check=True)
def cpu(*args):
    guard()
    subprocess.run([*PY,*args],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True)
def gpu(tag,args,root,marker,pattern,floor):
    if marker.is_file(): return
    for attempt in range(9):
        guard(floor)
        start=len(list(root.glob(pattern)))
        f=Path('logs')/(tag+'_'+str(time.time_ns())+'.log')
        cmd=['bash','/workspace/arr_sd_shared/fetch_then_run.sh',
             'Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a','timeout','-k','20s','7040s',*PY,*args]
        log('request',tag=tag,progress=start,log=str(f),cmd=cmd)
        with f.open('x') as out:
            rc=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT).returncode
        end=len(list(root.glob(pattern)))
        log('return',tag=tag,progress=end,rc=rc)
        assert rc in (0,124,137),f
        if marker.is_file(): return
        assert end>start,'no batch or update committed in lease'
    raise RuntimeError('lease limit '+tag)
with open('queue/solo.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpu('solo/test_solo.py')
    # Avoid leaving a second optimizer checkpoint on disk while the gate
    # comparison is still training. Read completion markers only, never scores.
    gate=P.parent/'gate'
    log('waiting_for_gate_checkpoints')
    while not (gate/'results/clean_train/F-GP-s3/update_8/summary.json').is_file():
        if (gate/'queue/study.exit').exists() and not (gate/'queue/study.running').exists():
            log('gate_ended_early')
            break
        assert not Path("STOP").exists()
        time.sleep(45)
    for seed in ('1','2','3'):
        name='RLOO-s'+seed
        t=Path('results/solo_train')/name
        gpu(name,['solo/train_solo.py','train',seed,'--seconds','6200'],t,t/'update_8/summary.json','update_*/summary.json',41100000000)
        cpu('solo/train_solo.py','audit',seed)
    for mode in mode_list:
        for seed in ('1','2','3'):
            name='RLOO-s'+seed+'-'+mode
            dest=Path('results/solo_eval/runs')/name
            gpu(name,['solo/eval_solo.py','generate',seed,mode],dest,dest/'generated.json','batches/*.json',40500000000)
    if not Path('results/solo_eval/receipt.json').is_file(): cpu('solo/eval_solo.py','seal')
    cpu('solo/eval_solo.py','score')
    log('done')
