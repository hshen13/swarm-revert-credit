"""One bounded GPU queue lease at a time, followed by CPU-only verification."""
import sys,subprocess as sp, os, time, fcntl, json, shutil
from datetime import datetime,timezone
from provision import POLICIES,verify,REV,sha,FREEZE,guard
from pathlib import Path
FETCH='/workspace/arr_sd_shared/fetch_then_run.sh'
def report(event,**kv):
    line=dict(time=datetime.now(timezone.utc).isoformat(timespec='seconds'),event=event,
              free=shutil.disk_usage('/').free,**kv)
    with open('logs/ledger.jsonl','a') as f:print(json.dumps(line),file=f)
    print(json.dumps(line),flush=True)
def progress(a):return len(list((Path('results/batches')/a).glob('*.json.gz')))
def main():
    verify()
    report('start',freeze=sha(FREEZE))
    for a in POLICIES:
        for trial in range(8):
            verify()
            n=progress(a)
            if n==300:break
            assert n<300 and not Path('results/seal.json').exists() and not Path('results/metrics.json').exists()
            output=Path('logs')/(a+'_'+str(time.time_ns())+'.log')
            cmd=['bash',FETCH,'Qwen/Qwen3.5-9B@'+REV,'timeout','-k','20s','6750s',sys.executable,'-Bu','run.py','gpu',a]
            report('lease_request',policy=a,start=n,file=str(output))
            with output.open('x') as f:
                rc=sp.run(cmd,stdout=f,stderr=sp.STDOUT).returncode
            end=progress(a)
            report('lease_return',policy=a,rc=rc,end=end)
            assert (rc==0 and end==300) or (rc in (124,137) and end>n),f'GPU job failed, see {output}'
            if end==300:break
        assert progress(a)==300
    verify()
    report('replay')
    sp.run([sys.executable,'-Bu','run.py','audit'],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True)
    report('complete',receipt=sha('results/complete.json'))
if __name__=='__main__':
    with open('queue/owner.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
