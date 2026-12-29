"""Check source identities and reproduce the five interventions. No network, checkpoints or raw examples."""
from pathlib import Path
from hashlib import sha256
import json,sys,os,subprocess
import numpy as np
if not __debug__: raise RuntimeError("Run with assertions enabled")
H=Path(__file__).resolve().parent
ROOT=H.parent
sys.path.insert(0,str(ROOT))
from verify import compare
def read(p):return json.loads(p.read_bytes())
def run(*args):
    proc=subprocess.run([sys.executable,'-B',*args],cwd=H,capture_output=True,encoding='utf8',
       env=dict(os.environ,PYTHONPATH='',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',
                PYTHONIOENCODING='utf8',PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='',
                HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    if proc.returncode:
        sys.stderr.write(proc.stderr[-4000:])
        raise RuntimeError(str(args))
    return proc.stdout

def extra():
    D=H/'derived'
    s=read(D/'closure-check-03.json')
    t=read(D/'training-check-02.json')['training']
    assert len(s['arms'])==12 and sum(x['matched'] for x in s['arms'].values())==3600
    assert s['prefix_matches']==[300,300,300]
    mixed=[]
    for j in (1,2,3):
        actions=[n for u in t[f'RLOO-s{j}'] for n in u['actions_by_step']]
        assert len(actions)==64 and all(n%4==0 for n in actions)
        assert sum(actions)%8==0
        mixed.append(sum(actions)//8)
    assert mixed==s['mixed']==[24,26,26]
    print('Mixed-reward training questions by seed:',mixed)
    rows=read(D/'solo_observations.json')
    gains=[]
    for j in (1,2,3):
        a,b=[rows[f'RLOO-s{j}-default-{k}'] for k in (1024,8192)]
        gains.append(sum(x['em']<y['em'] for x,y in zip(a,b,strict=True)))
        assert all(x['em']==y['em'] or (x['cut'] and y['em']==1) for x,y in zip(a,b,strict=True))
    assert gains==[40,36,29]
    print('Fitted single-agent gains at the longer cap:',gains)

def main():
    for k,v in read(H/'provenance.json').items():
        assert sha256((H/k).read_bytes()).hexdigest()==v['published_sha256'],k
    print(run('portable.py','test').strip())
    print(run('mechanism/hop_audit.py','--verify').strip())
    compare(json.loads(run('residual/estimate.py')),read(H/'residual/pilot.json'))
    print('Pilot statistics and seven retrospective allocations match.')
    print(run('replay.py').strip())
    run('audit_first_three.py')
    run('audit_gate_closed.py')
    run('audit_solo_closed.py','--check','--old',str(ROOT/'followup/observations.json'))
    extra()
    print('PASS five supplemental numerical replays and independent audits')

if __name__=='__main__':
    main()
