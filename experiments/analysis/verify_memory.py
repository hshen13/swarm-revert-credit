"""Rebuild and check the two memory additions without a model, network or held text."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

R = Path(__file__).resolve().parent
M = R / 'memory'
Q = M / 'results'
F = R / 'followup'
GAME = R / 'extension/game'
NAMES = ['base','S-s1','F-CS-s1','S-s2','F-CS-s2','S-s3','F-CS-s3']
MODES = ['full','recent','bm25','scale','clean']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def run(root, *args):
    env = dict(os.environ, PYTHONUTF8='1', PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONPATH='', CUDA_VISIBLE_DEVICES='',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    p = subprocess.run([sys.executable,'-B',*args],cwd=root,env=env,capture_output=True,
                       text=True,encoding='utf8',errors='replace')
    if p.returncode:
        raise RuntimeError(str(args)+'\n'+p.stdout+'\n'+p.stderr)
    return p.stdout.strip(),p.stderr.strip()


def manifest():
    seen = set()
    for line in (R/'MEMORY-SHA256SUMS').read_text('utf8').splitlines():
        h,n = line.split('  ',1)
        p = R/n
        assert p.resolve() == p and p.is_relative_to(R) and n not in seen
        assert sha(p) == h, n
        seen.add(n)
    print('Checked',len(seen),'immutable files including all parent studies.')
    return seen


def close(a,b):
    assert type(a) is type(b)
    if isinstance(b, dict):
        assert a.keys() == b.keys()
        for k in b:
            close(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):
            close(u,v)
    elif isinstance(b,float):
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12), (a,b)
    else:
        assert a==b


def check_binding():
    q = read(Q/'complete.json')
    s = read(Q/'seal.json')
    pin = read(M/'provenance.json')
    assert q['seal_sha256']==sha(Q/'seal.json') and q['metrics_sha256']==sha(Q/'metrics.json')
    assert sha(Q/'complete.json')=='f2b9e6e1282ba2c887f451e5b5c9f4ea9a2f5f512ec3ad3422d3cf71db71df5d'
    assert q['freeze']==s['freeze']==pin['frozen_sha256']
    assert q['n']==s['n']==10500 and s['all_replayed'] is True
    expected = {f'results/batches/{name}/{i:03d}.json.gz' for name in NAMES for i in range(300)}
    expected |= {f'results/stacks/{name}.json' for name in NAMES}
    assert expected==set(s['files']) and all(len(x)==64 for x in s['files'].values())
    assert q['order']==s['order']==read(F/'evidence/split_audit.json')['ids_sha256']['held']
    assert sha(R/'analysis/analyze.py')=='190b6dd583da3aed8c7df0afc1e3456fe719213aef5147c7bc7bab8eaddb73ca'
    assert sha(R/'analysis/clusters.json')=='9cfa9dd34a69f5e0b2882a23a413729b5c57bbc0d4d559752e06c4e77d111b59'
    for n, h in pin['unchanged'].items():
        assert sha(M/'study'/n)==h
    prior = read(F/'code_provenance.json')
    for n,h in pin['legacy_original'].items():
        assert prior[n]['original_sha256']==h and prior[n]['published_sha256']==sha(F/n)
    weights = read(M/'study/weights.json')
    ck = read(M/'study/checkpoints.json')
    b = read(F/'evidence/blind_receipt.json')
    v = {a['arm']:a for a in read(F/'evidence/verify.json')['runs']}
    assert set(ck)==set(weights)==set(NAMES[1:])
    for name,(plan,exp) in weights.items():
        assert plan==b['runs'][name]['plan_sha256']
        assert ck[name]==v[name]['sha256'] and exp==v[name]['export']['adapter_model.safetensors']
    print('Checked sealed inventory metadata (2,100 sets, seven stacks), order and six adapter identities.')
    return q['order']


def reconcile():
    rows = read(Q/'metrics.json')
    parent = read(F/'observations.json')
    assert parent['clusters']==read(R/'analysis/clusters.json') and len(set(parent['clusters']))==164
    assert len(rows)==10500
    assert {(m['policy'],m['memory'],m['item']) for m in rows} == {
        (a,b,i) for a in NAMES for b in MODES for i in range(300)}
    for m in rows:
        assert 17<=m['calls']<=67 and m['calls']<=m['completion_tokens']<=2096
        assert m['calls']==m['reads']+m['cleaner_calls']
        assert m['invalid_cleaner']<=m['cleaner_calls']
        assert m['invalid_answer'] in (0,1)
        if m['invalid_answer']:
            assert m['em']==m['f1']==0
        if m['memory']!='clean':
            assert m['cleaner_calls']==m['board_drop']==m['invalid_cleaner']==m['skipped_cleaner']==0
        if m['memory']!='scale':
            assert not m['reranked']
        if m['memory']=='full':
            assert m['read_changes']==m['hidden_cards']==0
            old=parent['runs'][m['policy']][m['item']]
            for key in ('em','f1','calls','prompt_tokens','completion_tokens','cut'):
                assert old[key]==m[key], (m['policy'],m['item'],key)
            assert old['accepted_cards']==m['posted'] and old['parsable']==(not m['invalid_answer'])
    assert sum(m['invalid_answer'] for m in rows)==10 and sum(m['em'] for m in rows)==4150
    meter = read(Q/'meter.json')
    assert sum(x['seconds'] for x in meter['leases'])==meter['seconds']==14245
    assert len(meter['leases'])==8 and sorted(x['policy'] for x in meter['leases'] if x['success'])==sorted(NAMES)
    cost=meter['cost']
    assert cost['prefix-n']==16*2100
    for label in ['n','input','out','cache']:
        prefix=cost['prefix-'+label]
        assert meter['actual'][label]==prefix+sum(cost[arm+'-'+label] for arm in MODES)
        assert meter['logical'][label]==meter['actual'][label]+4*prefix
    for label,k in [('n','calls'),('input','prompt_tokens'),('out','completion_tokens')]:
        for arm in MODES:
            assert sum(r[k] for r in rows if r['memory']==arm)==cost['prefix-'+label]+cost[arm+'-'+label]
    print('Full versus earlier scores and counts matched for 2,100 positions. Charged calls:',meter['logical']['n'],
          'executed calls:',meter['actual']['n'],'invalid answers: 10.')


def facts(tmp):
    for n in ('facts/replay.py','facts/tables.py','facts/PLAN.md','analysis/analyze.py','extension/game/task.py',
              'extension/game/results/analysis.json','extension/game/results/seal.json'):
        (tmp/n).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(R/n,tmp/n)
    teams = ['base']+[f'{p}-s{i}' for p in ('card','group','repair') for i in (1,2,3)]
    for t in teams:
        n = f'extension/game/results/{t}.json'
        shutil.copyfile(R/n,tmp/n)
    run(tmp,'facts/replay.py')
    run(tmp,'facts/tables.py')
    for file in ('predictions.json','gate.tex','scores.md'):
        assert (tmp/'facts'/file).read_bytes()==(R/'facts'/file).read_bytes()
    value=read(tmp/'facts/summary.json')
    close(value,read(R/'facts/summary.json'))
    assert len(value['tests'])==6 and sum(m['n'] for m in value['means'].values())==2560
    print('Dispatch: 2,560 predictions, 6 adjusted comparisons and both tables rebuilt from the parent action tables.')


def qa(tmp, order):
    a = tmp/'memory/results/analysis'
    a.parent.mkdir(parents=True,exist_ok=True)
    for k in ('metrics.json','meter.json','seal.json','complete.json'):
        shutil.copyfile(Q/k, a.parent/k)
    run(R,'analysis/analyze.py',a.parent/'metrics.json','--ids-sha256',order,'--out',a)
    act=read(a/'analysis.json')
    exp=read(Q/'analysis/analysis.json')
    assert act['provenance'].pop('numpy') and exp['provenance'].pop('numpy')
    close(act,exp)
    assert [len(act[k]) for k in ('means','contrasts','interactions')]==[15,15,4]
    for file in ('REPORT.md','means.csv','contrasts.csv','interactions.csv'):
        assert (a/file).read_bytes()==(Q/'analysis'/file).read_bytes(),file
    shutil.copyfile(M/'memory_tables.py',tmp/'memory/memory_tables.py')
    run(tmp,'memory/memory_tables.py')
    tables = list((tmp/'memory/tables').glob('*.tex'))
    assert len(tables)==3
    for p in tables:
        assert p.read_bytes()==(M/'tables'/p.name).read_bytes(),p.name
    print('QA: 10,500 rows, 35 cells, 15 means, 15 contrasts, 4 interactions and three tables verified.')


def main():
    if not __debug__:
        raise RuntimeError('Run without -O.')
    orig=manifest()
    order=check_binding()
    print(run(R,'memory/study/portable.py','check')[0])
    print(run(R,'analysis/test_analyze.py')[1])
    reconcile()
    with tempfile.TemporaryDirectory(prefix='test-',dir=M) as temp:
        facts(Path(temp))
        qa(Path(temp),order)
    assert manifest()==orig
    print('PASS memory replay. Sealed trace contents, text scoring, timings and GPU generation are outside this check.')


if __name__=='__main__':
    main()
