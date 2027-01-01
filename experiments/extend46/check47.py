"""Verify sealed metadata, blocked relay outcomes and linked exploratory truncation bounds."""
from pathlib import Path
import json,hashlib
import numpy as np
E=Path(__file__).resolve().parent
D=E/'evidence'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check_files(name,expected):
    path=D/name
    assert __debug__ and sha(path)==expected
    h={p:x for x,p in (s.split("  ",1) for s in path.read_text().splitlines())}
    for f,x in h.items():
        if (D/f).is_file():assert sha(D/f)==x
    return h
finished=check_files('finished.sha256','3060aab64af5d6e057cf544d729a26ca7638895ee7d40b3efe55e6564236dfe3')
relay=check_files('relay46.done','084d2618caa87a397a09c3c596fead1a4f6c8221cc8308efd93eee889828bd3a')
seals=check_files('seals.sha256',finished['seals.sha256'])
for run,n in (('replay',75600),('extra',64800)):
    d=D/run/'out'
    receipt=read(d/'receipt.json')
    seal=read(d/'sealed.json')
    assert receipt['metrics']==finished[run+'/out/metrics.json']
    assert seal['labels_opened'] is False and seal['slots']==n and seal['generated']==seals[run+'/out/generated.json']
stats=read(D/'stats/both.json')
bounds=read(D/'checks/limits47.json')
assert bounds['source']==sha(D/'finished.sha256')
for arm in ('S','F-GS','F-CS','Posted'):
    for tag,answerer in [('replay','main'),('extra','extra')]:
        for rule,variant in [('full','full'),('matched','average')]:
            summary,=[r for r in stats['means'] if (r['arm'],r['rule'],r['answerer'])==(arm,variant,answerer)]
            check=bounds[tag][rule]
            assert summary['correct']==check['all']['correct'][arm] and summary['cut']==check['cut'][arm]
            assert summary['n']==check['all']['n']
d=D/'allocation/out/held'
raw=read(d/'summary.json')
assert read(d/'receipt.json')==dict(summary=sha(d/'summary.json'),seal=sha(d/'sealed.json'))
assert read(d/'sealed.json')['generated']==relay['allocation/out/held/generated.json']
assert all(sha(E/'allocation'/k)==v for k,v in raw['source_hashes'].items())
assert set(raw['policy'].values())=={'model'} and raw['base']=='qwen35_9b'
blocks=raw['block_sums']
assert len(blocks)==16
for name,n in raw['units_per_block'].items():
    s=raw['role_and_edit_scores'][name]
    assert s['n']==n*len(blocks)
    for k,v in s['sum'].items():
        assert v==sum(b[name][k] for b in blocks)
        assert s['mean'][k]==v/s['n']
for b in blocks:
    assert all(b['sole'][k]-b['alternate'][k]==v for k,v in b['sole_minus_alternate'].items())
    assert b['sole']['full']==2*b['controls']['ticket_both']
    assert b['sole']['rerun']==b['controls']['ticket_A_only']+b['controls']['ticket_B_only']
    for mode in ('sole','alternate'):
        a=b[mode]
        assert a['gain']-a['harm']==a['true_credit']==a['full']-a['rerun']
        assert a['child_present']==a['removed']==32
        for rule in ('ewr','any','card'):
            assert a['full']-a[rule]==a[rule+'_credit']
            assert abs(a[rule]-a['rerun'])<=a[rule+'_mse']<=a[rule+'_answer_disagreement']<=a[rule+'_board_disagreement']<=32
        assert a['ewr_board_disagreement']==0
rng=np.random.Generator(np.random.PCG64(20261221))
ids=rng.integers(0,len(blocks),(10000,len(blocks)))
def estimate(name,key):
    x=np.array([b[name][key] for b in blocks])/raw['units_per_block'][name]
    return {'mean':float(x.mean()),'interval':np.quantile(x[ids].mean(1),[.025,.975]).tolist(),'blocks_nonzero':int((x!=0).sum())}
out={mode:{k:estimate(mode,k) for k in ['full','rerun','true_credit','card_mse','ewr_mse','any_mse','card_minus_ewr_mse','any_minus_ewr_mse']} for mode in ('sole','alternate')}
out.update(controls=raw['role_and_edit_scores']['controls']['sum'],sha=sha(d/'summary.json'),
    note='Descriptive paired resampling over 16 inventory blocks. Aliases are synthetic copies. Both sides of each world remain paired. No population claim, no RL update. Repeated prompts share outputs.')
(E/'relay47.json').write_text(json.dumps(out,indent=2)+'\n')
print('verified linked seals, all 16 blocks, truncation cells and 10,000 paired cluster resamples')
for k in ('sole','alternate'):print(k,out[k]['true_credit'],out[k]['card_mse'],out[k]['any_mse'])
