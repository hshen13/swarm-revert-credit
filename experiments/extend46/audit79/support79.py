"""Arithmetic split of training hits on the recorded final board; no intervention.
Each contrast is a difference of contributions to the same fixed denominator.
"""
from fractions import Fraction
from pathlib import Path
from hashlib import sha256
import json
import sys
ARMS=('F-CS','S','R0','RD')
SIGNED={'X':(-1,1,0,0),'Y':(0,0,-1,1),'I':(1,-1,-1,1)}
PIN='e5aa8adf3cf1ce25f800250cc2473f9ffa48eb74cfa1e7c17813fa94c406c007'
KEYS=('with_alias','without_alias','train_em_with_alias','train_em_without_alias','train_em')
def need(flag,reason):
    if not flag:raise ValueError(reason)
def contributions(rows):
    need(set(rows)==set(ARMS),'four arms required')
    for r in rows.values():
        need(all(type(r[k]) is int and r[k]>=0 for k in KEYS+('policy_trajectories','active_episodes','active_without_alias','active_correct')),'counts')
        need(r['with_alias']+r['without_alias']==r['policy_trajectories']==512,'unequal budgets')
        need(r['active_without_alias']==0 and r['active_episodes']==r['with_alias'],'support differs from this release')
        need(r['train_em_with_alias']+r['train_em_without_alias']==r['train_em'],'nonadditive')
        need(r['active_correct']==r['train_em_with_alias']<=r['with_alias'] and r['train_em_without_alias']<=r['without_alias'],'hit support')
    return {k:{key:sum(t*rows[a][key] for a,t in zip(ARMS,co,strict=True)) for key in KEYS} for k,co in SIGNED.items()}
def summarize(doc):
    need(doc['training_only'] is True and doc['status']=='checked' and doc['dataset']=='musique' and doc['seed_count']==5,'scope')
    need(set(doc['by_seed'])==set('12345'),'seeds')
    seeds=[doc['by_seed'][str(i)] for i in range(1,6)]
    terms=[contributions(z['arms']) for z in seeds]
    pooled=doc['prefixes']['5']
    for arm in ARMS:
        for key in KEYS:
            need(sum(s['arms'][arm][key] for s in seeds)==pooled['arms'][arm][key],'pooled counts')
    out={}
    for k in SIGNED:
        block=out[k]={}
        for key in KEYS:
            diff=[x[k][key] for x in terms]
            n=sum(diff)
            need(n==pooled['delta'][k][key] and diff==[z['delta'][k][key] for z in seeds],'cross-check')
            rest=[n-v for v in diff]
            block[key]=dict(per_seed=diff,total=n,pp=float(Fraction(100*n,2560)),
                            leave_one_seed_pp=[float(Fraction(100*w,2048)) for w in (min(rest),max(rest))])
    num=pooled['all_arms']['train_em_without_alias']
    den=pooled['all_arms']['train_em']
    need(num==sum(r['train_em_without_alias'] for s in seeds for r in s['arms'].values()) and den==sum(r['train_em'] for s in seeds for r in s['arms'].values()),'totals')
    return dict(training_only=True,reference=PIN,episodes_per_arm=2560,terms=out,correct=den,
                correct_no_alias=num,share=float(Fraction(num,den)),
                scope='Counts on online training trajectories. Normalized exact value match on final cards only. '
                      'The board is policy dependent. No stratified causal effect or held-out estimate. '
                      'Use 512 answers per arm per seed, including empty boards. Removing a seed is a sensitivity check.')
def run():
    raw=Path(__file__).with_name('ledger.json').read_bytes()
    need(sha256(raw).hexdigest()==PIN,'wrong ledger')
    return summarize(json.loads(raw))
if __name__=='__main__':
    need(len(sys.argv)==1,'no arguments')
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
