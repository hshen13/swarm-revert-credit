"""CPU accounting. Contrast matched budgets with actual consumptions, training only."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json,sys,math

J=Path(__file__).resolve().parents[1]
E=J/'evidence'
ARMS=('F-CS','S','R0','RD')
COST='e37f616c388d85b58ba280173acdec3d29db501f837771c43519f22e85e2742f'
FIELDS=('questions steps policy_trajectories optimizer_steps policy_calls policy_cuts reader_calls answerer_calls '
        'final_cut unparsable policy_input policy_cached_input policy_output teacher_input teacher_target '
        'teacher_padding teacher_padded_positions optimizer_prompt_tokens optimizer_completion_tokens '
        'old_policy_prompt_tokens old_policy_completion_tokens zero_gradient_steps no_action_steps train_em '
        'elapsed_this_attempt rollout_seconds credit_seconds').split()
def read(path):
    assert path==path.resolve() and E in path.parents
    b=path.read_bytes()
    return json.loads(b),sha256(b).hexdigest()

def account(k):
    assert type(k)is int and 1<=k<=5
    assert sha256((J/'audit62/run_cost.py').read_bytes()).hexdigest()==COST
    rows={};policy=set();proof={};final=set()
    for seed in range(1,k+1):
        pair,pin=read(E/f'audit50/paired-musique-s{seed}.json')
        proof[f'paired-{seed}']=pin
        assert pair['passed'] and pair['seed_index']==seed and not pair['violations']
        assert all(pair[x] for x in ('same_initial_weights','same_sampled_calls_and_final_boards','same_union'))
        initial=set()
        for a in ARMS:
            h=f'{a}-s{seed}'
            source='2-s1' if seed==1 and a in ('R0','RD') else h
            p,ph=read(E/f'audit62/cost-musique-{source}.json')
            f,fh=read(E/f'fit50/verified/musique/{h}.json')
            proof[h]={'receipt':fh,'cost':ph}
            r=p['runs'][h]
            assert p['script']==COST and r['receipt']==fh
            assert f['run']==h and f['dataset']=='musique' and not f['review']
            assert p['runtime']==f['runtime'] and f['backend']==pair['backend']=='trainer_union50'
            assert f['union_sha256']==r['first_union']==pair['union_sha256']
            assert f['caps']==[64,32] and f['rollouts']==512 and f['optimizer_steps']==64
            initial.add(f['initial'])
            policy.add((f['dev'],f['runtime']))
            final.add(f['after'])
            t={k:r['totals'][k] for k in FIELDS}
            for x,y in t.items():
                assert y>=0 and math.isfinite(y) and (type(y)is int or x.endswith('seconds') or x=='elapsed_this_attempt')
            assert [t[x] for x in FIELDS[:4]]==[128,8,512,64]
            assert t['policy_input']>=t['policy_cached_input']
            assert t['teacher_padded_positions']==t['teacher_input']+t['teacher_target']+t['teacher_padding']
            assert t['reader_calls']+t['answerer_calls']==t['policy_calls']
            assert t['train_em']<=512 and t['final_cut']<=t['policy_cuts']
            assert t['elapsed_this_attempt']==f['elapsed']
            assert len(r['zero_steps'])==t['zero_gradient_steps']
            assert sum(x['actions']==0 for x in r['zero_steps'])==t['no_action_steps']
            t['policy_uncached_input']=t['policy_input']-t['policy_cached_input']
            rows[h]=t
        assert len(initial)==1
    assert len(policy)==1
    by_arm={}
    for a in ARMS:
        c=Counter()
        for i in range(1,k+1):c.update(rows[f'{a}-s{i}'])
        by_arm[a]=dict(c)
    pairs={}
    for a,b in [('S','F-CS'),('RD','R0')]:
        A,B=by_arm[a],by_arm[b]
        pairs[a+'-'+b]=dict(em_count=[rows[f'{a}-s{i}']['train_em']-rows[f'{b}-s{i}']['train_em'] for i in range(1,k+1)],
            percent_of_reference_change={m:100*(A[m]-B[m])/B[m] for m in (
                'policy_calls','policy_input','policy_uncached_input','policy_output','teacher_input',
                'teacher_target','optimizer_prompt_tokens','optimizer_completion_tokens','elapsed_this_attempt')})
    return dict(through=k,training_only=True,matched_arms=list(ARMS),different_final_weights=len(final),
        scope='Online training trajectories. No fixed-checkpoint evaluation or inference speed comparison. '
        'Cached prompt tokens are included in policy_input. Teacher requests are actual de-duplicated unions. '
        'Elapsed times are per-attempt totals from the receipts, not GPU use or queue time.',
        pins=proof,by_arm=by_arm,contrasts=pairs,runs=rows)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise ValueError('seed count required')
    print(json.dumps(account(int(sys.argv[1])),sort_keys=True,allow_nan=False))
