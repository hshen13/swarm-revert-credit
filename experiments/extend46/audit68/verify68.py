"""Local read-only checks of aggregated fit50 MuSiQue seeds 1 through 5. Adapted from audit65/verify65.py. Python without -O."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json,subprocess,sys
import check_depth68 as depth
import argparse

D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
A=('F-CS','S','R0','RD')
RUNTIME='8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'

def pin(path):
    return sha256(path.read_bytes()).hexdigest()

def reject(_):
    raise ValueError('nonfinite aggregate')

def unique(items):
    result=dict(items)
    assert len(result)==len(items)
    return result

def fetch(name):
    path=J/name
    assert J in path.parents and path.resolve()==path
    return json.loads(path.read_bytes(),object_pairs_hook=unique,parse_constant=reject)

def run(script,*args):
    return subprocess.check_output([sys.executable,'-B',str(J/script),*args],cwd=J)

def attest(seed):
    assert __debug__ and type(seed) is int and 1<=seed<=5
    H=tuple(f'{a}-s{seed}' for a in A)
    recomputed=depth.verify(seed)
    assert recomputed['seed']==seed and not recomputed['missing']
    assert recomputed['status']=='four_arms_checked'
    report=fetch(f'audit63/report-musique-s{seed}.json')
    avail=fetch(f'evidence/audit53/availability-musique-s{seed}.json')
    cov=fetch(f'evidence/audit53/coverage-musique-s{seed}.json')
    pair=fetch(f'evidence/audit50/paired-musique-s{seed}.json')
    timing=fetch(f'evidence/audit63/timing-musique-s{seed}.json')
    assert report['dataset']==avail['dataset']==pair['dataset']=='musique'
    assert report['seed']==avail['seed']==pair['seed_index']==seed
    assert pair['backend']=='trainer_union50' and pair['rollouts']==64 and pair['stage']=='completed'
    assert pair['step']==1 and pair['passed'] and pair['same_union'] and pair['same_initial_weights']
    assert pair['same_sampled_calls_and_final_boards'] and not pair['violations']
    assert report['script']==pin(J/'audit63/report63.py')
    assert report['timing']==pin(E/f'audit63/timing-musique-s{seed}.json')
    assert report['availability']==timing['availability']==cov['availability']==pin(E/f'audit53/availability-musique-s{seed}.json')
    assert report['paired']==recomputed['paired_sha256']==pin(E/f'audit50/paired-musique-s{seed}.json')
    assert set(report['arms'])==set(A) and avail['runtime']==RUNTIME
    assert set(cov['heads'])==set(avail['runs'])==set(timing['heads'])==set(H)
    ov=fetch(f'evidence/audit62/overlap-musique-4-s{seed}.json')
    assert tuple(ov['heads'])==H
    questions={}
    for label,cell in ov['questions'].items():
        assert all(len(k)==4 and set(k)<={'0','1'} and type(v) is int and v>=0 for k,v in cell.items())
        assert sum(cell.values())==128
        questions[label]=dict(any=128-cell.get('0000',0),all=cell.get('1111',0))
    for label,field in [('hard','hard_cascades'),('restored','rescued_roots')]:
        assert questions[label]['any']==cov['all_arms'][field]['distinct']
        assert questions[label]['all']==cov['all_arms'][field]['by_number_of_arms'].get('4',0)
    assert not recomputed['missing'] and recomputed['status']=='four_arms_checked'
    assert recomputed['pooled']['hard']['questions']==questions['deep']['any']
    assert recomputed['timing']==report['summed_timing']
    effective=fetch(f'evidence/audit65/effective-musique-s{seed}.json')
    mask=fetch(f'evidence/audit65/mask-musique-s{seed}.json')
    for name,doc in [('effective',effective),('mask',mask)]:
        assert doc['script']==pin(J/'audit65'/f'{name}65.py') and doc['runtime']==RUNTIME and doc['seed']==seed
        assert doc['helper']==pin(J/'audit61/groups8.py') and set(doc['runs'])==set(A)
    assert tuple(effective['arms'])==A and set(effective['pairs'])=={'__'.join(p) for p in combinations(A,2)}
    for pairdata in effective['pairs'].values():
        assert set(pairdata)=={'boards_equal','noncredit_outputs_equal'}
        assert all(type(v) is int and 64<=v<=512 for v in pairdata.values())
    totals=Counter()
    visibility=Counter()
    partition={name:Counter() for name in ['all','full_rescue','partial_rescue','cascade_no_rescue','no_cascade','deep']}
    for arm,head in zip(A,H,strict=True):
        row=report['arms'][arm]
        r=effective['runs'][arm]
        m=mask['runs'][arm]
        counts=r['counts']
        pay=row['budget']
        name='direct' if arm in A[:2] else 'readmit'
        surf=fetch(f'evidence/audit55/surface-musique-s{seed}-{name}.json')
        assert surf['verifier']==avail['verifier'] and surf['seed']==seed and surf['dataset']=='musique'
        stats=surf['runs'][head]['stats']
        signal=fetch(f'evidence/audit62/signal-musique-{head}.json')
        assert r['receipt']==row['receipt']==m['receipt']==signal['receipt']==pin(E/f'fit50/verified/musique/{head}.json')
        for a,b in [('calls','policy_calls'),('reader','reader_calls'),('posts','posts'),('rollouts','policy_trajectories'),('zero_steps','zero_gradient_steps')]:
            assert counts[a]==pay[b]
        assert set(stats)==set(m['groups'])=={'alias_present','no_alias'}
        for key,g in m['groups'].items():
            s=stats[key]
            assert g['correct']==s['correct'] and g['rollouts']==s['rollouts'] and g['posts']==s['roots']
            assert 0<=g['active_correct']<=min(g['active_episodes'],g['correct']) and 0<=g['active_episodes']<=g['rollouts']
        n,p=m['groups']['no_alias'],m['groups']['alias_present']
        assert p['rollouts']==counts['covered'] and p['correct']==counts['em_with_alias']
        assert p['correct']+n['correct']==counts['em'] and p['zero_score']+n['zero_score']==counts['zero_factual']
        assert n['active_episodes']+p['active_episodes']==counts['active_episodes']
        assert n['nonzero_readers']+p['nonzero_readers']==counts['active_reader']==signal['strata']['all']['counts']['observed_nonzero']
        assert n['nonzero_answerers']+p['nonzero_answerers']==counts['active']-counts['active_reader']
        cost='2' if seed==1 and arm in ('R0','RD') else arm
        cr=fetch(f'evidence/audit62/cost-musique-{cost}-s{seed}.json')['runs'][head]
        assert cr['first_union']==pair['union_sha256']
        assert cr['receipt']==r['receipt'] and all(cr['totals'][k]==v for k,v in pay.items())
        assert cr['totals']['train_em']==counts['em'] and cr['totals']['no_action_steps']==counts['empty_steps']==2*len(r['empty'])
        assert {(t['update'],t['batch']) for t in cr['zero_steps'] if t['actions']==0}=={(t['update'],t['batch']) for t in r['empty']}
        noalias=stats['no_alias']
        for prefix in ('hard','repaired'):
            assert noalias[prefix+'_lost_zero_both']<=noalias[prefix+'_last_span_lost']<=noalias['cascades']
        visibility.update(noalias)
        totals.update(counts)
        for label in partition:
            partition[label].update(signal['strata'][label]['counts'])
    affected={(cell['update'],cell['batch']) for v in effective['runs'].values() for cell in v['empty']}
    assert len(effective['matched_batches'])==len(affected)
    assert {(t['update'],t['batch']) for t in effective['matched_batches']}==affected
    for t in effective['matched_batches']:
        assert 1 <= t['update'] <= 8 and 1 <= t['batch'] <= 4
        if t['update']==1:
            # Batches share their samples but may differ in active credits and gradients.
            shared=('calls','reader','posts','rollouts','covered','em','em_with_alias','zero_factual')
            assert len({tuple(r[k] for k in shared) for r in t['by_arm'].values()})==1
        assert set(t['by_arm'])==set(A)
        for arm,row in t['by_arm'].items():
            assert 0<=row['empty_steps']<=row['zero_steps']<=2
            assert 0<=row['active_reader']<=row['active']<=row['calls']
            assert 0<=row['active_episodes']<=min(16,row['active'])
            assert 0<=row['em_with_alias']<=min(row['covered'],row['em'])<=16
            assert row['rollouts']==16 and row['empty_steps']==2*int(row['active']==0)
            assert (dict(update=t['update'],batch=t['batch']) in effective['runs'][arm]['empty'])==(row['active']==0)
    assert totals['rollouts']==2048 and totals['posts']==recomputed['pooled']['roots']
    for field in partition['all']:
        assert sum(partition[k][field] for k in ('full_rescue','partial_rescue','no_cascade','cascade_no_rescue'))==partition['all'][field]
    sig=report['summed_signals']
    for k,v in [('interaction','interaction_changed'),('hard','S_vs_FCS_changed'),('repaired','RD_vs_R0_changed'),('over_001','interaction_gt_1em3')]:
        assert sig[k]==partition['all'][v]
    return dict(scope='Only MuSiQue training, one seed. Repeated exposures across policies, 128 distinct questions. No held-out performance.',
                totals=totals,no_alias=visibility,distinct_questions=questions,depth=recomputed['pooled'],
                partition=partition,timing=report['summed_timing'],matched_batches=effective['matched_batches'])


def inventory(seed):
    heads,_,paths=depth.inventory(seed)
    paths.add(J/f'audit63/report-musique-s{seed}.json')
    for n in ('audit53/availability','audit53/coverage','audit63/timing',
              'audit65/effective','audit65/mask','audit62/overlap-musique-4'):
        suffix='-' if n.endswith('-4') else '-musique-'
        paths.add(E/f'{n}{suffix}s{seed}.json')
    for label in ('direct','readmit'):
        paths.add(E/f'audit55/surface-musique-s{seed}-{label}.json')
    if seed==1:paths.update((E/'audit62/overlap-musique-2-s1.json',J/'audit65/summary.json'))
    return paths

def verify(seed,*,preflight=False):
    if not __debug__:
        raise RuntimeError('verification requires enabled assertions')
    paths=inventory(seed)
    paths_sorted=sorted(paths)
    missing=[p.relative_to(J).as_posix() for p in paths_sorted if not p.is_file()]
    if missing or preflight:
        return dict(seed=seed,status='incomplete' if missing else 'files_present_only',missing=missing)
    def evidence():
        assert all(p.resolve()==p and J in p.parents for p in paths_sorted)
        return {p.relative_to(J).as_posix():pin(p) for p in paths_sorted}
    before=evidence()
    for name in ('report63','verify63','paired_local'):
        # report63 checks the existing byte-for-byte release. Preflight requires it on disk.
        run('audit63/'+name+'.py','musique',str(seed))
    run('audit62/validate.py',*depth.heads_for(seed))
    for head in depth.heads_for(seed):
        run('audit61/check_rescue.py',head)
    run('audit68/check_surface68.py',str(seed))
    summary=attest(seed)
    if seed==1:
        original=fetch('audit65/summary.json')
        assert dict(summary,scope=original['scope'])==original
    assert inventory(seed)==paths and before==evidence()
    return dict(status='checked',seed=seed,missing=[],summary=summary,files=before,
                commitment=sha256(json.dumps(before,sort_keys=True,separators=(',',':')).encode()).hexdigest())

def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(1,6))
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    try:
        out=verify(args.seed,preflight=args.preflight)
        print(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False))
        return 2 if out['missing'] else 0
    except (AssertionError,RuntimeError,ValueError,TypeError,KeyError,IndexError,OverflowError,OSError,subprocess.CalledProcessError) as error:
        print(json.dumps(dict(seed=args.seed,status='failed',reason=type(error).__name__)))
        return 1

if __name__=='__main__':
    raise SystemExit(cli())
