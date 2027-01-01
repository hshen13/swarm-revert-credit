"""Local read-only checks of aggregated fit50 MuSiQue seed 1. Python without -O."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json,subprocess,sys
import check_depth65 as depth

D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
A=('F-CS','S','R0','RD')
H=tuple(a+'-s1' for a in A)
RUNTIME=depth.runs62.RUNTIME

def pin(path):
    return sha256(path.read_bytes()).hexdigest()

def unique(items):
    result=dict(items)
    assert len(result)==len(items)
    return result

def fetch(name):
    return json.loads((J/name).read_bytes(),object_pairs_hook=unique)

def run(script,*args):
    return subprocess.check_output([sys.executable,'-B',str(J/script),*args],cwd=J)

def attest():
    report=fetch('audit63/report-musique-s1.json')
    avail=fetch('evidence/audit53/availability-musique-s1.json')
    cov=fetch('evidence/audit53/coverage-musique-s1.json')
    pair=fetch('evidence/audit50/paired-musique-s1.json')
    timing=fetch('evidence/audit63/timing-musique-s1.json')
    assert report['dataset']==avail['dataset']==pair['dataset']=='musique'
    assert report['seed']==avail['seed']==pair['seed_index']==1
    assert pair['step']==1 and pair['passed'] and pair['same_union'] and pair['same_initial_weights']
    assert pair['same_sampled_calls_and_final_boards'] and not pair['violations']
    assert report['script']==pin(J/'audit63/report63.py')
    assert report['timing']==pin(E/'audit63/timing-musique-s1.json')
    assert report['availability']==timing['availability']==cov['availability']==pin(E/'audit53/availability-musique-s1.json')
    assert report['paired']==depth.PAIR==pin(E/'audit50/paired-musique-s1.json')
    assert set(report['arms'])==set(A) and avail['runtime']==RUNTIME
    assert set(cov['heads'])==set(avail['runs'])==set(timing['heads'])==set(H)
    ov=fetch('evidence/audit62/overlap-musique-4-s1.json')
    assert tuple(ov['heads'])==H
    questions={}
    for label,cell in ov['questions'].items():
        assert sum(cell.values())==128
        questions[label]=dict(any=128-cell.get('0000',0),all=cell.get('1111',0))
    for label,field in [('hard','hard_cascades'),('restored','rescued_roots')]:
        assert questions[label]['any']==cov['all_arms'][field]['distinct']
        assert questions[label]['all']==cov['all_arms'][field]['by_number_of_arms'].get('4',0)
    recomputed=depth.verify(False)
    assert not recomputed['missing'] and recomputed['status']=='four_arms_checked'
    assert recomputed['pooled']['hard']['questions']==questions['deep']['any']
    assert recomputed['timing']==report['summed_timing']
    effective=fetch('evidence/audit65/effective-musique-s1.json')
    mask=fetch('evidence/audit65/mask-musique-s1.json')
    for name,doc in [('effective',effective),('mask',mask)]:
        assert doc['script']==pin(D/f'{name}65.py') and doc['runtime']==RUNTIME and doc['seed']==1
        assert doc['helper']==pin(J/'audit61/groups8.py') and set(doc['runs'])==set(A)
    assert tuple(effective['arms'])==A and set(effective['pairs'])=={'__'.join(p) for p in combinations(A,2)}
    for pairdata in effective['pairs'].values():
        assert all(64<=v<=512 for v in pairdata.values())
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
        surf=fetch(f'evidence/audit55/surface-musique-s1-{name}.json')
        assert surf['verifier']==avail['verifier'] and surf['seed']==1 and surf['dataset']=='musique'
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
        cost='2' if arm in ('R0','RD') else arm
        cr=fetch(f'evidence/audit62/cost-musique-{cost}-s1.json')['runs'][head]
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
        assert set(t['by_arm'])==set(A)
        for arm,row in t['by_arm'].items():
            assert row['rollouts']==16 and row['empty_steps']==2*int(row['active']==0)
            assert (dict(update=t['update'],batch=t['batch']) in effective['runs'][arm]['empty'])==(row['active']==0)
    assert totals['rollouts']==2048 and totals['posts']==recomputed['pooled']['roots']
    for field in partition['all']:
        assert sum(partition[k][field] for k in ('full_rescue','partial_rescue','no_cascade','cascade_no_rescue'))==partition['all'][field]
    sig=report['summed_signals']
    for k,v in [('interaction','interaction_changed'),('hard','S_vs_FCS_changed'),('repaired','RD_vs_R0_changed'),('over_001','interaction_gt_1em3')]:
        assert sig[k]==partition['all'][v]
    return dict(scope='Only MuSiQue training, first seed. Repeated exposures across policies, 128 distinct questions. No held-out performance.',
                totals=totals,no_alias=visibility,distinct_questions=questions,depth=recomputed['pooled'],
                partition=partition,timing=report['summed_timing'],matched_batches=effective['matched_batches'])

def manifest():
    seen=set()
    for line in (D/'evidence.sha256').read_text().splitlines():
        h,f=line.split('  ',1)
        path=J/f
        assert path.resolve()==path and J in path.parents and path not in seen and pin(path)==h,f
        seen.add(path)
    return len(seen)

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--record']):
        raise RuntimeError('use standard Python and no arguments to verify')
    writing=sys.argv[1:]==['--record']
    if not writing:
        print('checked files',manifest())
        run('audit63/recheck.py')
    for f in ('report63','verify63','paired_local'):
        run('audit63/'+f+'.py','musique','1')
    run('audit62/validate.py',*depth.HEADS)
    for h in H:run('audit61/check_rescue.py',h)
    run('audit65/check_surface65.py')
    obj=attest()
    data=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    path=D/'summary.json'
    if writing:
        with path.open('xb') as stream:stream.write(data)
    assert path.read_bytes()==data
    print('summary OK',pin(path),obj['totals'],obj['distinct_questions'])
