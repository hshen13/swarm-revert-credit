"""Anonymous cross-check for the three committed MuSiQue runs and same-seed first batch."""
import json,sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
import paired_local as paired
import timing63
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
sys.path.insert(0,str(J/'audit62'))
import validate as previous
from check import check,need,_counts,_unique,RUNTIME

HEADS=['R0-s1','RD-s1','F-CS-s1']
STATES=('none','next_only','deep')
def h(path):
    return sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=_unique)

def section(report,count):
    n=report['roots']
    need(report['questions']==128 and report['training_rollouts']==512*count and report['runs']==count,'wrong scope')
    matrix=report['hard_to_rd']
    need(set(matrix)=={x+'__'+y for x in STATES for y in STATES},'transitions missing')
    for i,b in enumerate(STATES):
        for j,c in enumerate(STATES):
            cell=_counts(matrix[b+'__'+c])
            need(cell['questions']<=min(128,cell['rollouts']) and cell['rollouts']<=min(512*count,cell['roots'])
                 and (i>=j or cell['roots']==0),'inconsistent transition')
    for label in ('hard','rd'):
        z=report[label]
        need(set(z)=={'all',*STATES} and z['all']['counts']['roots']==n,'wrong strata')
        need(sum((_counts(z[k]['counts']) for k in STATES),Counter())==_counts(z['all']['counts']),'wrong partition')
        for part,row in z.items():
            m,q=_counts(row['counts']),_counts(row['questions'])
            need(m.keys()==q.keys() and all((v>0)==(q[t]>0) and q[t]<=min(v,128) for t,v in m.items()),'question total')
            roots=m['roots']
            need(q['roots']<=row['rollouts']<=min(512*count,roots),'rollout denominator')
            if part!='all':
                keys=[part+'__'+u if label=='hard' else u+'__'+part for u in STATES]
                need(sum(matrix[k]['roots'] for k in keys)==roots,'transition totals')
                for k in m:
                    need(max(z[u]['questions'][k] for u in STATES)<=z['all']['questions'][k]
                         <=sum(z[u]['questions'][k] for u in STATES),'nonadditive question bounds')
            need(m['no_loss']+m['cascade']==roots and m['next_only']+m['deep']==m['cascade']
                 and m['next_lost']+m['later_lost']==m['lost'] and m['next_lost']>=m['cascade']
                 and m['later_lost']>=m['deep']==m['board_changed'] and m['deep']<=m['later_original_available']
                 and m['changed_insertions']<=m['deep'] and m['gate_changed']<=m['visible_changed']<=m['deep'],'wave counts')
            need(m['matched']+m['missing']==roots and m['exact']+m['visible_only']==m['matched']
                 and m['changed']==m['positive']+m['negative']<=m['matched']
                 and max(m['sign_flip'],m['gt_1em3'],m['exact_changed'])<=m['changed']
                 and m['changed']+m['missing']<=m['visible_changed'] and m['changed']<=roots-m['both_gates_off']
                 and m['exact_changed']<=m['exact'] and m['changed']-m['exact_changed']<=m['visible_only'],'coverage')
            need(m['both_gates_off']<=min(m['one_gate_off'],m['full_gate_off']) and
                 m['one_gate_off']+m['full_gate_off']-2*m['both_gates_off']<=m['gate_changed']
                 <=roots-m['both_gates_off'],'gate counts')
        if label=='hard':need(z['all']['counts']['full_inserted']==z['all']['counts']['one_inserted']==0,'extra admission')
    need(report['either_deep_questions']==report['hard']['deep']['questions']['roots']
         and report['both_deep_questions']==report['rd']['deep']['questions']['roots'],'deep subsets')

def estimates(report):
    out={}
    for label in ('hard','rd'):
        s=report[label]
        m,q=s['deep']['counts'],s['deep']['questions']
        out[label]=dict(roots=report['roots'],deep_roots=m['roots'],deep_questions=q['roots'],
            at_risk=s['all']['counts']['later_original_available'],next_lost=s['all']['counts']['next_lost'],
            later_lost=m['later_lost'],matched=m['matched'],visible_only=m['visible_only'],missing=m['missing'],
            different_on_matched=m['changed'],gate_changed=m['gate_changed'],both_gates_off=m['both_gates_off'],
            changed_root_bounds=[m['changed'],min(m['changed']+m['missing'],m['roots']-m['both_gates_off'])])
    return out

def audit():
    file=E/'audit63'/('depth-musique-'+'+'.join(HEADS)+'.json')
    doc=read(file)
    need(doc['script']==h(D/'depth63.py') and doc['signal_script']==h(J/'audit62/credit_signal.py')
         and doc['runtime']==RUNTIME and doc['dataset']=='musique' and doc['training_only'] is True
         and doc['heads']==HEADS and set(doc['runs'])==set(HEADS),'source binding')
    r=check(HEADS)
    first=paired.audit()
    need(first['status']=='first_update_checked'
         and first['report_sha256']=='43ddc7d518a06e8f03e0911ebcd5e5f1e41c9e011c920244919f5c643a3e5a78','pair')
    fcss=read(E/'audit62/cost-musique-F-CS-s1.json')
    need(fcss['runtime']==RUNTIME and fcss['script']==h(J/'audit62/run_cost.py'),'missing cost evidence')
    costs=read(E/'audit62/cost-musique-2-s1.json')['runs']|fcss['runs']
    timing=Counter()
    initial=None
    for head in HEADS:
        run=doc['runs'][head]
        s=run['summary']
        section(s,1)
        p=r['runs'][head]
        q=previous.validate(head,p)
        cost=costs[head]
        t=cost['totals']
        need(cost['receipt']==run['receipt']==p['pins']['receipt']
             and run['signal']==h(E/f'audit62/signal-musique-{head}.json')
             and cost['first_union']==r['first_update']['1']['union_sha256']
             and t['alias_sequences']==p['teacher_sequences'] and t['zero_gradient_steps']==len(cost['zero_steps'])
             and t['steps']==8 and t['optimizer_steps']==64 and t['policy_trajectories']==512,'training alignment')
        hard,rd=(s[k]['all']['counts'] for k in ('hard','rd'))
        z=p['structural']
        times=read(E/f'audit63/timing-musique-{head}.json')
        route=E/f'audit61/rescue-musique-{head}.json'
        need(times['script']==h(D/'timing63.py') and times['rescue']==h(route)
             and set(times['heads'])=={head},'timing provenance')
        stats=_counts(times['heads'][head])
        timing63.verify(stats,read(route)['baseline'])
        need(sum(n for k,n in stats.items() if k.startswith('delay_'))==stats['too_late']
             and stats['direct']+stats['indirect']==z['saved_original_descendants'],'timing reconciliation')
        timing.update(stats)
        need(s['roots']==z['roots']==t['posts'] and hard['cascade']==z['hard_cascades']
             and rd['cascade']==t['union_plan_corrections']==p['static_credit']['repaired_cascades']
             and hard['lost']==z['hard_lost'] and rd['lost']==hard['lost']-z['saved_original_descendants']
             and hard['later_lost']-rd['later_lost']==z['saved_beyond_next'] and rd['full_inserted']==z['inserted']
             and hard['deep']==q['deep']['counts']['roots'] and s['either_deep_questions']==q['deep']['questions']['roots'],
             'structural totals')
        need([x['step'] for x in run['steps']]==list(range(1,9)) and sum(x['roots'] for x in run['steps'])==s['roots']
             and all(sum(x[k+'_deep'] for x in run['steps'])==s[k]['deep']['counts']['roots'] for k in ('hard','rd')),
             'updates')
        if initial is None:initial=run['steps'][0]
        need(run['steps'][0]==initial and initial['roots']==first['static_shadow']['counts']['roots'],'different first step')
    pool=doc['pooled']
    section(pool,len(HEADS))
    for k in ('hard','rd'):
        for z in ('all',*STATES):
            cells=[d['summary'][k][z] for d in doc['runs'].values()]
            v=pool[k][z]
            need(sum((Counter(c['counts']) for c in cells),Counter())==Counter(v['counts'])
                 and sum(c['rollouts'] for c in cells)==v['rollouts'],'pooled totals')
            for key,total in v['questions'].items():
                parts=[c['questions'][key] for c in cells]
                need(max(parts)<=total<=min(128,sum(parts)),'pooled questions')
    return dict(scope='Three accepted training policies. Root exposures repeat, questions deduplicated. No test or rerun.',
                bounds='Counts of roots at which credit can differ. At most the unmatched plus observed changes, '
                       'and at most the number of changed boards where at least one gate permits scoring. '
                       'No scores are imputed for missing requests.',
                file=h(file),paired=first['report_sha256'],first=initial,heads=HEADS,timing=timing,
                runs={k:estimates(v['summary']) for k,v in doc['runs'].items()},pooled=estimates(pool))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps(audit(),indent=2,sort_keys=True,allow_nan=False))
