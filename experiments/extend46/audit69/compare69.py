"""Anonymous checks for two matched seeds. No access to rollout contents or labels."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import paired_seeds69 as firsts

D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
PINS={'audit65/summary.json':'2ef91757666e8c951d3d86bbfb725beef9e82ffa73c2e2ffd5aa52be218b63b4',
      'audit69/seed2.json':'f22a4af1d7eb249ce2e98379c547490079142fbfa2c0f5f8931b5cc58b4e1273',
      'audit69/across69.py':'97034111867f170e178d28470cb567cc6391126c927b02fd7fdd9988532491b7',
      'evidence/audit69/across-musique-through-s2.json':'d5380939ade1c9267e9ab1f609a105871a5ee1a7496328c1ca8b58900749adbf'}
LABELS=('hard','deep','restored','indirect','restored_changed','deep_changed','interaction','recursive')
def check(ok):
    if not ok:raise ValueError('inconsistent evidence')

def pin(p):
    check(p.resolve()==p and J in p.parents)
    return sha256(p.read_bytes()).hexdigest()

def nonneg(nums):
    return all(type(v) is int and v>=0 for v in nums)

def agree(first,answers):
    check(nonneg(first.values()))
    check(answers['shadow_copies']==answers['decomposition_copies']==4)
    check(first['roots']==answers['inventory']['roots'])
    info=answers['interaction']
    for k,s in (('changed_x','S_vs_FCS'),('changed_y','RD_vs_R0')):
        check(first[k]==answers[s]['changed'])
        check(answers[s]['other_changes']==answers[s]['teacher']['matched_token_changes']==0)
    for k,s in (('changed_both','changed_root_overlap'),('equal_nonzero','common_equal_nonzero'),
                ('different','common_unequal_nonzero'),('exclusive','exclusive')):
        n=first[k]-(first['exclusive'] if k=='different' else 0)
        a,b=info[s]
        check(a<=n<=b)
    check(first['different']==info['changed'])
    check(first['exclusive']+2*first['changed_both']==first['changed_x']+first['changed_y'])
    check(first['changed_both']==first['equal_nonzero']+first['different']-first['exclusive'])
    check(first['opposite']==first['x_pos_y_neg']+first['x_neg_y_pos']<=first['different']-first['exclusive'])
    check(first['different_with_restoration']<=min(first['different'],info['decomposition']['saved']))
    if info['unique_delta_direction']:
        check(first['opposite']==first['different']==1)
        check(first['x_pos_y_neg']==int(info['unique_delta_direction']=='X_positive_Y_negative'))

def population(d,per_seed):
    """Verify both sets of margins plus a common-arm necessary condition."""
    check(d['per_seed']==per_seed and len(per_seed)==2)
    n=128
    for row in per_seed:check(nonneg(row) and len(row)==5 and sum(row)==n)
    hist,runs=d['number_of_seeds'],d['number_of_runs']
    check(len(hist)==3 and len(runs)==9 and nonneg(hist+runs))
    check(sum(hist)==sum(runs)==n and hist[0]==runs[0])
    a,b=[n-row[0] for row in per_seed]
    both=hist[2]
    check(a+b==hist[1]+2*both and max(0,a+b-n)<=both<=min(a,b))
    check(sum(i*v for i,v in enumerate(runs))==sum(i*v for row in per_seed for i,v in enumerate(row)))
    check(nonneg([d['every_seed'],d['every_seed_same_arm']]))
    check(sum(runs[5:])<=d['every_seed_same_arm']<=both==d['every_seed'])
    check(d['every_seed_same_arm']<=sum(runs[2:]))
    return dict(seed1=a,seed2=b,either=n-hist[0],both=both,same_arm=d['every_seed_same_arm'])

def compact(m,mask):
    # Verify the indicator in both directions on these training records only.
    sums=Counter()
    check(set(mask['runs'])=={'F-CS','S','R0','RD'})
    for item in mask['runs'].values():
        hit,miss=[item['groups'][s] for s in ('alias_present','no_alias')]
        check(hit['rollouts']+miss['rollouts']==512)
        check(hit['active_episodes']==hit['rollouts'] and hit['zero_score']==0)
        check(miss['active_episodes']==miss['nonzero_readers']==miss['nonzero_answerers']==0)
        check(miss['zero_score']==miss['rollouts'])
        sums.update(miss)
    totals=m['totals']
    vis=m['no_alias']
    for k in ('rollouts','correct'):check(sums[k]==vis[k])
    check(sums['posts']==vis['roots'])
    check(sums['rollouts']==totals['rollouts']-totals['covered']==totals['zero_factual'])
    check(sums['correct']==totals['em']-totals['em_with_alias'])
    check(vis['correct']==vis['not_visible_correct']+vis['visible_correct'])
    check(vis['visible']+vis['not_visible']==vis['rollouts'])
    part=m['partition']
    allc,full,partial,no=[part[k] for k in ('all','full_rescue','partial_rescue','cascade_no_rescue')]
    check(allc['interaction_changed']==full['interaction_changed']+partial['interaction_changed']+no['interaction_changed'])
    check(allc['interaction_changed']==allc['interaction_positive']+allc['interaction_negative'])
    t=m['timing']
    check(t['roots']==totals['posts']==allc['roots']==m['depth']['roots'])
    check(t['cascades']==full['roots']+partial['roots']+no['roots'])
    check(t['rescued']==allc['saved_original_descendants']==allc['saved_direct']+allc['saved_indirect'])
    check(t['joint_lost']==sum(t.get(k,0) for k in ('rescued','too_early','too_late','mixed_time','self','no_match')))
    return dict(roots=t['roots'],cascades=t['cascades'],depth=m['depth'],
                changed_x=allc['S_vs_FCS_changed'],changed_y=allc['RD_vs_R0_changed'],
                interaction=allc['interaction_changed'],interaction_with_rescue=allc['interaction_changed']-no['interaction_changed'],
                restored_roots=full['roots']+partial['roots'],restored_descendants=t['rescued'],
                exposed_descendants=t['joint_lost'],too_late=t['too_late'],lost_descendants=t['descendants'],
                correct_without_whole_value=vis['correct'],without_whole_value=vis['rollouts'],
                correct_with_span=vis['visible_correct'],span=vis['visible'],successful_training_rollouts=totals['em'],
                last_span_lost_no_score=vis['hard_lost_zero_both'],zero_steps=totals['zero_steps'])

def verify():
    for name,h in PINS.items():check(pin(J/name)==h)
    read=lambda p:json.loads(p.read_bytes())
    docs=[read(J/'audit65/summary.json'),read(D/'seed2.json')['summary']]
    raw=read(E/'audit69/across-musique-through-s2.json')
    check(raw['script']==pin(D/'across69.py') and raw['helper']==pin(J/'audit62/overlap.py'))
    check(raw['seeds']==[1,2] and len(raw['first'])==len(raw['overlap_pins'])==2)
    check(set(raw['questions'])==set(LABELS))
    paired=firsts.verify(2)
    mixed={k:[] for k in LABELS}
    stats=[]
    for s,doc in enumerate(docs,1):
        agree(raw['first'][s-1],paired['by_seed'][str(s)])
        path=E/f'audit62/overlap-musique-4-s{s}.json'
        check(pin(path)==raw['overlap_pins'][s-1])
        old=read(path)
        check(old['runtime']==raw['runtime'])
        for label in LABELS:
            observed=old['questions'][label]
            check(all(set(k)<={'0','1'} and len(k)==4 for k in observed))
            check(nonneg(observed.values()))
            row=[sum(v for key,v in observed.items() if key.count('1')==i) for i in range(5)]
            check(128-row[0]==doc['distinct_questions'][label]['any'] and row[4]==doc['distinct_questions'][label]['all'])
            mixed[label].append(row)
        mask=read(E/f'audit65/mask-musique-s{s}.json')
        check(mask['seed']==s and mask['runtime']==raw['runtime'])
        stats.append(compact(doc,mask))
    by_label={k:population(raw['questions'][k],mixed[k]) for k in LABELS}
    for k,parent in (('restored','hard'),('indirect','restored'),('deep','hard'),('recursive','hard'),
                     ('interaction','hard'),('deep_changed','deep'),('restored_changed','restored'),
                     ('deep_changed','interaction'),('restored_changed','interaction')):
        check(all(n<=by_label[parent][key] for key,n in by_label[k].items()))
    return dict(scope='Training only. Each question counted once per seed for coverage. Repeated posts and shared initial trajectories are not independent.',
                inputs=PINS,per_seed=stats,questions=by_label,first=raw['first'])
if __name__=='__main__':print(json.dumps(verify(),sort_keys=True,allow_nan=False))
