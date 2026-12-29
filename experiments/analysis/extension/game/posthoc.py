"""Post hoc overlap of the item and message alphabets. No fitting or new predictions."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from analyze import read_sealed,index_rows,board,RUNS,pack
import task

def audit(root):
    digest,raw=read_sealed(root)
    items=task.generate('test')
    profiles={n:index_rows(raw[f'results/{n}.json']) for arm in RUNS.values() for n in arm}
    counts=defaultdict(Counter)
    transitions=Counter()
    visibility=defaultdict(Counter)
    def report(z,item):return z['B'+str(item)],z['C'+str(item)]
    def complementary(pair):return int(pair[0]//2!=pair[1]//2)
    for i,x in enumerate(items):
        j=task.route(x)
        truth=task.facts(x,j)
        y=task.target(x)
        condition='both_full' if len(x['fields_B'])==len(x['fields_C'])==2 else 'partial'
        old=profiles['base'][i]['out']
        b0,c0=report(old,j)
        for name in RUNS['repair']:
            trained=profiles[name][i]['out']
            b,c=report(trained,j)
            u,v,t,w=[complementary(pair) for pair in ((b,c),(b0,c0),(b,c0),(b0,c))]
            interaction=u+v-t-w
            changed=b//2!=b0//2 and c//2!=c0//2
            assert interaction==(2 if v else -2) if changed else interaction==0
            if condition=='partial': assert interaction==0
            transitions.update(n=1,switched_both=int(changed),same_to_same=int(changed and v==0),
                               opposite_to_opposite=int(changed and v==1),field_interaction_sum=interaction)
            visibility[condition].update(n=1,base_fields=v,repair_fields=u,interaction=interaction)
        if condition!='both_full': continue
        stratum='necessarily_false' if j not in truth else 'potentially_true'
        for arm in ('base','group','card','repair'):
            for name in RUNS[arm]:
                z=profiles[name][i]['out']
                b,c=report(z,j)
                # For EM use the policy's actual dispatch, not the supplied item.
                greedy=z[board(*report(z,z['dispatch']))]
                counts[stratum+'_'+arm].update(n=1,north_copy=int(b==j),south_copy=int(c==j),
                    both_copy=int(b==c==j),team_correct=int(greedy==y))
    assert transitions['n']==768 and transitions['switched_both']==transitions['same_to_same']==68
    assert transitions['opposite_to_opposite']==0 and transitions['field_interaction_sum']==-136
    bases=counts['necessarily_false_base']+counts['potentially_true_base']
    assert [bases[k] for k in ('n','north_copy','south_copy','both_copy')]==[128,126,127,125]
    gains={}
    for s,n in [('necessarily_false',70),('potentially_true',58)]:
        b,r=counts[s+'_base'],counts[s+'_repair']
        assert (b['n'],r['n'])==(n,3*n)
        gains[s]=r['team_correct']-3*b['team_correct']
    assert [counts['necessarily_false_'+z]['both_copy'] for z in ('base','repair','card')]==[69,3,0]
    assert list(gains.values())==[146,2]
    return dict(seal=digest,transitions=transitions,by_visibility=visibility,fully_visible=counts,
                full_base=bases,aligned_extra_correct=gains)
if __name__=='__main__':
    assert __debug__
    path=Path(__file__).resolve().parent
    v=audit(path)
    assert v==json.loads((path/'posthoc.json').read_bytes())
    print('Post hoc field switches:',dict(v['transitions']))
    print('Both clerks copied the assigned item in 125/128 fully visible base requests.')
    print('Necessarily false copies by both clerks: 69/70 base, 3/210 Repair, 0/210 Card only.')
    print('Actual-dispatch net gains in the two full-visibility strata:',v['aligned_extra_correct'])
