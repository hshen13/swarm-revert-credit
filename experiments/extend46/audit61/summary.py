"""Local checks and counts. Sealed 2Wiki training and the three development checks only."""
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
import sys,io,json,hashlib
import localcross as lx
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
sys.path.insert(0,str(J/'audit60'))
import seed_check as sc
read=sc.read
h=sc.sha
def run():
    if not __debug__:raise RuntimeError('assertions required')
    release=sc.verify('123')
    assert release['verified'] and release['inputs']==154
    assert release['evidence_digest']=='9bbbf29d97b5ce14aa443b39a052586c515518c3dffab9187c5fbb16b4975418'
    # The older checker prints a historical denominator. Reconstruct rates from raw counts here.
    frames=lx.empirical(False)
    p=frames['pooled']
    assert p['depth']['roots']==p['prompt']['roots']==release['total_cost']['posts']
    assert p['prompt']['linked_removed']==p['depth']['immediate']
    assert p['prompt']['linked_retained']==p['availability']['shared_children']
    assert p['paired']['interaction_changed']==p['eligibility']['interaction']
    assert p['paired']['joint']==p['availability']['joint']+p['paired']['joint_insertion_asymmetry']
    assert p['timing']['joint_lost']==p['timing']['too_late']+p['timing']['self']
    assert not p['timing']['rescued']
    assert p['depth']['hard_cascades']==p['eligibility']['cascades']
    assert p['depth']['hard_lost']==p['depth']['immediate']+p['depth']['further']
    main,allarms=Counter(),Counter()
    per={}
    for a in sc.ALL:
        arm=Counter()
        seq=[]
        for s in '123':
            groups=read(E/f'audit54/groups-wiki-s{s}.json')
            outcome=read(E/f'audit54/outcome-wiki-s{s}.json')
            assert outcome['groups']==h(E/f'audit54/groups-wiki-s{s}.json')
            assert outcome['script']==h(J/'audit54/outcome.py')
            g=groups['arms'][a]
            x=outcome['arms'][a]
            r=E/f'fit50/verified/wiki/{a}-s{s}.json'
            assert h(r)==g['receipt']
            rec=read(r)
            assert rec['initial']==sc.INITIAL and rec['caps']==[32,16] and rec['dev']==sc.DEV
            assert rec['runtime']==sc.RT and rec['rollouts']==512 and not rec['review']
            b=Counter(g['cost'])
            assert b['steps']==8 and b['policy_trajectories']==512 and b['optimizer_steps']==64
            assert 0<=b['final_cut']<=512<=b['answerer_calls']
            assert b['policy_calls']==b['reader_calls']+b['answerer_calls']
            assert b['zero_gradient_steps']==len(g['zero_gradient_steps'])
            assert all(z['actions']==0 for z in g['zero_gradient_steps'])
            c=Counter(x['binary'])+Counter(x['other'])
            assert c['rollouts']==512 and c['em']==c['credited']+c['correct_missing_exact_value']
            row={key:b[key] for key in ('policy_trajectories','steps','optimizer_steps','zero_gradient_steps',
                       'policy_calls','policy_cuts','final_cut','answerer_calls','unparsable','posts',
                       'policy_input','policy_output','teacher_input','teacher_target','teacher_padding',
                       'alias_sequences','elapsed_this_attempt')}
            row.update(correct=c['em'],board_missing=c['correct_missing_exact_value'])
            seq.append(row)
            arm.update(row)
        allarms.update(arm)
        per[a]=dict(seeds=seq,total=dict(arm),final_cut_rate=arm['final_cut']/arm['policy_trajectories'],
                    all_cut_rate=arm['policy_cuts']/arm['policy_calls'])
        if a in sc.ARMS:main.update(arm)
    assert main['correct']==p['eligibility']['correct']
    assert all(main[k]==release['total_cost'][k] for k in set(main)&set(release['total_cost']) if k!='elapsed_this_attempt')
    assert [allarms[k] for k in ('steps','policy_trajectories','optimizer_steps','policy_calls')]==[144,9216,1152,182498]
    # Training answers are collected on-policy over many updates, not a final-policy score.
    def deltas(a,b):
        return [x['correct']-y['correct'] for x,y in zip(per[a]['seeds'],per[b]['seeds'],strict=True)]
    d0,d1=deltas('S','F-CS'),deltas('RD','R0')
    diff=dict(EWR_minus_card=d0,RD_minus_R0=d1,interaction=[i-j for i,j in zip(d1,d0,strict=True)])
    cal=E/'audit61/calcheck.json'
    assert h(cal)=='776ca64669b9c6d7002bfa4f59dae253d974276effa4199ceaf02b450e7b95eb'
    gate=read(cal)
    assert gate['script']==h(D/'calcheck.py')
    for k,v in gate['results'].items():
        z=v['counts']
        assert z['n']==50 and all(0<=z[f]<=50 for f in ('em','cut','unparsed','empty'))
        assert v['passed']==(10<=z['em']<=40 and z['cut']*20<50 and z['length']*20<z['requests'])
    return dict(scope='Training exposures, not independent observations or final-policy evaluation. '
                      'Development metrics are frozen base checks. All arms used exactly three seeds.',
        script=h(Path(__file__)),cross=h(D/'localcross.py'),checker=h(J/'audit60/seed_check.py'),
        evidence_digest=release['evidence_digest'],all_arms=dict(allarms),four_main=dict(main),
        development=gate,by_arm=per,training_count_differences=diff,structures=frames)

if __name__=='__main__':
    d=run()
    raw=(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    dest=D/'summary.json'
    if dest.exists():
        assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as f:f.write(raw)
    print(h(dest),d['all_arms'])
    for arm,val in d['by_arm'].items():
        c=val['total']
        print(arm,[x['correct'] for x in val['seeds']],c['correct'],c['board_missing'],c['policy_cuts'],
              c['policy_calls'],c['final_cut'],c['zero_gradient_steps'],c['alias_sequences'],round(c['elapsed_this_attempt']))
    print(d['training_count_differences'])
    f=D/'evidence.sha256'
    if f.exists():
        lines=f.read_text().splitlines()
        for line in lines:
            pin,path=line.split('  ',1)
            assert h(J/path)==pin,path
        print('manifest',len(lines),h(f))
