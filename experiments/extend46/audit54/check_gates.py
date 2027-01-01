"""Reconcile gate strata with the frozen static interventions and observed outcomes."""
from check import root,E,D,sha,read,Counter,sys
def main(ds,seed):
    assert __debug__ and ds in ('wiki','musique','hotpot') and seed in list('12345')
    s=ds+'-s'+seed+'.json'
    f=E/'audit54'/('groups-'+s)
    g=read(E/'audit54'/('gates-'+s))
    o=read(E/'audit54'/('outcome-'+s))
    r=read(root/'audit53'/('report-'+s))
    assert g['script']==sha(D/'gates.py') and g['norm']==sha(D/'outcome.py')==o['script']
    assert g['groups']==o['groups']==sha(f) and set(g['arms'])==set(r['arms'])
    total={k:Counter() for k in ('binary','alias_present','no_alias')}
    for arm,by in g['arms'].items():
        assert set(by)<=set(total)
        old=r['arms'][arm]
        b=o['arms'][arm]['binary']
        a=o['arms'][arm]['other']
        counts=Counter()
        for key,c in by.items():
            total[key].update(c)
            counts.update(c)
            assert c['hard_changed']<=c['cascades'] and c['repaired_changed']<=c['repaired_cascades']
            assert c['with_cascades']<=c['rollouts']
            assert c['with_any_recursive_change']<=c['with_cascades']
            assert c['any_recursive_change']<=c['cascades']
            assert c['hard_changed_over_001']<=c['hard_changed']
            assert c['repaired_changed_over_001']<=c['repaired_changed']
        assert by.get('binary',{}).get('rollouts',0)==b.get('rollouts',0)
        assert by.get('binary',{}).get('correct',0)==b.get('em',0)
        assert by['alias_present']['rollouts']==a['any_alias']
        assert by['no_alias']['rollouts']==a['rollouts']-a['any_alias']
        assert by['alias_present']['correct']+by['no_alias']['correct']==a['em']
        assert by['no_alias']['correct']<=a['correct_missing_exact_value']
        assert by['no_alias']['hard_changed']==0
        assert counts['roots']==old['availability']['roots'] and counts['rollouts']==512
        assert counts['cascades']==old['availability']['hard_cascades']
        assert counts['repaired_cascades']==old['budget']['union_plan_corrections']
        for k,v in [('hard_changed','hard'),('repaired_changed','repaired'),('interaction','interaction')]:
            assert counts[k]==old['signals'][v]
    for key,c in total.items():print(key,dict(c))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main(*sys.argv[1:])
