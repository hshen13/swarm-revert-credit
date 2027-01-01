"""Verify all 80 count cells in the Chinese first-seed training note."""
from check import E,D,read,Counter

def verify():
    rows=[[x.strip() for x in row.strip('|').split('|')]
          for row in (D/'FINDING_zh.md').read_text(encoding='utf8').splitlines() if row.startswith('| ')]
    assert len(rows)==12
    g,o,c=(read(E/'audit54'/f'{f}-wiki-s1.json')['arms'] for f in ['groups','outcome','gates'])
    def numeric(line):return [int(x.replace(',','')) for x in line]
    for i,k in enumerate(['binary','alias_present','no_alias','total']):
        r=Counter()
        for a in c.values():
            for label,d in a.items():
                if k==label or k=='total':r.update(d)
        line=rows[i+1]
        assert numeric(line[1:-1]+line[-1].split('/'))==[r[key] for key in (
            'rollouts','correct','roots','cascades','hard_changed','repaired_changed',
            'hard_changed_over_001','repaired_changed_over_001')]
    assert {line[0].split()[0] for line in rows[6:]}==set(g)
    for line in rows[6:]:
        arm=line[0].split()[0]
        b=g[arm]['cost']
        v=g[arm]['counts']
        t=Counter(o[arm]['binary'])+Counter(o[arm]['other'])
        assert numeric(line[1:])==[t['em'],t['correct_missing_exact_value'],
            v['posted_nonzero']+v['unposted_nonzero'],b['policy_calls'],b['policy_cuts'],
            b['final_cut'],b['optimizer_completion_tokens'],64-b['zero_gradient_steps']]
    print('all 80 reported table values verified')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    verify()
