"""Decompose the within-trajectory perturbations of the five actual SHUFFLE runs.
The root-only score is reevaluated on the same posts. It is not a new policy run.
"""
from pathlib import Path
from collections import Counter
from math import fsum,isclose
from hashlib import sha256
import json
J=Path(__file__).resolve().parents[1]
def digest(p):return sha256(p.read_bytes()).hexdigest()
def load(s,pin):
    p=J/s
    assert digest(p)==pin
    return json.loads(p.read_bytes())
assert __debug__ and digest(J/'audit81/reassign81.py')=='a71bc7b6c08d772a12f8b50f9fa947040b13f79d9fb206897cb2e8ad7d212eca'
scan=load('evidence/audit96/files96.json','b55fc5a6b514d3c856737607be449a309d6b35f8dbd94827d2ed7ebec346a888')['runs']
ring=load('evidence/audit96/reassign-s5.json','01391fe5dbd9ded10bda6bec96dd8ea8508f5aef117ab5318b942593d66f1ad8')
assert ring['training_only'] and ring['script']==digest(J/'audit81/reassign81.py')
keys='posts moved shifted shift_direct shift_delta delta_only cancellation two_zero unequal equal_nonzero flips two_zero_flips nonzero_difference support_change any_shift'.split()
data={}
for seed in range(1,6):
    name='SHUFFLE-s%d'%seed
    r=ring['runs'][name]
    assert r['receipt']==scan['musique/'+name]['receipt']
    summary=Counter()
    assert len(r['steps'])==8
    for step in r['steps']:
        n=Counter(step['counts'])
        # Let d be the change in root-only credit, x the change in recursive
        # increment, and z=d+x the change in the credit used in training.
        # partition by zeros of d,x,z, including cancellation when z vanishes.
        assert n['episodes']==64 and n['moved']+n['singleton']==n['posts']
        assert n['shifted']==n['shift_direct']-n['cancellation']+n['delta_only']
        assert n['shifted']==n['two_zero']+n['equal_nonzero']+n['unequal']
        assert n['shift_delta']==n['unequal']+n['cancellation']
        assert n['shift_direct']==n['two_zero']+n['equal_nonzero']+n['unequal']-n['delta_only']+n['cancellation']
        assert 0<=n['delta_only']<=n['unequal']<=n['shifted']<=n['moved']
        assert n['two_zero_flips']<=n['flips']<=n['shifted']
        assert isclose(n['square'],fsum(n[k] for k in ('square_direct','square_delta','cross')),abs_tol=1e-10,rel_tol=1e-10)
        summary.update({k:n[k] for k in keys})
    assert all(summary[k]==r['counts'].get(k,0) for k in keys)
    data[name]=dict(summary)
t={k:sum(u[k] for u in data.values()) for k in keys}
assert (t['shift_direct'],t['shifted'],t['two_zero'],t['unequal'],t['cancellation'],t['delta_only'])==(10499,10483,9074,1409,16,0)
print(json.dumps(dict(training_only=True,summary=t,by_run=data),indent=2,sort_keys=True))
