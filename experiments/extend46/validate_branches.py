"""Compare predicted future replies to saved Qwen continuations. Descriptive only."""
from pathlib import Path
from hashlib import sha256
import collections,json
E=Path(__file__).resolve().parent
d=json.loads((E/'evidence/checks/branches46.json').read_bytes())
def sha(p):return sha256((E/p).read_bytes()).hexdigest()
assert all(sha(p)==h for p,h in d['scripts'].items())
assert sha('branches46.py')==d['code'] and sha('evidence/checks/opportunities.json')==d['checks']
r=d['rows']
assert len(r)==600 and [x['index'] for x in r]==list(range(600))
assert [sum(t['seed']==s for t in r) for s in (1,2,3)]==[182,172,246]
assert sum(t['wave']==1 for t in r)==539
assert sum(t['cascade']>0 for t in r)==30
methods=['Card','EWR','Repair','R0','RD']
for t in r:
    assert len(t['reruns'])==4
    for u in t['reruns']:
        assert u['regained']+u['lost_predicted']==t['cascade']
        assert u['factual']-u['removed_original']==u['actual']-u['new_post']
        assert u['by_edit']['Card']==[u['removed_original'],u['new_post']]
        assert u['by_edit']['EWR']==[u['removed_original']-u['lost_predicted'],u['new_post']+u['regained']]
        assert 0<=u['saved_correct']<=t['saved']<=t['cascade']
        assert all(y>=0 and z>=0 for y,z in u['by_edit'].values())
def stats(group,first):
    rows=[k for t in group for k in t['reruns'][:1 if first else 4]]
    o={'edits':len(group),'branches':len(rows)}
    for m in methods:
        errs=[sum(x['by_edit'][m]) for x in rows]
        o[m]=dict(equal=errs.count(0),edits=sum(errs))
    for k in ('regained','lost_predicted','saved_correct','factual','actual','new_post','removed_original'):
        o[k]=sum(t[k] for t in rows)
    return o
report={}
for cond,group in [('all',r),('cascade',[t for t in r if t['cascade']]),('no_cascade',[t for t in r if not t['cascade']]),('saved',[t for t in r if t['saved']])]:
    for what,first in [('original_seed',True),('all_offsets',False)]:
        name=f'{cond}_{what}'
        report[name]=stats(group,first)
        q=report[name]
        print(name,q['branches'],[(m,q[m]['equal'],q[m]['edits']) for m in methods],q['lost_predicted'],q['regained'])
(E/'branch_report.json').write_text(json.dumps(report,indent=2)+'\n')
