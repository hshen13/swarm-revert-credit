import sys,os,json
from pathlib import Path
from collections import Counter
sys.path.insert(0,sys.argv[1]+'/audit61')
import groups8 as g
proof,receipt,updates=g.prove('RD',1)
v,tasks,conf=g.validate_runtime()
assert not v.BINARY46
home=g.W/'results/clean_train/RD-s1'
def read(p):return g.read(p,proof['files'][p.relative_to(g.W).as_posix()])
p=home/'update_2'
s=read(p/'summary.json')
rows=read(p/'rollout.json')['rows']
scores=read(p/'scores.json')
outputs=read(p/'advantages.json')['outputs']
assert s['questions']==list(tasks)[16:32]
calls,observed=g.index_actions(rows,outputs,1,2,s['questions'])
g.check_credits('RD',rows,tasks,scores,observed)
zeros=[z for z in s['optimizer_steps'] if z['gradient_norm']==0]
assert len(zeros)==2 and all(z['actions']==z['loss']==0 for z in zeros)
assert zeros[0]['tasks']==zeros[1]['tasks']
quests=zeros[0]['tasks']
subset=[r for r in rows if r['problem'] in quests]
eps={r['episode'] for r in subset}
assert len(subset)==len(eps)==16 and len(quests)==4
t=Counter()
for r in subset:
 values={g.norm(c['value']) for c in r['waves'][-1]['board']}
 gold={g.norm(a) for a in tasks[r['problem']][1]}
 t.update(rollouts=1,aliases_visible=int(bool(gold&values)),em=int(r['em']),em_not_board=int(r['em'] and g.norm(r['answer']) not in values),zero_level=int(scores['factual'][r['episode']][1]==0))
for (ep,action),val in observed.items():
 if ep in eps:
  t.update(calls=1,nonzero=int(val!=0),readers=int(':reader:' in action))
print(receipt,dict(t))
assert t['nonzero']==0 and t['zero_level']==16
