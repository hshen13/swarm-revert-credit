import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1]+'/audit61')
import groups8 as g
v,tasks,fixed=g.validate_runtime()
cost=g.load(g.COST,'87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96')
aligned=None
for arm in ['R0','RD','F-CS']:
 h=arm+'-s1'
 base=g.W/'results/clean_train'/h
 f=base/'update_1'
 pin=g.sha(f/'summary.json')
 cfg=g.read(base/'config.json')
 assert cfg==dict(fixed,arm=arm,seed_index=1,seed_offset=0)
 s=g.read(f/'summary.json',pin)
 charges,union=cost.inspect_update(f,cfg,pin)
 assert s['before']['weights']==g.INITIAL and s['questions']==list(tasks)[:16]
 if arm!='F-CS':
  proof=g.read(g.J/'fit50/verified/musique'/f'{h}.json')
  assert proof['files'][(f/'summary.json').relative_to(g.W).as_posix()]==pin
 def read(k):return g.read(f/k,s['files'][k])
 rows=read('rollout.json')['rows']
 scores=read('scores.json')
 out=read('advantages.json')['outputs']
 calls,observed=g.index_actions(rows,out,1,1,s['questions'])
 g.check_credits(arm,rows,tasks,scores,observed)
 same=g.digest([[{k:t for k,t in m.items() if k!='advantage'} for m in out],[r['waves'][-1]['board'] for r in rows],scores['factual'],[m['advantage'] for m in out if m['reader'] is None]])
 assert len(calls)==charges['policy_calls'] and g.sha(f/'summary.json')==pin
 print(h,pin,union,len(rows),len(calls),same)
 if aligned is None:aligned=(same,union)
 assert aligned==(same,union)
