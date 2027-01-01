"""Post-hoc engineering check. Compare only the shared first training batch, never reuse it."""
from pathlib import Path
import json,hashlib,statistics,math
R=Path('/dev/shm/arr_swarm_extend46')
J=Path(__file__).resolve().parent
assert __debug__
def read(root,name):return json.loads((root/name).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(row):
    # Compare the entire observed pre-update policy trace except times and scheduling metadata.
    if isinstance(row,dict):
        drop={'wall_seconds','seconds','engine_seconds','gpu_seconds','start','end',
              'engine_end','task_end','sequence_start','sequence_end','first_token_time',
              'last_token_time','decode_seconds','preemptions','cached_prompt_tokens'}
        return {k:clean(v) for k,v in row.items() if k not in drop}
    if isinstance(row,list):return list(map(clean,row))
    return row
def describe(x):
    a=sorted(map(abs,x))
    return dict(n=len(a),mean_abs=statistics.mean(a),median_abs=statistics.median(a),
                p95_abs=a[math.ceil(len(a)*.95)-1],max_abs=max(a),mean_signed=statistics.mean(x))
def data(name):
    p=R/name/'wiki/results/clean_train/R0-s1/update_1'
    s=read(p,'summary.json')
    for f,h in s['files'].items():assert sha(p/f)==h
    x=read(p,'scores.json')
    return s,clean(read(p,'rollout.json')['rows']),x,sha(p/'summary.json')

a,ar,old,ha=data('fit')
b,br,new,hb=data('fit48')
assert a['before']==b['before'] and a['step']==b['step']==1 and a['seed_index']==b['seed_index']==1
assert ar==br and len(ar)==64
assert list(old['factual'])==list(new['factual'])
for x,y in zip(old['edits'],new['edits'],strict=True):
    assert all(x[k]==y[k] for k in ['episode','wave','reader','shared_children','trace'])
    assert (x['correction'] is None)==(y['correction'] is None)
assert set(old['scoring']['score_paths'])=={'compiled_vllm'} and set(new['scoring']['score_paths'])=={'trainer_forward48'}
delta=[]
for x,y in zip(old['scoring']['log_scores'],new['scoring']['log_scores'],strict=True):
    delta.extend(v-u for u,v in zip(x,y,strict=True))
pdelta=[new['factual'][key][0]-value[0] for key,value in old['factual'].items()]
comp=dict(note='First 2Wiki R0-s1 update only. Post-hoc. Deltas are trainer minus compiled vLLM. No merged training.',
          old_summary=ha,restart_summary=hb,trace_equal_ignoring_time_and_scheduling=True,
          initial_equal=True,after_equal=a['after']==b['after'],edits=len(new['edits']),
          teacher_log_probability=describe(delta),factual_score_before_gate=describe(pdelta))
print(json.dumps(comp))
out=J/'checks/compare48.json'
if out.exists():assert read(out.parent,out.name)==comp
else:
    with out.open('x') as f:json.dump(comp,f,indent=2)
