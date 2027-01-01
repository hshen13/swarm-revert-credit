"""Offline self-check of the structural and finite results, using no model or remote service."""
from pathlib import Path
import json,hashlib,csv,subprocess,sys
from math import isclose
E=Path(__file__).resolve().parent
assert __debug__
def run(folder,*args):
    subprocess.run([sys.executable,'-B',*args],cwd=folder,check=True)
for f in ('counts46.py','validate_branches.py','pair46.py'):
    run(E,f)
L=E/'allocation/learn'
run(L,'verify.py','results')
run(L,'selective.py')
run(L,'-m','unittest','test_fit')
run(E/'allocation','-m','unittest','test_relay','test_runner')
run(E/'learning','test_devscore46.py')
d=json.loads((E/'branch_report.json').read_bytes())
assert [d['all_original_seed'][m]['equal'] for m in ('Card','EWR','Repair','R0','RD')]==[388,408,418,397,418]
assert d['cascade_original_seed']['lost_predicted']==34
rows=list(csv.DictReader((L/'results/means.csv').open()))
def rate(arm,role='both',train='mix',field='success'):
    r,=[r for r in rows if (r['arm'],r['role'],r['train'],r['step'],r['context'])==(arm,role,train,'32','all' if train=='mix' else train)]
    return float(r[field])
for m,y,z in zip(('Card','EWR','R0','RD','Team','Rerun'),[34.98,49.26,34.98,45.41,49.33,49.33],[57.43,67.17,57.43,64.68,67.19,67.19]):
    assert round(100*rate(m),2)==y and round(100*rate(m,field='downstream'),2)==z
    assert isclose(rate(m,'clerk'),rate('Card','clerk'))
for cond in ('switch_bad','switch_good'):
    assert round(100*rate('RD',train=cond),2)==42.49 and round(100*rate('Rerun',train=cond),2)==68.43
print('Verified the counts and headline statements. No QA training result inferred.')
