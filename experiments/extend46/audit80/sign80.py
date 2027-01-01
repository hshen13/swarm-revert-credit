"""Cross-tabulate the direction of recursive edits and direct score signs on fixed training posts."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,importlib.util,os
J=Path('/workspace/arr_swarm/rounds/extend46')
PIN='26562fdf75e984ba534fb1b3f5ff77b1631b37b3f2843503373350b35a382177'

def sign(x):
    return 'neg' if x<0 else 'pos' if x>0 else 'zero'

def count(c,category,values,effects):
    assert len(values)==4 and len(effects)==3
    for letter,(direct,full),e in zip(('X','Y'),(values[:2],values[2:]),effects[:2],strict=True):
        delta=e[0]
        assert delta==full-direct
        if not delta:continue
        transition=sign(direct)+'_'+sign(full)
        for k in [letter,letter+'_'+category]:
            c[k]+=1
            c[k+'_'+transition]+=1
            c[k+'_large']+=abs(delta)>.001
            c[k+'_switch']+=e[4]
            c[k+'_switch_'+transition]+=e[4]
            c[k+'_large_'+transition]+=abs(delta)>.001
            if direct*full<0:
                c[k+'_opposite']+=1
                c[k+'_both_large']+=min(abs(direct),abs(full))>.001

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    f=Path(__file__).resolve().parent/'alias80.py'
    assert f.resolve()==f and sha256(f.read_bytes()).hexdigest()==PIN
    spec=importlib.util.spec_from_file_location('a80',f)
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    g=a.load(f.parents[1]/'audit74/gate74.py',a.GATE)
    m=a.load(J/'audit61/groups8.py',a.GROUPS)
    original,original_eval=g.batch,g.evaluate
    taps=[];runs={};first={};tot=Counter();once=Counter();steps=[]
    def capture(factual,views):
        assert not taps
        values,effects=original_eval(factual,views)
        taps.append((values,effects))
        return values,effects
    def wrapper(v,tasks,prompts,rows,scores,outputs,arm):
        at=len(steps);step=at%8+1;seed=at//32+1
        assert arm==g.ARMS[at//8%4] and 1<=seed<=5
        head=f'{arm}-s{seed}'
        c=Counter()
        it=iter(original(v,tasks,prompts,rows,scores,outputs,arm))
        for row in rows:
            p=row['problem']
            names=set(map(m.norm,tasks[p][1]))
            for card in row['waves'][-1]['board']:
                event=next(it)
                values,effects=taps.pop()
                assert event[0]==p and effects==event[-1]
                cat=a.category(card,names,m.norm)
                c['posts']+=1
                count(c,cat,values,effects)
                yield event
        assert next(it,None) is None and not taps
        if step==1:assert first.setdefault(seed,c)==c
        runs.setdefault(head,Counter()).update(c)
        tot.update(c)
        if step!=1 or arm==g.ARMS[0]:once.update(c)
        steps.append(step)
    g.evaluate=capture
    g.batch=wrapper
    doc=g.main('musique',5)
    assert sha256((json.dumps(doc,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()==a.TARGET
    assert len(steps)==160 and not (J/'STOP').exists()
    return dict(training_only=True,script=g.SHA(Path(__file__)),alias=PIN,replicated_gate=a.TARGET,
        first=first,runs=runs,all=tot,once=once,
        note='Direct to full sign transition if the scores differ. Switch refers to any alias gate change. '
        'Large means absolute difference >0.001, both_large means opposite sign and each magnitude >0.001. '
        'These are scores on existing training actions. No new policy runs.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
