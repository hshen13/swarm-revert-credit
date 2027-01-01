"""Count opportunities for each causal contrast. No use of scores or reference labels."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import importlib.util
import sys,json
J=Path(__file__).resolve().parent
sys.path.insert(0,str(J/'replay'))
from inventory46 import r, GATE, GATE_GENERATED, load_boards, predictions
from clean_io import commit,sha
from swarm.ours_a21 import cone
from swarm.ours_v4 import sentences
def load(path,name):
    spec=importlib.util.spec_from_file_location('swarm.'+name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
m=load(J/'learning'/'learning46.py','learning46')
rep=load(J/'historical_repair.py','historical_repair')
def trace(item,row):
    task=item.policy_input()
    assert not task.supporting and row['problem']==item.id
    waves=row['waves']
    writes={(l['wave'],v['reader']):v for l in waves for v in l['readers']}
    board=waves[-1]['board']
    n=row['share_count']
    numbered=[sentences(task,h) for h in task.policy_evidence_indices(n)]
    c=Counter(episodes=1,empty=int(not board),accepted=len(board))
    for i,root in enumerate(board):
        rm,shared=cone(board,writes,i)
        simple=[v for k,v in enumerate(board) if k!=i]
        hard=[v for k,v in enumerate(board) if k not in rm]
        old,_,info=rep.substitute(task,numbered,waves,writes,i)
        direct,a=m.reconstruct(task,numbered,row,i,False)
        rec,b=m.reconstruct(task,numbered,row,i,True)
        assert rm==set(info['removed']) and set(b['removed'])<=rm
        assert a['removed']==[i] and (direct!=rec)==(len(b['removed'])>1)
        assert any(v['wave']>root['wave'] for v in board) or hard==simple
        original=set(map(m.key,board))
        regained=[v for v in rec if m.key(v) in original and v not in hard]
        assert len(regained)==len(rm)-len(b['removed'])
        flags={'earlier_wave':root['wave']<waves[-1]['wave'],'another_parent':bool(shared),
               'EWR_ne_Card':hard!=simple,'RD_ne_R0':rec!=direct,'RD_ne_Repair':rec!=old,
               'R0_ne_Card':direct!=simple,'RD_ne_EWR':rec!=hard,'saved_child':bool(regained),
               'saved_any_but_not_all':bool(regained) and rec!=direct}
        for k,v in flags.items():c[k]+=int(v)
        c['removed_children']+=len(rm)-1
        c['saved_children']+=len(regained)
    for k in ('EWR_ne_Card','RD_ne_R0','RD_ne_Repair','saved_child','RD_ne_EWR'):
        c['episodes_'+k]=int(c[k]>0)
    return c
if __name__=='__main__':
    items,episodes,boards,_,meta=load_boards()
    observed={}
    for h in boards:
        src=(GATE if h in GATE_GENERATED else r.OLD)/'results/eval'/h
        _,rows=predictions(src)
        assert sha(src/'generated.json')==meta['source'][h]
        counts=Counter()
        for i,(q,row) in enumerate(zip(items,rows,strict=True)):
            assert row['episode']==episodes[i] and len(boards[h][i][-1])==len(row['waves'][-1]['board'])
            counts.update(trace(q,row))
        observed[h]=dict(counts)
        print(h,*(counts[k] for k in ('accepted','EWR_ne_Card','RD_ne_R0','saved_child','RD_ne_Repair')),flush=True)
    commit(J/'checks'/'opportunities.json',dict(by_head=observed,source=meta['source'],revision={
       f:sha(J/f) for f in ('opportunities.py','historical_repair.py','learning/learning46.py')}))
