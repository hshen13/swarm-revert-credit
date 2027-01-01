"""Synthetic board test on the pinned A13 admission/routing API. No LM or data files.
Exercise both source orders, including the case where an intervention adds a new reply.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import ast,importlib.util,itertools,json,os,re,sys
R=Path('/dev/shm/arr_swarm_extend46')
F=Path(__file__).resolve()
STATIC='70a4cb81e42e2413e7282c88050cca1900033636222f6fd50bb20890ec45a917'
WAVE='27b4bff6bde70cb9202c3c9426849dbad926d14039cf7ade70a08c20bf2c0e52'
PINS={'ours_a13_relay':'3ba66ebb4acdfb0bdb531ee3afc5ecf2e744e8174922c49b12d4d1e3e56d7f46',
      'ours_v4':'2f40ebdd4f8e7c74f9954104f67d9d0999f4a80bd55ddb3672028b2e2a5e7328',
      'tasks':'3892e462df38cf078d301e1cfff94a997d9daa5b0589d9ac30c69480d4faaf2f'}
METHODS=('Card','H1','EWR','R0','R1','RD')
def h(p):return sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def source():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==R/'fit50/musique'
    from swarm import ours_a13_relay as a,ours_v4 as v,tasks
    for module in (a,v,tasks):
        f=Path(module.__file__).resolve()
        assert f.parent==Path.cwd()/'code/swarm' and h(f)==PINS[f.stem]
    api=SimpleNamespace(reader_triggers=a.reader_triggers,frontier=a.frontier,sentences=v.sentences,
                        check_card=v.check_card,TaskInput=tasks.TaskInput)
    root=F.parents[1]
    f=root/'answer56/static.py'
    assert h(f)==STATIC
    spec=importlib.util.spec_from_file_location('static',f)
    s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
    f=root/'audit63/one_wave.py'
    assert h(f)==WAVE
    body=[x for x in ast.parse(f.read_bytes()).body if isinstance(x,ast.FunctionDef) and x.name=='_boards']
    assert len(body)==1
    scope=dict(s=s,check=require)
    exec(compile(ast.Module(body,type_ignores=[]),'one_wave.py','exec'),scope)
    return api,s,scope['_boards']

def act(doc,w,links):
    if w==1:
        m=re.search(r'Parcel enters depot (\w+)\.',doc)
        return m[1] if m else None
    term='Depot' if w==2 else 'Carrier'
    for a,b in re.findall(term+r' (\w+) routes to (\w+)\.',doc):
        if a in links:return b
    return None

def roll(api,task,cut=None):
    hands=task.policy_evidence_indices(16)
    board=[];waves=[]
    for w in (1,2,3):
        additions=[];reads=[]
        slots=range(16) if w==1 else api.frontier(task.evidence,hands,board,w)
        for slot in slots:
            links=api.reader_triggers(task.evidence,hands[slot],board,slot,w)
            assert w==1 or links
            val=act(task.evidence[hands[slot][0]],w,links) if (w,slot)!=cut else None
            text='VALUE: '+val if val else 'NONE'
            status,card=api.check_card(text,slot,api.sentences(task,hands[slot]),task.question,
                board,additions,value_only=True,reject_duplicate_value=True)[:2]
            assert status in ('posted','none','duplicate_pair')
            if status=='posted':additions.append(dict(card,share=slot,wave=w))
            reads.append(dict(reader=slot,share=slot,posted=status=='posted',check=status,card=card,
                              call=dict(text=text),triggers=links))
        waves.append(dict(wave=w,board_before=board,board=board+additions,readers=reads))
        board=board+additions
    return dict(problem=task.id,share_count=16,width=16,waves=waves)

def fixture(api,k,overlap,order,shift):
    # A and B are assigned once, before rollout. Order is balanced at each cyclic placement.
    s,t=sorted((shift,(shift+5)%16))
    a,b=(s,t) if order==0 else (t,s)
    mid=[(shift+7)%16,(shift+9)%16]
    end=[(shift+10)%16,(shift+12)%16]
    if overlap=='A':mid[0]=a
    if overlap=='B':mid[0]=b
    assert len({a,b,*mid,*end})==6-int(overlap!='apart')
    docs=[f'Log {i}\nNo entry.' for i in range(16)]
    docs[a]='Routing record\nParcel enters depot Zulven.'
    if k!='single':
        title='Routing record' if k=='duplicate' else 'Second record'
        docs[b]=title+'\nParcel enters depot Zulven.'
    for u,carrier,harbor in zip(range(2),['Mosten','Pelrin'],['Caldor','Fenton']):
        docs[mid[u]]+=' Depot Zulven routes to '+carrier+'.'
        docs[end[u]]+=' Carrier '+carrier+' routes to '+harbor+'.'
    def build(data):return api.TaskInput('test-cross-'+str(shift),'T1','Which ports serve the parcel?',tuple(data),())
    idx=build(docs).policy_evidence_indices(16)
    ordered=[None]*16
    for slot,(i,) in enumerate(idx):ordered[i]=docs[slot]
    task=build(ordered)
    assert task.policy_evidence_indices(16)==idx and not task.supporting
    return task,a,b,mid,end

def expected(k,a,b,mid,end,cut):
    accepted=[x for x in sorted([a] if k=='single' else [a,b]) if x!=cut]
    if k=='duplicate':accepted=accepted[:1]
    keys={(1,r) for r in accepted}
    for i,r in enumerate(mid):
        if any(j!=r for j in accepted):
            keys.update(((2,r),(3,end[i])))
    return keys

def keys(board):return {(c['wave'],c['reader']) for c in board}

def main():
    api,static,one=source()
    result={}
    for k,overlap,order in itertools.product(['single','duplicate','two_titles'],['apart','A','B'],[0,1]):
        counts={c:Counter() for c in ('A','B')}
        for shift in range(16):
            item,a,b,mid,end=fixture(api,k,overlap,order,shift)
            history=roll(api,item)
            original=history['waves'][-1]['board']
            assert keys(original)==expected(k,a,b,mid,end,None)
            for label,slot in [('A',a),('B',b)]:
                t=counts[label]
                cut=(1,slot)
                after=roll(api,item,cut)['waves'][-1]['board']
                assert keys(after)==expected(k,a,b,mid,end,slot)
                if cut in keys(original):
                    boards=static.edits(api,item,history,*cut)
                    boards.update(one(api,item,history,cut,boards))
                else:
                    boards={name:original for name in METHODS}
                t['n']+=1
                t['active']+=cut in keys(original)
                t['new_third']+=any(w==3 for w,r in keys(after)-keys(original))
                t['kept_third']+=any(w==3 for w,r in keys(after)&keys(original))
                t['lost_third']+=any(w==3 for w,r in keys(original)-keys(after))
                def terminal(cards):return {(c['reader'],c['value']) for c in cards if c['wave']==3}
                revived=any(w==1 for w,r in keys(boards['RD'])-keys(original))
                t['replaced']+=revived
                t['rd_vs_r1']+=boards['RD']!=boards['R1']
                t['joint']+=revived and boards['RD']!=boards['R1']
                t['split_third']+=bool(terminal(original)&terminal(after) and terminal(original)-terminal(after))
                for name in METHODS:
                    t[name+'_board']+=boards[name]==after
                    t[name+'_terminal']+=terminal(boards[name])==terminal(after)
                    t[name+'_extra']+=len(terminal(boards[name])-terminal(after))
                    t[name+'_missing']+=len(terminal(after)-terminal(boards[name]))
        result[f'{k}/{overlap}/'+('A_first' if order==0 else 'B_first')]=counts
    return dict(script=h(F),fixture=True,fresh_lookup=True,model_calls=0,api=PINS,static=STATIC,wave=WAVE,cells=result,
        scope='Deterministic role-overlap test only. No language model, reward, held-out data or performance estimates.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
