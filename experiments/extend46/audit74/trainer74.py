"""Second implementation. Use trainer editing code and products of individual token probabilities."""
from pathlib import Path
from math import fsum,exp,prod
from hashlib import sha256
import os,sys,json,importlib.util

J=Path('/workspace/arr_swarm/rounds/extend46')
W=Path('/dev/shm/arr_swarm_extend46/fit50')
sha=lambda f:sha256(f.read_bytes()).hexdigest()


def stream(v,tasks,prompts,rows,scoring):
    from swarm.ours_a21 import cone
    from swarm.ours_v4 import sentences
    from swarm.learning46 import reconstruct,BINARY
    from swarm.scoring import qa_normalize as norm
    from swarm.tasks import TaskInput
    idx=scoring['union_index']
    probs=[prod(exp(x) for x in row['tokens']) for row in scoring['union_calls']]
    t=0
    extra=len(idx['D'])
    for row in rows:
        key=row['problem']
        item,answers=tasks[key]
        task=TaskInput(key,'T1',item['question'],tuple(item['evidence']),())
        numbered=[sentences(task,h) for h in task.policy_evidence_indices(16)]
        groups=prompts.aliases(answers)
        binary=BINARY and len(answers)==1 and norm(answers[0]) in ('yes','no')
        def value(left,right,k,n):
            selected={norm(c['value']) for c in left}
            return fsum(probs[j] for j,names in zip(idx[k][n],groups,strict=True)
                        if right or binary or any(norm(a) in selected for a in names))
        board=row['waves'][-1]['board']
        writers={(w['wave'],u['reader']):u for w in row['waves'] for u in w['readers']}
        t+=1
        for i in range(len(board)):
            gone,_=cone(board,writers,i)
            loc=t
            t+=1
            if len(gone)==1:
                assert idx['D'][loc]==idx['H'][loc]
                continue
            direct=board[:i]+board[i+1:]
            hard=[c for j,c in enumerate(board) if j not in gone]
            u,_=reconstruct(task,numbered,row,i,False)
            z,_=reconstruct(task,numbered,row,i,True)
            upd=extra if u!=z else loc
            extra+=int(u!=z)
            def parts(a,b,k,l,start,end):
                aa=value(a,False,k,start)
                ab=value(b,False,k,start)
                ba=value(a,False,l,end)
                bb=value(b,False,l,end)
                full=aa-bb
                mask=((aa-ab)+(ba-bb))*.5
                return full,mask,full-mask,value(a,True,k,start)-value(b,True,l,end)
            x=parts(direct,hard,'D','H',loc,loc)
            y=parts(u,z,'P','P',loc,upd)
            yield x,y,tuple(c-b for b,c in zip(x,y))
    assert t==len(idx['D']) and extra==len(idx['P'])


def aggregate(data):
    return {k:{p:dict(sum_abs=fsum(abs(r[i][n]) for r in data),sum_signed=fsum(r[i][n] for r in data))
        for n,p in enumerate(('observed','gate','context','no_gate'))}
        for i,k in enumerate(('S_vs_FCS','RD_vs_R0','interaction'))}


def main(ds,k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==W/ds and not (J/'STOP').exists()
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    path=Path('train/verify_train.py')
    spec=importlib.util.spec_from_file_location('ver',path)
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    tok=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    tasks,_=v.sources()
    result=dict(training_only=True,dataset=ds,source=sha(Path(__file__).resolve()),
                runtime=sha(Path('runtime.sha256')),runs={},seeds=[])
    pooled=[]
    once=[]
    for seed in range(1,k+1):
        half=[]
        first=None
        for arm in ('RD','R0','S','F-CS'):
            name=f'{arm}-s{seed}'
            src=J/'fit50/verified'/ds/(name+'.json')
            pin=sha(src)
            ref=json.loads(src.read_bytes())
            assert ref['runtime']==result['runtime'] and ref['run']==name and not ref['review']
            arm_events=[]
            for step in range(1,9):
                def read(label):
                    p=Path('results/clean_train')/name/f'update_{step}'/(label+'.json')
                    b=p.read_bytes()
                    assert sha256(b).hexdigest()==ref['files'][p.as_posix()]
                    return json.loads(b)
                rows=read('rollout')['rows']
                scores=read('scores')['scoring']
                assert len(rows)==64
                batch=list(stream(v,tasks,tok,rows,scores))
                if step==1:
                    if first is None:first=batch
                    else:assert first==batch
                if step!=1 or arm=='RD':half.extend(batch)
                arm_events.extend(batch)
            assert sha(src)==pin
            result['runs'][name]=dict(pin=pin,cascades=len(arm_events),summary=aggregate(arm_events))
            pooled.extend(arm_events)
        result['seeds'].append(aggregate(half))
        once.extend(half)
    assert not (J/'STOP').exists()
    result.update(all=aggregate(pooled),common_once=aggregate(once))
    return result


if __name__=='__main__':print(json.dumps(main(sys.argv[1],int(sys.argv[2])),sort_keys=True,allow_nan=False))
