"""CPU-only. Additional lexical controls on the same fixed training proposals."""
import os,sys,json,importlib.util
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve()
GATE='16908b0929ca01b59bdab59aebfc0c79e31dc6a38c63888b1451e5aa9357c974'
assert __debug__ and sha256(HERE.with_name('gate74.py').read_bytes()).hexdigest()==GATE
import gate74 as g
assert Path(g.__file__).resolve()==HERE.with_name('gate74.py')
ARMS=g.ARMS
J=g.J
R=g.R
PIN=g.PIN
SHA=g.SHA
SHADOW=g.SHADOW
read=g.read


def visible(cards,aliases,norm):
    """Ordered positions and exact text of all alias-bearing cards.
    None means at least one normalized alias is empty. Preserve as unknown.
    """
    if not aliases or '' in aliases:return None
    values=[]
    for i,c in enumerate(cards):
        fields=(c['key'],c['value'],c['sentence'])
        if any(' '+name+' ' in ' '+norm(f)+' ' for f in fields for name in aliases):
            values.append((i,fields))
    return tuple(values)


def classify(left,right,aliases,norm):
    a=visible(left,aliases,norm)
    b=visible(right,aliases,norm)
    if a is None or b is None:return 'unknown'
    if a==b:return 'fixed' if a else 'absent'
    if [z[1] for z in a]==[z[1] for z in b]:return 'moved'
    return 'changed'


def annotate(v,tasks,rows,events):
    it=iter(events)
    for r in rows:
        p=r['problem']
        q,gold=tasks[p]
        aliases={v.norm(s) for s in gold}
        board=r['waves'][-1]['board']
        links={(w['wave'],a['reader']):a['triggers'] for w in r['waves'] for a in w['readers']}
        for i,card in enumerate(board):
            event=next(it)
            assert p==event[0]
            if not event[2]:continue
            direct=board[:i]+board[i+1:]
            hard=v.edit(board,links,i,True)[0]
            r0=v.replay46(r,q,i,False)[0]
            rd=v.replay46(r,q,i,True)[0]
            assert direct!=hard and event[3]==(r0!=rd)
            for j,(left,right) in enumerate([(direct,hard),(r0,rd)]):
                if left==right:continue
                tag=classify(left,right,aliases,v.norm)
                val,gate,ctx,raw,switch=event[-1][j]
                if tag in ('fixed','absent','moved'):
                    assert not switch and not gate
                    g.near(ctx,val)
                if not event[1] and tag=='absent':assert val==0
                yield p,j,event[1],tag,val,raw,switch,event[4]
    assert next(it,None) is None


def summarize(rows):
    out={}
    for j,mode in enumerate(g.NAMES[:2]):
        out[mode]={}
        for binary,label in ((True,'binary'),(False,'span')):
            items=[r for r in rows if r[1]==j and r[2]==binary]
            results={}
            for group in ('all','fixed','absent','moved','changed','unknown'):
                sub=[r for r in items if group=='all' or r[3]==group]
                results[group]=dict(n=len(sub),observed=g.basic([r[4] for r in sub]),no_gate=g.basic([r[5] for r in sub]),
                                switch=sum(r[6] for r in sub),changed_questions=len({r[0] for r in sub if r[4]}),
                                deep=sum(r[7] for r in sub),deep_changed=sum(r[7] and r[4]!=0 for r in sub))
            out[mode][label]=results
    return out


def main(ds,k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    assert ds in PIN and Path.cwd()==R/ds and k in range(3,4 if ds=='wiki' else 6)
    runtime=SHA(Path('runtime.sha256'))
    assert runtime==PIN[ds] and SHA(J/'audit50/shadow.py')==SHADOW
    src=Path('train/verify_train.py')
    spec=importlib.util.spec_from_file_location('ver',src)
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    tasks,_=v.sources()
    assert len(tasks)==128 and bool(v.BINARY46)==(ds=='wiki')
    result=dict(script=SHA(HERE),parent=GATE,verifier=SHA(src),runtime=runtime,training_only=True,
                dataset=ds,scope='Lexical strata on cascades only, no generation.',
                binary_questions=sum(int(v.BINARY46 and len(g)==1 and v.norm(g[0]) in ('yes','no')) for q,g in tasks.values()),
                runs={},seeds=[])
    all_events=[]
    once=[]
    for s in range(1,k+1):
        first=None
        per=[]
        for arm in ARMS:
            head=f'{arm}-s{s}'
            path=J/f'fit50/verified/{ds}/{head}.json'
            pin=SHA(path)
            proof=read(path,pin)
            assert proof['runtime']==runtime and proof['backend']=='trainer_union50' and not proof['review']
            assert proof['rollouts']==512 and proof['optimizer_steps']==64 and proof['run']==head and proof['dataset']==ds
            assert proof['caps']==([32,16] if ds=='wiki' else [64,32])
            events=[]
            pins=[]
            for step in range(1,9):
                home=Path.cwd()/f'results/clean_train/{head}/update_{step}'
                def get(n):
                    path=home/(n+'.json')
                    return read(path,proof['files'][path.relative_to(Path.cwd()).as_posix()])
                info=get('summary')
                assert info['arm']==arm and info['step']==step and info['seed_index']==s
                rows=get('rollout')['rows']
                scores=get('scores')
                out=get('advantages')['outputs']
                assert len(rows)==64 and len(set(row['problem'] for row in rows))==16
                assert info['questions']==list(tasks)[16*(step-1):16*step]
                ref=J/f'audit50/shadow-{ds}-{head}-{step}.json'
                pins.append(SHA(ref))
                archive=read(ref,pins[-1])
                assert archive['runtime']==runtime and archive['script']==SHADOW
                assert archive['union_sha256']==scores['scoring']['union_sha256'] and archive['source']==SHA(home/'summary.json')
                block=list(g.batch(v,tasks,prompts,rows,scores,out,arm))
                g.compare(g.tally(block),archive)
                block=list(annotate(v,tasks,rows,block))
                if step==1:
                    if first is None:first=block
                    else:assert block==first
                if step!=1 or arm==ARMS[0]:per.extend(block)
                events.extend(block)
            assert SHA(path)==pin
            all_events.extend(events)
            result['runs'][head]=dict(receipt=pin,shadows=pins,summary=summarize(events))
        once.extend(per)
        result['seeds'].append(dict(first=summarize(first),once=summarize(per)))
    assert not (J/'STOP').exists()
    result.update(all=summarize(all_events),common_once=summarize(once))
    return result


if __name__=='__main__':print(json.dumps(main(sys.argv[1],int(sys.argv[2])),sort_keys=True,allow_nan=False))
