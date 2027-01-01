"""Exploratory, CPU only. Frozen proposals; no new calls or model changes."""
from collections import Counter,defaultdict
import os,json,sys,importlib.util
from hashlib import sha256
from functools import lru_cache
from pathlib import Path
from math import fsum,exp
R=Path('/dev/shm/arr_swarm_extend46')
J=Path('/workspace/arr_swarm/rounds/extend46')
ARCHIVE='e976831abbda3ba8bb0c94e8af844b647e7c0f989e9d449937604b43fd67ba11'
LEX='736544396cbaaa8eb26619786ec5ebfeb83762cee93cd7303ce4c7fa1311d6ea'
POLICIES=('root','one','full','hand','paragraph','sentence')
def load(path,pin):
    assert path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin
    spec=importlib.util.spec_from_file_location(path.stem,path)
    u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    return u

def permitted(wave,origin,masks,rule):
    if wave<=origin or rule=='root':return False
    if rule=='one':return wave==origin+1
    if rule=='full':return True
    if rule not in POLICIES:raise ValueError(rule)
    return any(rule in flags for flags in masks.values())

def replay(v,d,q,row,i,parents,repair,rule):
    b=row['waves'][-1]['board']
    slots={d.slot(c):j for j,c in enumerate(b)}
    assert len(slots)==len(b)
    root=d.slot(b[i])
    previous=[];out=[]
    hands=v.hands_for(q) if repair else None
    for layer in row['waves']:
        wave=layer['wave'];accepted=[]
        for r in layer['readers']:
            reader=r['reader'];k=(wave,reader)
            if k==root:continue
            active=wave==1 or any(c['reader']!=reader and c['value'] in r['triggers'] for c in previous)
            if k in slots:
                j=slots[k]
                if active or not permitted(wave,root[0],parents[j],rule):accepted.append(b[j])
            elif repair and k>root and active and r['check'] in d.DUPLICATES:
                state,c=v.card(r['call']['text'],reader,hands[reader],q['evidence'],out,accepted)
                if state=='posted':accepted.append(dict(c,wave=wave,share=reader))
        out.extend(accepted)
        previous=accepted
    return out

def measure(d,cat,base,b,i,short,full,new):
    x=d.visible(new);z=d.visible(short);y=d.visible(full)
    why='same' if x==y==z else 'short' if x==z else 'full' if x==y else 'other'
    before,after=cat.value(short,cat.views[z]),cat.value(full,cat.views[y])
    k=why
    if x==z:score=before
    elif x==y:score=after
    else:
        k,score=cat.lookup(new)
        if score is None and not any(cat.gate(new)):score=0.;k='off'
    slots={d.slot(c) for c in new}
    original={d.slot(c) for c in b}
    assert len(slots)==len(new) and d.slot(b[i]) not in slots
    lost=original-slots-{d.slot(b[i])}
    later={x for x in lost if x[0]>b[i]['wave']+1}
    assert all(j[0]>b[i]['wave'] for j in lost)
    t=Counter(roots=1,lost=len(lost),affected=int(bool(lost)),deep=int(bool(later)),
              later=len(later),inserted=len(slots-original),unresolved=int(score is None),
              differs_short=int(x!=z),differs_full=int(x!=y),original_signal=int(base-before!=base-after))
    t['text_'+why]=1;t['source_'+k]=1
    if score is not None:
        diff=base-score
        for label,other in [('short',before),('full',after)]:
            t['changed_'+label]=int(diff!=base-other)
            t['large_'+label]=int(abs(diff-(base-other))>.001)
            t['flip_'+label]=int(diff*(base-other)<0)
    return t

def binary(v,gold):
    return len(gold)==1 and v.norm(gold[0]) in {'yes','no'}

def batch(v,d,lex,norm,tasks,pc,rows,scores,arm,keep,bins,qs):
    bank=scores['scoring'];idx=bank['union_index']
    n,tail=0,len(idx['D']);cats={};events=[]
    for j,row in enumerate(rows):
        key=row['problem'];q,gold=tasks[key]
        if key not in cats:
            class Both(d.Catalog):
                def gate(self,board):
                    return (True,) if self.binary else super().gate(board)
            cat=Both(v,pc,q,gold,bank['union_calls'])
            cat.binary=binary(v,gold)
            if cat.binary:assert len(cat.aliases)==1
            cats[key]=cat
        cat=cats[key]
        board=row['waves'][-1]['board']
        graph,links=lex.dag(v,norm,q,row,board)
        assert idx['D'][n]==idx['H'][n]==idx['P'][n]==idx['G'][j]
        cat.add(board,idx['G'][j])
        base=cat.value(board,idx['G'][j])
        assert base==scores['factual'][row['episode']][int(not cat.binary)]
        n+=1
        for i,root in enumerate(board):
            direct=board[:i]+board[i+1:]
            hard=v.edit(board,links,i,True)[0]
            r0=v.replay46(row,q,i,False)[0]
            rd=v.replay46(row,q,i,True)[0]
            for cards,ks in [(direct,idx['D'][n]),(hard,idx['H'][n]),(r0,idx['P'][n]),(rd,idx['P'][tail if rd!=r0 else n])]:
                cat.add(cards,ks)
            tail+=int(rd!=r0);n+=1
            events.append((q,key,row,cat,graph,base,board,i,direct,hard,r0,rd))
    assert n==len(idx['D'])==len(idx['H']) and tail==len(idx['P']) and len(idx['G'])==len(rows)==64
    for q,key,row,cat,graph,base,b,i,direct,hard,r0,rd in events:
        for repair,short,full,label in [(False,direct,hard,'fixed'),(True,r0,rd,'recheck')]:
            # Before the first extra erasure, all three history-dependent rules have the same prefix.
            # Equal endpoint boards therefore leave every more conservative policy unchanged.
            variants={'root':short,'full':full}
            if short==full:
                variants.update({rule:short for rule in POLICIES})
            else:
                for rule in POLICIES:
                    proposal=replay(v,d,q,row,i,graph,repair,rule)
                    if rule in variants:assert variants[rule]==proposal
                    if rule=='one':assert proposal==d.replay(v,row,q,i,repair,1)
                    variants[rule]=proposal
            if not repair:
                def slots(rule):return {d.slot(c) for c in variants[rule]}
                assert slots('full')<=slots('hand')<=slots('paragraph')<=slots('sentence')<=slots('root')
            for rule in POLICIES:
                if short==full and rule!='root':counts=base_counts
                else:counts=measure(d,cat,base,b,i,short,full,variants[rule])
                if rule=='root':base_counts=counts
                for scope in (['all','collapse'] if keep else ['all'])+['binary' if cat.binary else 'other']:
                    id=(scope,label,rule)
                    bins[id].update(counts)
                    if counts['affected']:qs[id,'affected'].add(key)
                    if counts['deep']:qs[id,'deep'].add(key)
                    if counts['unresolved']:qs[id,'unresolved'].add(key)
                    if counts['changed_short']:qs[id,'changed_short'].add(key)
                    if counts['changed_full']:qs[id,'changed_full'].add(key)

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    a=load(R/'archive91.gg3qj3/archive91.py',ARCHIVE)
    lex=load(R/'paths92.toUqTp/paths92.py',LEX)
    g=a.module(J/'audit61/groups8.py',a.GROUP)
    W=R/'fit50/wiki'
    runtime='b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6'
    ver='de01b5bf37744743818f2f0a475b13e3372d3417ed3d9c55ae921cc4bafcdc35'
    train='047411f3db1f306ff63237170212d6412cbf173e7e270a0da262c246e8801055'
    assert g.sha(W/'runtime.sha256')==runtime and W==Path.cwd()
    v=a.module(W/'train/verify_train.py',ver)
    tasks,_=v.sources()
    d=a.module(J/'audit63/depth63.py',a.DEPTH)
    assert v.BINARY46 and g.sha(W/'plan/clean/train.inputs.jsonl')==train and len(tasks)==128
    anchor='3dcb385ad61edf4b547caa2a26317b6a6edffa8984c31aeee885ee403de14ecb'
    scan=g.read(R/'storage93.wCzrMs/files93.json',anchor)['runs']
    pins={f'{arm}-s{k}':scan[f'wiki/{arm}-s{k}']['receipt'] for arm in ('F-CS','R0','RD','S') for k in range(1,4)}
    assert len(set(pins.values()))==len(pins)==12
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    pc=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    norm=lru_cache(maxsize=16384)(v.norm)
    bins=defaultdict(Counter);qs=defaultdict(set)
    first={}
    for run,pin in sorted(pins.items()):
        arm,seed=run.rsplit('-s',1)
        ref=g.read(J/f'fit50/verified/wiki/{run}.json',pin)
        assert (ref['dataset'],ref['run'],ref['runtime'],ref['caps'])==('wiki',run,runtime,[32,16])
        assert not ref['review'] and ref['backend']=='trainer_union50' and ref['rollouts']==512 and ref['optimizer_steps']==64
        assert g.sha(W/'checks'/(run+'.json'))==ref['report']
        for u in range(1,9):
            assert not (J/'STOP').exists()
            def read(kind):
                p=f'results/clean_train/{run}/update_{u}/{kind}.json'
                return g.read(W/p,ref['files'][p])
            rows=read('rollout')['rows']
            assert [(x['problem'],x['replicate']) for x in rows]==[(p,j) for p in list(tasks)[16*(u-1):16*u] for j in range(4)]
            if u==1:
                sig=([g.digest(a.projected(row)) for row in rows],ref['union_sha256'])
                assert first.setdefault(seed,sig)==sig
            batch(v,d,lex,norm,tasks,pc,rows,read('scores'),arm,u>1 or arm=='F-CS',bins,qs)
        assert g.sha(J/f'fit50/verified/wiki/{run}.json')==pin
        print('checked',run,file=sys.stderr,flush=True)
    assert len(bins)==48
    out={}
    for id,c in sorted(bins.items()):
        name='/'.join(id)
        assert c['roots']>0
        out[name]=dict(counts=c,questions={k:len(qs[id,k]) for k in ['affected','deep','unresolved','changed_short','changed_full']})
    assert not (J/'STOP').exists()
    return dict(script=g.sha(Path(__file__)),archive=ARCHIVE,lex=LEX,pins=pins,scan=anchor,train=train,runtime=runtime,ver=ver,depth=a.DEPTH,groups=a.GROUP,
                dataset='wiki',training_only=True,scope='Static candidate erasure. No new scores, no parameter updates.',table=out)
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
