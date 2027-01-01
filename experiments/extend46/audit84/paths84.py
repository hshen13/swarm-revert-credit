"""Counterfactual training score contrasts under two alias conventions. Never decode."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from math import exp,fsum,isfinite
from itertools import chain
import sys,os,json,importlib.util
J=Path('/workspace/arr_swarm/rounds/extend46')
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
def minimal(seq,mask):
    assert len(seq)==len(mask) and all(seq) and len(seq)==len(set(seq))
    valid={x for x,ok in zip(seq,mask) if ok}
    return [ok and not any(x[:j] in valid for j in range(1,len(x))) for x,ok in zip(seq,mask)]
def score(seq,mask,logs):
    assert len(logs)==len(seq) and all(isfinite(x) and x<=1e-6 for x in logs)
    probs=[exp(x) for x in logs]
    return tuple(sum(x for x,yes in zip(probs,w) if yes) for w in (mask,minimal(seq,mask)))
def contrast(values):
    d,h,r,z=values
    return h-d,z-r,(z-r)-(h-d)
def key(c):return c['wave'],c['reader']
def one(v,r,q,root):
    layer,_=root
    accepted={key(c):c for c in r['waves'][-1]['board']}
    seen=[];hands=v.hands_for(q)
    for t in r['waves']:
        w=t['wave'];added=[]
        for a in t['readers']:
            rd=a['reader'];slot=w,rd
            if slot==root:continue
            trigger=w==1 or any(b['wave']==w-1 and b['reader']!=rd and b['value'] in a['triggers'] for b in seen)
            if a['posted']:
                if w!=layer+1 or trigger:added.append(accepted[slot])
            elif slot>root and trigger and a['check'] in ('duplicate_value','duplicate_pair','duplicate_reader_value'):
                status,c=v.card(a['call']['text'],rd,hands[rd],q['evidence'],seen,added)
                if status=='posted':added.append(dict(c,wave=w,share=rd))
        seen+=added
    return seen
def classify(n,pair,save,depth,view):
    a,b=pair
    return dict(raw=a/n,new=b/n,without=abs(a)/n,after=abs(b)/n,
                delta=abs(a-b)/n,raw_abs=abs(a),new_abs=abs(b),raw_sum=a,new_sum=b,
                raw_n=int(a!=0),new_n=int(b!=0),change=int(a!=b),flip=int(a*b<0),
                activate=int(not a and bool(b)),deactivate=int(bool(a) and not b),
                changed_at_rescue=int(save and a!=b),change_deep=int(depth and a!=b),
                deep_and_raw=int(depth and bool(a)),raw_at_rescue=int(save and bool(a)),
                value=int(view),value_and_raw=int(view and bool(a)),value_and_new=int(view and bool(b)),
                value_and_change=int(view and a!=b),value_and_deep=int(view and depth))
def audit(r,v,pc,tasks,arm,scoring,j,pos,tail,observed):
    board=r['waves'][-1]['board'];n=len(board)
    q,gold=tasks[r['problem']]
    aliases=pc.aliases(gold)
    seq=[tuple(pc.tokenizer.encode('ANSWER: '+a[0],add_special_tokens=False)) for a in aliases]
    overlap=not all(minimal(seq,[True]*len(seq)))
    groups=[set(map(v.norm,a)) for a in aliases]
    answer=v.norm(r['answer']) if r['answer'] is not None else None
    right=answer in set(map(v.norm,gold))
    assert right==bool(r['em'])
    links={(w['wave'],a['reader']):a['triggers'] for w in r['waves'] for a in w['readers']}
    def values(cards):return {v.norm(c['value']) for c in cards}
    def keeps(cards):return right and answer in values(cards)
    def compute(cards,idx):
        present=values(cards)
        return score(seq,[bool(g & present) for g in groups],[fsum(table[k]['tokens']) for k in idx])
    index=scoring['scoring']['union_index'];table=scoring['scoring']['union_calls']
    assert index['D'][pos]==index['H'][pos]==index['P'][pos]==index['G'][j]
    base=compute(board,index['G'][j]);pos+=1
    assert base[0]==scoring['factual'][r['episode']][1]
    u=Counter(boards=1,empty=int(n==0),roots=n,correct=int(right),credited=int(keeps(board)),prefix_board=int(overlap))
    stats=[Counter() for _ in range(3)]
    for i,c in enumerate(board):
        d=board[:i]+board[i+1:];h=v.edit(board,links,i,True)[0]
        p,t=v.replay46(r,q,i,False);z,tz=v.replay46(r,q,i,True)
        cut=c['wave'];last=cut+1
        h1=[b for b in d if b['wave']>last or b in h]
        # Original posts after the next wave survive a one-hop edit.
        # Re-evaluate duplicate admission under that same one-hop prefix.
        late=any(b['wave']>last and b not in z for b in d)
        r1=one(v,r,q,key(c)) if h1!=h or late else z
        if late:
            assert [b for b in r1 if b['wave']<=last]==[b for b in z if b['wave']<=last]
            assert all(b in r1 for b in d if b['wave']>last)
        saved={key(b) for b in d if b not in h and b in z}
        assert len(saved)==len(z)-len(tz['inserted'])-len(h)
        cards=[d,h,p,z]
        v0,v1,v2,v3=map(keeps,cards)
        vh,vr=keeps(h1),keeps(r1)
        deep=h1!=h;repaired=r1!=z
        assert repaired==late and (deep or not repaired)
        u.update(cascade=int(d!=h),rd=int(p!=z),deep=int(deep),rd_deep=int(repaired),saved=len(saved),rescue=int(bool(saved)),
                 prefix_position=int(overlap),root_is_value=int(right and v.norm(c['value'])==answer),
                 h1_deep_loss=int(vh and not v1),r1_deep_loss=int(vr and not v3),
                 h1_deep_gain=int(v1 and not vh),r1_deep_gain=int(v3 and not vr),
                 preserve=int(not v1 and v3),preserve_rescue=int(not v1 and v3 and bool(saved)),
                 preserve_original=int(not v1 and v3 and any(key(b) in saved and v.norm(b['value'])==answer for b in z)),
                 preserve_no_rescue=int(not v1 and v3 and not saved),opposite=int(v1 and not v3),
                 hard_loss=int(v0 and not v1),rd_loss=int(v2 and not v3),rd_gain=int(v3 and not v2),
                 hard_loss_recovered=int(v0 and not v1 and v3),hard_loss_recovered_saved=int(v0 and not v1 and v3 and bool(saved)))
        ks=[index['D'][pos],index['H'][pos],index['P'][pos],index['P'][tail if p!=z else pos]]
        views=[compute(b,k) for b,k in zip(cards,ks)]
        weights=[[base[a]-view[a] for view in views] for a in (0,1)]
        actual=weights[0][('F-CS','S','R0','RD').index(arm)]
        assert observed[r['episode'],c['wave'],c['reader']]==actual
        old,new=map(contrast,weights)
        if not overlap:assert old==new
        if d==h:assert not any(old+new)
        for a,(x,y) in enumerate(zip(old,new)):
            flag=(v0!=v1,v2!=v3,(v0-v1)!=(v2-v3))[a]
            stats[a].update(classify(n,(x,y),bool(saved),(deep,repaired,deep or repaired)[a],flag))
        pos+=1;tail+=p!=z
    return (dict(u),[dict(x) for x in stats]),pos,tail
def reduce(blocks):
    a=Counter();xs=[Counter() for _ in range(3)]
    for u,b in blocks:
        a.update(u)
        for t,p in zip(xs,b):t.update(p)
    return dict(counts=a,contrasts=dict(zip('XYI',xs)))
def pooled(rows):
    x=reduce(chain.from_iterable(rows.values()))
    qs=[reduce(v) for v in rows.values()]
    out={}
    for k in 'XYI':
        out[k]={}
        for name in ['raw','new']:
            means=[q['contrasts'][k][name]/q['counts']['boards'] for q in qs]
            assert len(means)>1
            s=fsum(means)
            loo=[(s-m)/(len(means)-1) for m in means]
            out[k][name]=dict(mean=s/len(means),leave=[min(loo),max(loo)],pos=sum(m>0 for m in means),neg=sum(m<0 for m in means))
    x.update(questions=len(rows),metrics=out)
    return x
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    path=J/'audit61/groups8.py'
    assert path.resolve()==path and sha256(path.read_bytes()).hexdigest()==GPIN
    mod=importlib.util.spec_from_file_location('g',path);g=importlib.util.module_from_spec(mod);mod.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    pc=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    out={};combined=defaultdict(list);seeds={}
    for s in range(1,6):
        per=defaultdict(list);first=None
        for arm in g.ARMS[:4]:
            assert not (J/'STOP').exists()
            proof,pin,updates=g.prove(arm,s);name=proof['run']
            home=g.W/'results/clean_train'/name
            parts=[]
            for step,u in enumerate(updates,1):
                def read(n):
                    p=home/f'update_{step}'/(n+'.json')
                    return g.read(p,proof['files'][p.relative_to(g.W).as_posix()])
                rows=read('rollout')['rows'];scores=read('scores')
                assert scores['arm']==arm and len(rows)==64
                observed={(o['episode'],o['wave'],o['reader']):o['advantage'] for o in read('advantages')['outputs'] if o['reader'] is not None}
                idx=scores['scoring']['union_index'];pos=0;tail=len(idx['D'])
                batch=[]
                for j,r in enumerate(rows):
                    block,pos,tail=audit(r,v,pc,tasks,arm,scores,j,pos,tail,observed)
                    per[r['problem']].append(block);combined[r['problem']].append(block)
                    batch.append(block);parts.append(block)
                assert pos==len(idx['D'])==len(idx['H']) and tail==len(idx['P'])
                if step==1:
                    if first is None:first=batch
                    assert batch==first
            assert len(parts)==512
            out[name]=dict(receipt=pin,**reduce(parts))
        assert len(per)==128 and all(len(x)==16 for x in per.values())
        seeds[s]=pooled(per)
        print('seed',s,'complete',file=sys.stderr,flush=True)
    assert all(len(x)==80 for x in combined.values())
    kept={k:z for k,z in combined.items() if not z[0][0]['prefix_board']}
    assert len(kept)==123
    return dict(script=g.sha(Path(__file__)),runtime=g.RUNTIME,groups=GPIN,training_only=True,runs=out,seeds=seeds,
                all=pooled(combined),excluded=pooled(kept),scope='Static scores and retention of a correct factual answer value. No re-answer or new logits.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
