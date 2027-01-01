"""Training-only per-post additivity audit adapted from gate74.py and paired score accounting for four fit50 arms on registered trajectories.
Private input, anonymous output. Never issue a model call or write any model state.
"""
from pathlib import Path
from hashlib import sha256
from math import fsum,isclose,exp
from collections import Counter
import json,sys,os,importlib.util

J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46/fit50')
PIN={'wiki':'b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6',
     'musique':'8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'}
SHADOW='29740bfe508206f6cbd32b43aa0239062ffb6ae229b0efe743a51dcf403fbcc5'
ARMS=('F-CS','S','R0','RD')
NAMES=('S_vs_FCS','RD_vs_R0','interaction')
SHA=lambda f:sha256(f.read_bytes()).hexdigest()


def read(f,h):
    assert f.resolve()==f
    data=f.read_bytes()
    assert sha256(data).hexdigest()==h
    return json.loads(data)


def near(x,y):
    assert isclose(x,y,rel_tol=1e-12,abs_tol=1e-12),(x,y)


def component(left,right):
    """left/right are (alias mask, measured probabilities) in the same order.
    Take half of each sequential decomposition of the product difference.
    """
    a,p=left
    b,q=right
    terms=list(zip(a,p,b,q,strict=True))
    gate=fsum((g-h)*(x+y)/2 for g,x,h,y in terms)
    context=fsum((g+h)*(x-y)/2 for g,x,h,y in terms)
    raw=sum(p)-sum(q)
    if a==b:assert gate==0
    return gate,context,raw


def credit(factual,post):
    return factual-sum(x for g,x in zip(*post,strict=True) if g)


def evaluate(factual,views):
    d,h,r0,rd=views
    vals=[credit(factual,s) for s in views]
    a,b,u,z=vals
    x,y=b-a,z-u
    answer=[]
    for l,r,c in [(d,h,x),(r0,rd,y)]:
        gate,ctx,ungated=component(l,r)
        near(gate+ctx,c)
        answer.append((c,gate,ctx,ungated,l[0]!=r[0]))
    first,second=answer
    interaction=tuple(second[i]-first[i] for i in range(4))
    near(interaction[0],interaction[1]+interaction[2])
    answer.append((*interaction,first[4] or second[4]))
    return vals,tuple(answer)


parts=('unaffected','cascade_only','same_slots','different_slots','rescue')
modes=('fixed_all','readmission_only','depth_only','both')

def equal_bags(boards,attr=None):
    # I = s(R0) + s(H) - s(RD) - s(D). An additive per-post score
    # cannot distinguish the two sums if these multisets coincide.
    d,h,r,rd=boards
    def count(group):
        return Counter(json.dumps(c if attr is None else c[attr],sort_keys=True,allow_nan=False)
                       for b in group for c in b)
    return count((r,h))==count((rd,d))

def gate_type(masks):
    d,h,r,rd=masks
    return modes[int(d!=r or h!=rd)+2*int(d!=h or r!=rd)]

def extra(boards,logs,saved,masks,effects,n):
    d,h,r,rd=boards
    t0,td=logs
    obs,gate,ctx,ungated,switched=effects[2]
    group=gate_type(masks)
    assert switched==(group in modes[2:])
    if group==modes[0]:assert gate==0
    same=None
    if d==h:part=parts[0]
    elif d==r and h==rd:part=parts[1]
    elif saved:part=parts[4]
    elif t0['inserted']!=td['inserted']:part=parts[3]
    else:
        part=parts[2]
        assert t0['inserted']
        def inserted(cards,log):
            lookup={(c['wave'],c['reader']):c for c in cards}
            assert len(lookup)==len(cards)
            return [lookup[tuple(loc)] for loc in log['inserted']]
        same=inserted(r,t0)==inserted(rd,td)
    if part in parts[:2]:
        assert obs==gate==ctx==ungated==0
        exact=value=True
    else:
        exact=equal_bags(boards)
        value=equal_bags(boards,'value')
        assert not exact or value
    return dict(n=n,obs=obs,gate=gate,ctx=ctx,no_gate=ungated,part=part,mask=group,
                exact=exact,value=value,same_insert=same)

def stats(rows,size):
    assert size>0
    def mean(k,absolute=False):
        return fsum((abs(x[k]) if absolute else x[k])/x['n'] for x in rows)/size
    a=dict(roots=len(rows),positive=sum(x['obs']>0 for x in rows),negative=sum(x['obs']<0 for x in rows),
           changed=sum(x['obs']!=0 for x in rows),above=sum(abs(x['obs'])>.001 for x in rows),
           exact=sum(x['exact'] for x in rows),value=sum(x['value'] for x in rows),
           same_insert=sum(x['same_insert'] is True for x in rows),
           switched_sign=sum(x['obs']*x['no_gate']<0 for x in rows))
    for k in ('obs','gate','ctx','no_gate'):
        a[k]=dict(mean=mean(k),abs_mean=mean(k,True),sum_signed=fsum(x[k] for x in rows),
                  sum_abs=fsum(abs(x[k]) for x in rows))
    for k in ('mean','sum_signed'):near(a['obs'][k],a['gate'][k]+a['ctx'][k])
    return a

def group(rows,size):
    def take(f):return stats([x for x in rows if f(x)],size)
    return dict(episodes=size,total=stats(rows,size),
                parts={p:take(lambda x:x['part']==p) for p in parts},
                same_mask={m:take(lambda x:x['part']==parts[2] and x['mask']==m) for m in modes},
                balanced=take(lambda x:x['exact']),unbalanced=take(lambda x:not x['exact']),
                identical_inserts=take(lambda x:x['part']==parts[2] and x['same_insert']))

def batch(v,tasks,prompts,rows,scores,outputs,arm):
    table=scores['scoring']['union_calls']
    idx=scores['scoring']['union_index']
    pos,tail=0,len(idx['D'])
    observed={(x['episode'],x.get('wave'),x.get('reader')):x['advantage'] for x in outputs}
    for j,r in enumerate(rows):
        p=r['problem']
        q,gold=tasks[p]
        groups=[set(map(v.norm,aliases)) for aliases in prompts.aliases(gold)]
        binary=v.BINARY46 and len(gold)==1 and v.norm(gold[0]) in ('yes','no')
        def view(cards,keys):
            present={v.norm(c['value']) for c in cards}
            mask=tuple(bool(binary or group&present) for group in groups)
            probs=tuple(exp(fsum(table[n]['tokens'])) for n in keys)
            assert len(groups)==len(keys) and all(0<=t<=1 for t in probs)
            return mask,probs
        board=r['waves'][-1]['board']
        links={(w['wave'],a['reader']):a['triggers'] for w in r['waves'] for a in w['readers']}
        assert idx['D'][pos]==idx['H'][pos]==idx['P'][pos]==idx['G'][j]
        base=-credit(0,view(board,idx['G'][j]))
        assert base==scores['factual'][r['episode']][int(not binary)]
        pos+=1
        for i,card in enumerate(board):
            direct=board[:i]+board[i+1:]
            hard=v.edit(board,links,i,True)[0]
            r0,t0=v.replay46(r,q,i,False)
            rd,trace=v.replay46(r,q,i,True)
            added=r0!=rd
            cascade=direct!=hard
            assert not added or cascade
            saved=len(rd)-len(trace['inserted'])-len(hard)
            assert saved>=0
            views=[view(direct,idx['D'][pos]),view(hard,idx['H'][pos]),
                   view(r0,idx['P'][pos]),view(rd,idx['P'][tail if added else pos])]
            credits,effects=evaluate(base,views)
            assert observed[r['episode'],card['wave'],card['reader']]==credits[ARMS.index(arm)]
            if not cascade:assert all(not any(e) for e in effects)
            if binary:assert all(z[1]==0 and not z[4] for z in effects)
            deep=any(c not in hard and c['wave']>card['wave']+1 for c in board)
            record=extra((direct,hard,r0,rd),(t0,trace),saved,[x[0] for x in views],effects,len(board))
            yield (p,binary,cascade,added,deep,saved,effects),record
            tail+=int(added)
            pos+=1
    assert pos==len(idx['D'])==len(idx['H']) and tail==len(idx['P']) and len(rows)==len(idx['G'])==64


def basic(x):
    return dict(changed=sum(t!=0 for t in x),gt_1em3=sum(abs(t)>.001 for t in x),
                sum_abs=fsum(map(abs,x)),sum_signed=fsum(x))


def tally(batch):
    out=dict(roots=len(batch),hard=sum(x[2] for x in batch),rd=sum(x[3] for x in batch),
             deep=sum(x[4] for x in batch),saved=sum(x[5] for x in batch),
             rescued=sum(bool(x[5]) for x in batch))
    for i,k in enumerate(NAMES):
        rows=[x[-1][i] for x in batch]
        own=[r[0] for r in rows]
        gated=[r[0] for r in rows if r[4]]
        same=[r[0] for r in rows if not r[4]]
        out[k]=dict(observed=basic(own),changed_gate=basic(gated),fixed_gate=basic(same),
                    switched=len(gated),gate=basic([r[1] for r in rows]),
                    context=basic([r[2] for r in rows]),no_gate=basic([r[3] for r in rows]),
                    opposite=sum(r[0]*r[3]<0 for r in rows),
                    double_large_opposite=sum(r[0]*r[3]<0 and min(abs(r[0]),abs(r[3]))>.001 for r in rows),
                    hidden_gt=sum(r[0]==0 and abs(r[3])>.001 for r in rows),
                    affected_questions=len({x[0] for x in batch if x[-1][i][0]}),
                    switch_questions=len({x[0] for x in batch if x[-1][i][4]}))
    return out


def compare(metrics,ref):
    for local,old in [('roots','roots'),('hard','hard_cascades'),('rd','repaired_cascades'),
                      ('saved','saved_original_descendants'),('rescued','roots_with_rescue')]:
        assert metrics[local]==ref['counts'].get(old,0)
    for k in NAMES:
        old=ref['contrasts'][k]
        for key,n in metrics[k]['observed'].items():assert n==old[key]
        assert metrics[k]['affected_questions']==old['affected_questions']


def main(ds,k):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    assert ds=='musique' and Path.cwd()==R/ds and k in (4,5)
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
    result=dict(script=SHA(Path(__file__).resolve()),verifier=SHA(src),runtime=runtime,training_only=True,
                dataset=ds,scope='Credit score decomposition on cached training requests, no model rerun.',
                binary_questions=sum(int(v.BINARY46 and len(g)==1 and v.norm(g[0]) in ('yes','no')) for q,g in tasks.values()),
                runs={},seeds={})
    all_events=[]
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
                assert len(rows)==64 and Counter(row['problem'] for row in rows)==Counter({p:4 for p in info['questions']})
                assert info['questions']==list(tasks)[16*(step-1):16*step]
                ref=J/f'audit50/shadow-{ds}-{head}-{step}.json'
                pins.append(SHA(ref))
                archive=read(ref,pins[-1])
                assert archive['runtime']==runtime and archive['script']==SHADOW
                assert archive['union_sha256']==scores['scoring']['union_sha256'] and archive['source']==SHA(home/'summary.json')
                old,block=zip(*batch(v,tasks,prompts,rows,scores,out,arm),strict=True)
                compare(tally(old),archive)
                if step==1:
                    if first is None:first=block
                    else:assert block==first
                per.extend(block)
                events.extend(block)
            assert SHA(path)==pin
            all_events.extend(events)
            result['runs'][head]=dict(receipt=pin,shadows=pins,stats=group(events,512))
        result['seeds'][str(s)]=group(per,2048)
    assert not (J/'STOP').exists()
    result.update(pooled=group(all_events,k*2048))
    return result


if __name__=='__main__':print(json.dumps(main(sys.argv[1],int(sys.argv[2])),sort_keys=True,allow_nan=False))
