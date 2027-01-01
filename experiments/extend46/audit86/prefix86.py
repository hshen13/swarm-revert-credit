"""Read-only training diagnostics on the 46 completed runs at scan 86."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
import sys,math,json,os,subprocess,importlib.util
J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46')
SCAN='bcf2b2164ef0936272f312fd16548343281344188342db27b5ba51422c812109'
PINS={'musique':'8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9',
      'wiki':'b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6',
      'hotpot':'667b2179f8e089cc95d503b9d7f22a6528eb5efbe632a8545f2223460fa2e0c7'}
def h(path):return sha256(path.read_bytes()).hexdigest()
def read(path,pin):
    assert path.resolve()==path
    b=path.read_bytes()
    assert sha256(b).hexdigest()==pin
    return json.loads(b)

def prefixes(seq):
    assert len(seq)==len(set(seq)) and all(seq)
    return tuple((i,j) for i,s in enumerate(seq) for j,t in enumerate(seq) if len(s)<len(t) and t[:len(s)]==s)

def filtered(seq,eligible,tokenlogs):
    assert len(seq)==len(eligible)==len(tokenlogs)>0
    assert all(len(s)==len(x) and all(math.isfinite(z) and z<=1e-6 for z in x) for s,x in zip(seq,tokenlogs))
    pairs=prefixes(seq)
    probs=[math.exp(math.fsum(t)) for t in tokenlogs]
    vals=[];alt=[];info=[]
    for mask in ([True]*len(seq),eligible):
        both=[(i,j) for i,j in pairs if mask[i] and mask[j]]
        drop={j for i,j in both}
        vals.append(sum(p for p,ok in zip(probs,mask) if ok))
        alt.append(sum(p for i,p in enumerate(probs) if mask[i] and i not in drop))
        gap=max((abs(a-b) for i,j in both for a,b in zip(tokenlogs[i],tokenlogs[j])),default=0.)
        info.append((len(drop),gap))
    return vals,alt,info

def measure(a,b):
    return dict(n=1,active=int(a!=0),negative=int(a<0),changed=int(a!=b),flip=int(a*b<0),
                lost=int(bool(a) and not b),gained=int(not a and bool(b)),l1=abs(a),diff=abs(a-b))

def add(t,tag,fields):
    t.update({tag+'_'+k:v for k,v in fields.items()})

def process(v,pc,tasks,arm,folder,ref):
    def get(name):
        p=folder/(name+'.json')
        return read(Path.cwd()/p,ref['files'][p.as_posix()])
    rows=get('rollout')['rows'];scores=get('scores');outs=get('advantages')['outputs']
    observed={(x['episode'],x['action']):x['advantage'] for x in outs}
    assert len(observed)==len(outs) and len(rows)==64
    table=scores['scoring']['trainer_calls']
    logps=scores['scoring']['log_scores']
    assert len(table)==len(logps)
    cache=[]
    @lru_cache(None)
    def encoding(label):return tuple(pc.tokenizer.encode('ANSWER: '+label,add_special_tokens=False))
    def calc(q,groups,board):
        ix=len(cache)
        seq=tuple(encoding(aliases[0]) for aliases in groups)
        present={v.norm(c['value']) for c in board}
        eligible=[any(v.norm(a) in present for a in aliases) for aliases in groups]
        logs=[x['tokens'] for x in table[ix]]
        assert [math.fsum(x) for x in logs]==logps[ix]
        orig,alt,info=filtered(seq,eligible,logs)
        if prefixes(seq):
            pref=pc.encode(v.policy_text(q,board,final=True))
            for suffix,c in zip(seq,table[ix],strict=True):
                assert sha256(json.dumps([pref,suffix],separators=(',',':')).encode()).hexdigest()==c['inputs_sha256']
        cache.append((orig,alt,info))
        return orig
    expected,_=v.credit46(arm,rows,tasks,scores,pc,calc)
    assert len(cache)==len(table) and expected==observed
    # The second pass reuses the exact order. P corrections are at the tail.
    shadow=dict(scores,factual={},edits=[dict(e) for e in scores['edits']])
    t=Counter();order=[]
    for r in rows:
        ep=r['episode'];gold=tasks[r['problem']][1]
        binary=v.BINARY46 and len(gold)==1 and v.norm(gold[0]) in ('yes','no')
        pos=int(not binary)
        order.append(('fact',shadow['factual'],ep,pos,scores['factual'][ep]))
        if arm in ('F-GS','F-GP'):continue
        for _ in r['waves'][-1]['board']:order.append(('edit',None,None,pos,None))
    it=iter(shadow['edits']);tail=[]
    for i,(kind,obj,key,pos,value) in enumerate(order):
        if kind!='edit':continue
        e=next(it);corr=e.get('correction') is not None
        tag='unused' if arm=='MATCH' or (arm=='RD' and corr) else 'edit'
        order[i]=(tag,e,'scores',pos,e['scores'])
        if corr:tail.append(('edit' if arm=='RD' else 'unused',e,'correction',pos,e['correction']))
    assert next(it,None) is None
    peaks=Counter()
    for (kind,obj,key,pos,value),(orig,alt,info) in zip(order+tail,cache,strict=True):
        assert orig==value
        obj[key]=alt
        if kind=='unused':continue
        n,gap=info[pos];a,b=orig[pos],alt[pos]
        assert 0<=b<=a and (n or a==b)
        add(t,kind,dict(n=1,over=int(a>1),equal=int(a==1),over_after=int(b>1),over_disjoint=int(a>1 and not n),
                        overlap=int(n>0),drop=n,changed=int(a!=b),shared_log_drift=int(gap!=0)))
        for k,x in [('old',a),('new',b),('drift',gap)]:peaks[kind+'_'+k]=max(peaks[kind+'_'+k],x)
    calls=iter(cache)
    alt,_=v.credit46(arm,rows,tasks,shadow,pc,lambda *args:next(calls)[1])
    assert next(calls,None) is None and set(alt)==set(observed)
    for row in rows:
        ep=row['episode'];gold=tasks[row['problem']][1];answer=row['answer']
        ok=answer is not None and v.norm(answer) in {v.norm(a) for a in gold}
        assert ok==bool(row['em'])
        binary=v.BINARY46 and len(gold)==1 and v.norm(gold[0]) in ('yes','no')
        board=row['waves'][-1]['board']
        wave=min((c['wave'] for c in board if ok and v.norm(answer)==v.norm(c['value'])),default=0)
        target=int(ok and (binary or wave>0))
        last=[x for w in row['waves'] for x in w.get('answerer_samples',())][-1]
        k=ep,last['action']
        a,b=observed[k],alt[k]
        assert a==target-scores['factual'][ep][int(not binary)]
        assert b==target-shadow['factual'][ep][int(not binary)]
        if ok and not binary:t['correct_wave_'+str(wave)]+=1
        t.update(correct=int(ok),correct_binary=int(ok and binary),target=target,
                 target_nonpos=int(target and a<=0),target_zero=int(target and a==0),target_negative=int(target and a<0),
                 target_negative_after=int(target and b<0),target_flip=int(target and a*b<0),
                 other_correct_neg=int(ok and not target and a<0),other_correct_neg_after=int(ok and not target and b<0),
                 other_correct_zero=int(ok and not target and a==0),target_score_zero=int(target and a==1))
        for w in row['waves']:
            for item in w['readers']:
                k=ep,item['call']['action']
                add(t,'post' if item['posted'] else 'silent',measure(observed.pop(k),alt.pop(k)))
            for item in w.get('answerer_samples',()):
                k=ep,item['action'];add(t,'answer',measure(observed.pop(k),alt.pop(k)))
    assert not alt and not observed
    return dict(t),dict(peaks)

def main(ds):
    assert __debug__ and Path.cwd()==R/'fit50'/ds and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert h(Path('runtime.sha256'))==PINS[ds] and not (J/'STOP').exists()
    subprocess.run(['sha256sum','--quiet','-c','runtime.sha256'],check=True)
    spec=importlib.util.spec_from_file_location('ver',Path('train/verify_train.py'))
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    pc=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    tasks,_=v.sources()
    assert len(tasks)==128
    pr=Counter()
    for q,gold in tasks.values():
        groups=pc.aliases(gold)
        seq=tuple(tuple(pc.tokenizer.encode('ANSWER: '+a[0],add_special_tokens=False)) for a in groups)
        pairs=prefixes(seq)
        pr.update(questions=1,aliases=len(gold),sequences=len(seq),pairs=len(pairs),has_prefix=int(bool(pairs)))
    pins=read(R/'storage86.LEHcpe/files86.json',SCAN)['runs'];results={}
    for key,r in sorted(pins.items()):
        if not key.startswith(ds+'/'):continue
        assert not (J/'STOP').exists()
        head=key.split('/')[1]
        proof=J/'fit50/verified'/(key+'.json')
        ref=read(proof,r['receipt'])
        assert ref['runtime']==PINS[ds] and ref['run']==head and ref['dataset']==ds
        arm=head.rsplit('-s',1)[0]
        steps=[];total=Counter();high=Counter()
        for i in range(1,9):
            counts,peak=process(v,pc,tasks,arm,Path('results/clean_train')/head/f'update_{i}',ref)
            total.update(counts)
            for k,x in peak.items():high[k]=max(high[k],x)
            steps.append(dict(counts=counts,peak=peak))
        assert h(proof)==r['receipt'] and total['fact_n']==512
        results[head]=dict(steps=steps,receipt=r['receipt'],total=total,peak=high)
    assert len(results)==dict(musique=28,wiki=18,hotpot=0)[ds]
    return dict(scan=SCAN,script=h(Path(__file__)),dataset=ds,runtime=PINS[ds],prefix=pr,runs=results,
                scope='Frozen training scores only. No inference, held data, parameter changes or new logits.')
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),sort_keys=True,allow_nan=False))
