"""Five common initial MuSiQue batches. Only paired first-step exposure, not training outcomes."""
from collections import Counter,defaultdict
from hashlib import sha256
from math import fsum,isfinite
from pathlib import Path
import os,json,sys
J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46/fit50/musique')
A=('F-CS','S','R0','RD')
METRICS=('X','Y','I')
sha=lambda p:sha256(p.read_bytes()).hexdigest()

def moments(rows):
    assert len(rows)>1
    return dict(mean=fsum(rows)/len(rows),positive=sum(x>0 for x in rows),
                negative=sum(x<0 for x in rows),nonzero=sum(x!=0 for x in rows),
                leave_question=[(fsum(rows)-v)/(len(rows)-1) for v in (max(rows),min(rows))])

def summarize(data,k):
    qs=Counter(q for q,s,x in data)
    assert len(qs)==16 and set(qs.values())=={4*k}
    seeds=Counter((q,s) for q,s,x in data)
    assert len(seeds)==16*k and set(seeds.values())=={4}
    result=dict(questions=len(qs),episodes=len(data),empty=sum(not x for q,s,x in data),
                roots=sum(len(x) for q,s,x in data),metrics={})
    for i,key in enumerate(METRICS):
        grouped=defaultdict(list);by=defaultdict(set);x=[];mag=[];hits=0
        for q,seed,posts in data:
            row=[r[i] for r in posts]
            assert all(isfinite(t) for t in row)
            x.extend(row)
            n=len(row) or 1
            grouped[q].append(fsum(row)/n)
            mag.append(fsum(map(abs,row))/n)
            if any(row):by[q].add(seed);hits+=1
        hit=Counter(len(by[q]) for q in qs)
        result['metrics'][key]=dict(moments([fsum(grouped[q])/len(grouped[q]) for q in qs]),
            abs_mean=fsum(mag)/len(data),changed=sum(t!=0 for t in x),
            total=fsum(x),mass=fsum(map(abs,x)),max_abs=max(map(abs,x),default=0),
            episodes_changed=hits,questions_by_seed_hits=[hit[i] for i in range(k+1)])
    return result

def sample(p,seed):
    path=J/f'audit50/paired-musique-s{seed}.json'
    pin=sha(path)
    cert=json.loads(path.read_bytes())
    assert cert['passed'] and cert['same_union'] and cert['same_initial_weights'] and not cert['violations']
    assert cert['dataset']=='musique' and cert['seed_index']==seed and cert['stage']=='completed'
    first={};obs=[];baseline=None;rowref=None;global_init=[]
    for arm in A:
        f=R/f'results/clean_train/{arm}-s{seed}/update_1/summary.json'
        first[arm]=sha(f)
        info,rows,scores,actions=p.load_committed('musique',arm,seed)
        assert sha(f)==first[arm] and scores['scoring']['union_sha256']==cert['union_sha256']
        global_init.append(info['before']['weights'])
        q=info['questions'];assert len(q)==len(set(q))==16
        summary=[(r['problem'],r['episode'],r['waves'][-1]['board']) for r in rows]
        if rowref is None:rowref=(q,summary)
        assert (q,summary)==rowref
        raw=[{k:v for k,v in t.items() if k!='advantage'} for t in actions]
        if baseline is None:baseline=raw
        assert raw==baseline
        obs.append([t['advantage'] for t in actions])
    assert len(set(global_init))==1
    q,summary=rowref
    by_ep={e:t for t,e,b in summary}
    assert len(by_ep)==64 and Counter(by_ep.values())==Counter({x:4 for x in q})
    slots={(e,c['wave'],c['reader']) for t,e,b in summary for c in b}
    posts={}
    for row,(a,b,u,z) in zip(baseline,zip(*obs,strict=True),strict=True):
        ep=row['episode'];assert row['problem']==by_ep[ep]
        key=(ep,row.get('wave'),row.get('reader'))
        x,y=b-a,z-u
        if key in slots:
            assert key not in posts
            posts[key]=(x,y,y-x)
        else:assert x==y==0
    assert set(posts)==slots
    data=[(t,seed,[posts[e,c['wave'],c['reader']] for c in board]) for t,e,board in summary]
    result=summarize(data,1)
    for letter,name in zip(METRICS,('F_CS_vs_S','R0_vs_RD')):
        h=cert[name]['advantages']['all']
        v=result['metrics'][letter]
        assert h['n']==len(baseline) and h['changed']==v['changed']
        assert all(h[old]==v[new] for old,new in [('sum_abs','mass'),('sum_signed','total'),('max_abs','max_abs')])
        assert v['questions_by_seed_hits'][1]==h['affected_questions']
    assert sha(path)==pin
    return q,data,dict(paired=pin,summary=first,stats=result,initial=global_init[0])

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==R and not (J/'STOP').exists()
    source=J/'audit50'
    assert sha(source/'paired50.py')=='d51df2a410d262e2e572d5476463b3df49b7a16b2a1c817772ca95295c0c8bd9'
    assert sha(source/'drift.py')=='09579180610a7e1b3cfc02ff0e96ac3cc5b700ab3c894b62d9a61bf3a59f5e06'
    sys.path.insert(0,str(source))
    import paired50 as p
    assert Path(p.__file__).resolve()==source/'paired50.py' and Path(p.drift.__file__).resolve()==source/'drift.py'
    parts=[sample(p,s) for s in range(1,6)]
    assert all(q==parts[0][0] for q,d,r in parts) and len({r['initial'] for q,d,r in parts})==1
    assert not (J/'STOP').exists()
    return dict(script=sha(Path(__file__).resolve()),training_only=True,seeds=[r for q,d,r in parts],
                prefixes={str(k):summarize([x for q,d,r in parts[:k] for x in d],k) for k in (3,4,5)})
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
