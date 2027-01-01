"""End-to-end audit with constructed records. Never reads a model or dataset."""
from collections import Counter
from copy import deepcopy
import json
import paired as p
import score
from test_live import Live,STOPS,Tokenizer,ROOT,frozen,examples,Scripted

def reject(fn):
    try:fn()
    except ValueError:return
    raise RuntimeError('malformed archive accepted')

def main():
    api=frozen(ROOT)
    refs,items,_=examples(api)
    for protocol in ('natural','fixed'):
        plan,observations=[],[]
        tally=Counter()
        for idx,item in enumerate(items[:10]):
            engine=Live('reader',predict=Scripted().predict)
            t=item.policy_input()
            view=dict(id=t.id,question=t.question,evidence=list(t.evidence))
            slots=[dict(question=idx,seed=1,rollout=0,wave=w,reader=r,draw=0,cluster=idx)
                for w in range(1,p.END[protocol]) for r in range(16)]
            args=(api,Tokenizer(),STOPS,'reader',(32,16),view,slots,protocol)
            pin=p.digest(dict(schema=1,mode='reader',protocol=protocol,caps=[32,16],stops=STOPS,
                         plan=p.digest(slots),view=p.digest(view),read_wave=p.END[protocol]))
            rows,arc=p.block(*args,commitment=pin,engine=engine)
            seal=p.digest(arc)
            saved=json.loads(json.dumps(arc,allow_nan=False))
            back,replay=p.block(*args,commitment=pin,saved=saved,seal=seal)
            assert replay==arc and back==rows
            assert all(x['answers']['factual']==refs[idx][2]['answer'] for x in rows)
            assert len(rows)==len(slots) and set(x['status'] for x in rows)=={'posted','unposted','uncalled'}
            tally.update(x['structure'] for x in rows)
            for r,z in zip(rows,arc['proof']['rows'],strict=True):
                seen={}
                for k in ('factual',*p.RULES):
                    if k not in z['probes']:continue
                    probe=z['probes'][k]
                    assert seen.setdefault(probe['request'],probe['request_id'])==probe['request_id']
                assert len({x['request_id'] for x in z['probes'].values()})==len(seen)+(3 if r['status']=='posted' else 1)
            if idx==0:
                reject(lambda:p.block(*args,commitment='0'*64,saved=saved,seal=seal))
                bad=deepcopy(saved)
                bad['proof']['rows'][0]['probes']['factual']['answer']='tampered'
                reject(lambda:p.block(*args,commitment=pin,saved=bad,seal=seal))
                reject(lambda:p.block(*args,commitment=pin,saved=bad,seal=p.digest(bad)))
                reject(lambda:p.bind(api,dict(view,answers=['secret'])))
                reject(lambda:p.validate(slots+slots[:1],protocol))
                reject(lambda:p.validate([dict(slots[0],reader=16)],protocol))
            plan.extend(slots)
            observations.extend(rows)
        hp,hr=p.digest(plan),p.digest(observations)
        kwargs=dict(plan_sha256=hp,records_sha256=hr,protocol=protocol,binary_policy=False)
        used=[]
        def labels():
            used.append(1)
            return {i:[v[2]['answer']] for i,v in enumerate(refs[:10])}
        reject(lambda:score.score(plan,observations[:-1],labels,**kwargs))
        assert used==[]
        sums=score.score(plan,observations,labels,**kwargs)
        assert used==[1] and sums['em_bridge']['original_boards']==10
        print('simulated',protocol,hp,hr,'positions',len(plan),dict(tally))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('need assertions')
    main()
