"""Post hoc optimization of Rerun on a finite task. Count clerk calls, not time."""
import json
from itertools import product
from hashlib import sha256
import fit as f

def edit(context,raw,old,draws):
    before=f.live(context,f.admit(raw))
    after=f.live(context,f.admit(raw[1:]))
    result={}
    recomputed=0
    # Each fixed clerk reads exactly the first ticket, with no access to the rest.
    for agent,tickets in after.items():
        active=tickets[0]
        if agent in before and before[agent][0]==active:
            result[agent]=old[agent]
        else:
            result[agent]=active if draws[agent] else 1-active
            recomputed+=1
    return result,recomputed

def run():
    assert sha256((f.D/'PROTOCOL.md').read_bytes()).hexdigest()==f.PIN
    tally={}
    for context in f.CONTEXTS:
        counts=dict(patterns=0,rerun_calls=0,selective_calls=0,static_report_mismatch=0,selective_mismatch=0)
        for primary,x,y in product([0,1],repeat=3):
            raw=f.candidates(context,primary)
            assert raw[0][0]=='primary'
            orig=f.dispatch(context,f.admit(raw),(x,y))
            out,n=edit(context,raw,orig,(x,y))
            ref=f.dispatch(context,f.admit(raw[1:]),(x,y))
            static={k:v for k,v in orig.items() if k in f.live(context,f.admit(raw[1:]))}
            counts['patterns']+=1
            counts['rerun_calls']+=len(ref)
            counts['selective_calls']+=n
            counts['static_report_mismatch']+=int(static!=ref)
            counts['selective_mismatch']+=int(out!=ref)
            assert out==ref
            for arm,res in [('Rerun',out),('RD',static)]:
                factual,actual,credit,_=f.pattern(context,arm,primary,x,y)
                assert (f.terminal(orig),f.terminal(ref),f.terminal(orig)-f.terminal(res))==(factual,actual,credit)
        tally[context]=counts
    total={k:sum(c[k] for c in tally.values()) for k in counts}
    print(json.dumps(total))
    return dict(scope='Exploratory exhaustive action patterns. Unweighted. The fixed clerk reads only its first ticket. No language models or runtime estimate.',
                contexts=tally,totals=total,source={s:sha256((f.D/s).read_bytes()).hexdigest() for s in ('fit.py','selective.py')})
if __name__=='__main__':
    path=f.D/'selective.json'
    data=run()
    if path.exists():
        assert data==json.loads(path.read_bytes())
    else:
        with path.open('x') as h:json.dump(data,h,indent=2)
