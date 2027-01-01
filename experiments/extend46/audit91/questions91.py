"""Question exposure on the same archived runs. Aggregates only, no scores."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import importlib.util,json,os
P=Path(__file__).resolve().parent/'archive91.py'
if not P.is_file():P=Path('/dev/shm/arr_swarm_extend46/archive91.gg3qj3/archive91.py')
H='e976831abbda3ba8bb0c94e8af844b647e7c0f989e9d449937604b43fd67ba11'
assert __debug__ and P.resolve()==P and sha256(P.read_bytes()).hexdigest()==H
spec=importlib.util.spec_from_file_location('exposure',P)
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
NAMES=('h1','hard','full0','r1','rd','full1','first_I','deep_I','full_I','deep_union','both_I','any_I')
def flags(pat):
    a,b,c,d,e,f=pat
    # Differences (x-y) - (u-v) cancel whenever {x,v} and {y,u} match exactly.
    first=sorted((e,a))!=sorted((d,b))
    deep=sorted((f,b))!=sorted((e,c))
    total=sorted((f,a))!=sorted((d,c))
    return dict(zip(NAMES,(a!=b,b!=c,c!=a,d!=e,e!=f,d!=f,first,deep,total,b!=c or e!=f,
                           first and deep,first or deep),strict=True))
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    orig=u.patterns
    state=defaultdict(Counter)
    scopes=['all','first','after','collapse_first']
    heads={};count=0
    original=u.run
    def run(v,d,g,tasks,run,h,common):
        nonlocal count
        counters=Counter();start=count
        arm,seed=run.rsplit('-s',1)
        def handler(v,d,q,row):
            nonlocal count
            step=(count-start)//64+1
            assert 1<=step<=8
            chosen=['all','first' if step==1 else 'after']
            if step!=1 or arm=='F-CS':chosen.append('collapse_first')
            pos={n:0 for n in NAMES}
            ev=list(orig(v,d,q,row))
            for w,pat,h1,r1 in ev:
                for n,ok in flags(pat).items():
                    pos[n]+=int(ok)
            for t in chosen:
                state[t,'_all'][q['id']]+=1
                for n,x in pos.items():
                    if x:
                        state[t,n][q['id']]+=x
                        state[t,n+'_board'][q['id']]+=1
            count+=1
            counters.update(pos)
            yield from ev
        u.patterns=handler
        result=original(v,d,g,tasks,run,h,common)
        assert count==start+512
        heads[run]=dict(counters)
        return result
    u.run=run
    data=u.main()
    assert count==10240
    result={}
    for t in scopes:
        allq=state[t,'_all']
        expected={'all':(128,10240),'first':(16,1280),'after':(112,8960),'collapse_first':(128,9280)}[t]
        assert (len(allq),sum(allq.values()))==expected
        table={}
        for n in NAMES:
            c=state[t,n]
            b=state[t,n+'_board']
            assert b.keys()==c.keys() and c.keys()<=allq.keys()
            assert all(0<b[k]<=allq[k] and b[k]<=c[k] for k in b)
            table[n]=dict(roots=sum(c.values()),boards=sum(b.values()),questions=len(c),
                          histogram=sorted(Counter(c[k] for k in allq).items()))
        result[t]=dict(questions=len(allq),boards=sum(allq.values()),table=table)
    canon=json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    return dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),engine=H,
      archive_sha256=sha256(canon.encode()).hexdigest(),counts=result,heads=heads,
      scope='Archived training only. No generated answers. Collapse shared first batches for diagnostics only.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True,separators=(',',':')))
