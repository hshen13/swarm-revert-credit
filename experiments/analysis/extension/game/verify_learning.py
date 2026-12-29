"""Independent checks on the sealed game record. No training or generation."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import gzip,json,random,math,re,sys
from analyze import read_sealed,load,sha,pack,analyze
import task

def audit(data,arm):
    xs=task.generate("train")
    random.Random(202612269).shuffle(xs)
    assert len(xs)==256 and len(data)==16
    stats=Counter()
    if arm=='solo':roles=['solo']
    else: roles=list('ABCD')
    for j,up in enumerate(data):
        assert up['step']==j+1 and len(up['optimization'])==4
        records=up['records']
        rows=records['rows']
        assert len(rows)==64
        counts=[0]*2
        for h in range(16):
            x=xs[16*j+h]
            y=x['docks'][x['records'][x['dispatch'][x['request']]]]
            group=rows[4*h:4*h+4]
            unique=len(set(tuple(r['actions']) for r in group))
            assert unique==records['distinct'][h]
            stats['questions']+=1
            stats['distinct_plans']+=unique
            for i,r in enumerate(group):
                assert (x['block'],x['request'],i)==(r['block'],r['request'],r['rep'])
                a=r['actions']
                w=r['weights']
                assert len(a)==len(roles)==len(w)
                assert all(z in task.allowed(x,role) for z,role in zip(a,roles))
                assert int(a[-1]==y)==r['em']
                assert 0<=r['s']<=1 and w[-1]==r['em']-r['s']
                counts[h//8]+=sum(v!=0 for v in w)
                stats['samples']+=1
                if arm=='solo':
                    assert not r['alt']
                    continue
                dup=a[1]==a[2]
                stats['duplicated']+=int(dup)
                expected=r['s']-sum(o['s'] for k,o in enumerate(group) if k!=i)/3
                assert math.isclose(w[0],expected,abs_tol=1e-12)
                if arm=='group':
                    assert not r['alt'] and w[0]==w[1]==w[2]
                    continue
                assert len(r['alt'])==2
                for clerk,v in enumerate(r['alt']):
                    if dup and clerk!=x['priority']:
                        assert v is None and w[clerk+1]==0
                    else:
                        assert 0<=v<=1 and w[clerk+1]==r['s']-v
                        if dup and arm=='repair': assert v==r['s'] and w[clerk+1]==0
                        stats['active_clerk_scores']+=int(w[clerk+1]!=0)
        for k,op in enumerate(up['optimization']):
            assert op['actions']==counts[k%2] and math.isfinite(op['loss']) and math.isfinite(op['norm'])
            stats['steps']+=1
            stats['nonzero_gradients']+=int(op['norm']>0)
    assert stats['questions']==256 and stats['samples']==1024 and stats['steps']==64
    return dict(stats)

def verify(root):
    digest,raw=read_sealed(root)
    sealed=load((root/'results/seal.json').read_bytes())
    records=(root/'training.json').read_bytes()
    assert sha(records)==sealed['training_sha256']
    training=load(records)
    expected=load((root/'learning.json').read_bytes())
    assert expected['verified']==digest
    assert len(training)==13 and len(expected['runs'])==20
    starts={}
    for name,d in training.items():
        assert 'results/'+name+'.json' in raw
        costs=d['cost']
        assert all(v['n']==len(v['prompt']) and all(n>0 for n in v['prompt']) for v in costs)
        assert 0<=d['train_cost_batches']<len(costs)
        if name=='base':
            assert not d['stats'] and d['train_cost_batches']==0
            continue
        assert audit(d['stats'],name.split('-')[0])==expected['runs'][name]
        if not name.startswith('solo-'):
            actions=[r['actions'] for r in d['stats'][0]['records']['rows']]
            assert starts.setdefault(name[-1],actions)==actions
    assert len(starts)==3
    for n,data in raw.items():
        if '/long/' in n:
            assert len(load(data)['rows'])==expected['runs'][Path(n).stem]['items']==256
    print('Game training replay passed for all 12 fits, 12,288 sampled episodes and 768 optimizer steps.')

if __name__=='__main__':
    assert __debug__
    verify(Path(__file__).resolve().parent)
