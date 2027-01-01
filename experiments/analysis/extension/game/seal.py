from core import *
import gzip
from analyze import inventory
def seal():
    names=inventory()
    plan=hashof(Path('freeze.sha256').read_bytes())
    h={}
    stacks=set()
    inits=set()
    initial={}
    expected=set((i,j) for i in range(64) for j in range(4))
    for n in names:
        p=Path(n)
        data=p.read_bytes()
        r=json.loads(data)
        assert r['name']==p.stem and r['plan']==plan
        assert len(r['rows'])==256 and {(x['block'],x['request']) for x in r['rows']}==expected
        if 'batches' in r:
            assert len(r['batches'])==16
            for sub,digest in r['batches'].items():
                assert hashof((Path('results/batches')/p.stem/sub).read_bytes())==digest
        else:
            stacks.add(hashof(pack(r['stack'])))
            inits.add(r['initial'])
            tr=(Path('results/traces')/(p.stem+'.json.gz')).read_bytes()
            assert hashof(tr)==r['trace_sha']
            stats=json.loads(gzip.decompress(tr))['stats']
            if p.stem!='base':
                assert len(stats)==16 and r['steps']==64
                for rec in stats:
                    assert len(rec['records']['rows'])==64 and len(rec['optimization'])==4
                if not p.stem.startswith('solo-'):
                    sig=hashof(pack([a['actions'] for a in stats[0]['records']['rows']]))
                    assert initial.setdefault(p.stem[-1],sig)==sig
            else: assert not stats
        h[n]=hashof(data)
    assert len(stacks)==len(inits)==1 and len(initial)==3 and len(h)==21
    print('sealed',commit('results/seal.json',dict(files=h,plan=plan)))
if __name__=='__main__': seal()
