"""Count distinct allocator requests from a sealed local decision file."""
from pathlib import Path
from collections import defaultdict
import gzip, json, hashlib

def aggregate(folder):
    p=folder/'decisions.json.gz'
    seal=json.loads((folder/'seal.json').read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==seal['predictions']
    calls=defaultdict(dict)
    with gzip.open(p) as f:rows=json.load(f)
    assert len(rows)==seal['n']==45*256
    for r in rows:
        h=r['h'] if r['rule']=='own' else 'base'
        value=(r['finish']=='length',r['completion_tokens'],r['decision'] is not None)
        assert calls[h].setdefault(r['signature'],value)==value
    return {h:dict(distinct=len(v),at_limit=sum(x[0] for x in v.values()),tokens=sum(x[1] for x in v.values()),
                   parsed=sum(x[2] for x in v.values())) for h,v in sorted(calls.items())}
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    print(json.dumps(aggregate(Path(__file__).resolve().parent),indent=2))
