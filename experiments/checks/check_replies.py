"""Verify the previously sampled replies and bootstrap. Does not read model weights or make model calls."""
from pathlib import Path
import json, hashlib, numpy as np
import argparse
from zipfile import ZipFile

if not __debug__:
    raise SystemExit("Enable assertions.")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("software", type=Path, help="original software supplement")
parser.add_argument("branches", type=Path, help="branches46.json from the private evaluation")
parser.add_argument("paired", type=Path, help="paired.json from the original paired analysis")
args = parser.parse_args()

def read(path,digest):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    return json.loads(b)
p=read(args.paired,'a1e54b77d31991a78cb63fda02a1e228cb943a08bc02ad85d7af81fcb2a0e333')
with ZipFile(args.software) as archive:
    raw = archive.read("interventions/derived/residual_observations.json")
assert hashlib.sha256(raw).hexdigest() == "50ec2fed9f57f0df673babc0fd6cbdbcab30f7a09addbb15f01b87f711557bec"
obs = json.loads(raw)
b=read(args.branches,'285e6c097a159d079debcf00161aba27d85a1651b1ef744760ad2acc0be5e9e5')['rows']
assert __debug__ and len(b)==len(obs)==600 and len(set(o['question'] for o in obs))==250
for i,(o,x) in enumerate(zip(obs,b)):
    assert o['index']==i==x['index'] and o['seed']==x['seed'] and o['wave']==x['wave'] and o['removed']==1+x['cascade']
    assert len(x['reruns'])==4
clusters,inv=np.unique([o['cluster'] for o in obs],return_inverse=True)
assert len(clusters)==134
draw=np.random.Generator(np.random.PCG64(20261221)).integers(134,size=(10000,134))
ns=np.bincount(inv)
c=np.array([bool(x['cascade']) for x in b])
assert sum(c)==30
for n,exp in [(1,[408,388]),(4,[1370,1308])]:
    a,z=[np.array([sum(not any(r['by_edit'][m]) for r in x['reruns'][:n]) for x in b]) for m in ('EWR','Card')]
    assert [a.sum(),z.sum()]==exp and np.all(a[~c]==z[~c])
    if n==1:assert [a[c].sum(),z[c].sum()]==[20,0]
    dx=(a-z)/n;vals=np.bincount(inv,weights=dx)
    ci=np.percentile(vals[draw].sum(1)/ns[draw].sum(1),[2.5,97.5])
    prev=p['panels'][str(n)]['differences']['EWR minus Card']
    assert np.allclose(ci,prev['interval'],atol=1e-12,rtol=0)
    print(n,exp,dx.mean()*100,ci*100)
