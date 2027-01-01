"""Offline audit of previously used inputs. Export counts only, no fresh items or labels."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import importlib.util,json,os,re

HERE=Path(__file__).resolve().parent
p=HERE/'history90.py'
if not p.exists():p=Path('/dev/shm/arr_swarm_extend46/history90.uqYznt/history90.py')
assert __debug__ and sha256(p.read_bytes()).hexdigest()=='bdfce916de9d7d41ef52ead9ccdbbddad9e662649eb6fcc5ea506df5786fe754'
spec=importlib.util.spec_from_file_location('audit_history90',p)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
RAW={'train':'83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a',
     'dev':'15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'}
def filehash(f):
    s=sha256()
    with f.open('rb') as z:
        for block in iter(lambda:z.read(1<<20),b''):s.update(block)
    return s.hexdigest()
UID=re.compile(rb'"id"\s*:\s*"([234]hop[123]?__\d+(?:_\d+){1,3})"')
ARRAY=re.compile(rb'"paragraphs"\s*:\s*(?=\[)')
def parse_allowed(line,lookup):
    r=UID.search(line)
    if not r:return
    key='musique:'+r[1].decode('ascii')
    if key not in lookup:return
    offset=ARRAY.search(line).end()
    quoted=escape=False
    depth=0
    for i in range(offset,len(line)):
        c=line[i]
        if escape:escape=False
        elif quoted and c==92:escape=True
        elif c==34:quoted=not quoted
        elif not quoted:
            if c==91:depth+=1
            elif c==93:
                depth-=1
                if not depth:break
    assert depth==0 and not quoted and c==93
    ds=json.loads(line[offset:i+1])
    assert [d['title']+'\n'+d['paragraph_text'] for d in ds]==lookup[key]
    assert all(type(d['is_supporting']) is bool for d in ds)
    chosen=[s for s,d in zip(lookup[key],ds,strict=True) if d['is_supporting']]
    assert chosen
    return key,chosen

def old_support(views):
    lookup={x['id']:x['evidence'] for k,v in views.items() if k.startswith('musique/') for x in v}
    assert len(lookup)==478
    result={};origin={}
    for split,expected in RAW.items():
        src=m.J.parent/'data'/'raw'/('musique_'+split+'.jsonl')
        assert src.resolve()==src and filehash(src)==expected
        stream=sha256()
        with src.open('rb') as f:
            for line in f:
                stream.update(line)
                item=parse_allowed(line,lookup)
                if item:
                    key,chosen=item
                    assert key not in result
                    result[key]=chosen
                    origin[key]=split
        assert stream.hexdigest()==filehash(src)==expected
    assert result.keys()==lookup.keys()
    return result,{k:dict(Counter(origin[x['id']] for x in v)) for k,v in views.items() if k.startswith('musique/')}

def keys(docs,field):
    if field=='raw':return {x.partition('\n')[0] for x in docs}-{''}
    pos=2 if field=='body' else 0
    return {m.legacy(x.partition('\n')[pos]) for x in docs}-{''}
def count_direct(src,dest,support):
    out={}
    for field in ('raw','normalized','body'):
        out[field]={}
        for i in ('any','support'):
            a=set().union(*(keys(x['evidence'] if i=='any' else support[x['id']],field) for x in src))
            for j in ('any','support'):
                out[field][i+'>'+j]=sum(bool(a&keys(x['evidence'] if j=='any' else support[x['id']],field)) for x in dest)
    return out
def norm(s):
    # Exact qa/indices.py rule for the external transfer tables.
    return ' '.join(t for t in s.lower().translate(m.ASCII).split() if t not in ('a','an','the'))
def partial(ds,rule):
    title=set();g8=set();g20=set()
    for x in ds:
        t,sep,b=x.partition('\n')
        assert sep
        title.add(rule(t))
        w=rule(b).split()
        for k,g in [(8,g8),(20,g20)]:
            g.update(tuple(w[i:i+k]) for i in range(len(w)-k+1))
    return title-{''},g8,g20
def compare(views,rule):
    out={}
    for a,src in views.items():
        if not a.endswith('/train'):continue
        T,A,B=partial((s for x in src for s in x['evidence']),rule)
        for b,dest in views.items():
            if b.endswith('/train'):continue
            counts=Counter()
            for x in dest:
                t,g8,g20=partial(x['evidence'],rule)
                hit,short,long=bool(t&T),bool(g8&A),bool(g20&B)
                assert not long or short
                counts.update(dict(n=1,title=int(hit),span8=int(short),span20=int(long),
                               union=int(hit or short),neither=int(not hit and not short)))
            out[a+'>'+b]=dict(counts)
    return out
def main():
    stop=m.J/'extend46/STOP'
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not stop.exists()
    views={k:m.read(k) for k in m.HASH}
    support,origin=old_support(views)
    train,dev,held=[views['musique/'+s] for s in ('train','dev','held')]
    rows=[dict(body=keys(support[x['id']],'body')) for x in held]
    assert all(r['body'] for r in rows)
    n=Counter(m.groups(rows,['body']))
    clusters=dict(components=len(n),largest=max(n.values()),singletons=sum(v==1 for v in n.values()))
    assert list(clusters.values())==[164,14,121]
    src={'train':train,'dev':dev,'both':train+dev}
    counts={k:count_direct(v,held,support) for k,v in src.items()}
    spans=compare(views,m.legacy)
    external=compare(views,norm)
    assert not stop.exists()
    return dict(script=filehash(Path(__file__)),helper=filehash(p),pinned=m.HASH,raw=RAW,source_split=origin,
           scope='Historical only. Counts per destination question. No outcome, no new panel, no release decision.',
           old_support_clusters=clusters,musique_to_old=counts,spans=spans,transfer_rule=external)
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
