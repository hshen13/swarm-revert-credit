"""Independent split audit, no target labels. Inverted-index verification via sparse intersection counts."""
from collections import Counter,defaultdict
import re,string,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
SRC=D.parent.parent
def body(s):
    return ' '.join(re.sub(r'\b(?:a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def lines(p):
    with p.open('r',encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(new,old):
    table=defaultdict(list)
    sizes=[]
    for i,s in enumerate(sorted(old)):
        w=set(s.split())
        for term in w:table[term].append(i)
        sizes.append(len(w))
    assert not new&old and '' not in new
    found=0
    # Visit every possible match in a length partition using all words.
    by_len=defaultdict(list)
    for i,n in enumerate(sizes):by_len[n].append(i)
    # Counter accumulation on the shorter side of the bipartite graph.
    import numpy as np
    sizes=np.array(sizes,dtype=np.int32)
    table={k:np.asarray(v,dtype=np.int32) for k,v in table.items()}
    worst=0.0
    for s in sorted(new):
        words=set(s.split())
        ix=np.where((4*len(words)<=5*sizes)&(4*sizes<=5*len(words)))[0]
        if not len(ix):continue
        hit=np.zeros_like(sizes)
        for t in words:
            if t in table:hit[table[t]]+=1
        union=len(words)+sizes[ix]-hit[ix]
        found+=int((5*hit[ix]>=4*union).sum())
        worst=max(worst,float((hit[ix]/union).max()))
    assert not found
    return dict(new=len(new),old=len(old),hits=found,max_possible_length_band=worst)
prior=read(D/'inputs/prior.json')
keys=set();q=set();p=set()
for path,(known,n) in prior.items():
    f=SRC/path
    assert sha(f)==known
    for i,x in enumerate(lines(f)):
        keys.add(x['id'].split(':')[-1])
        q.add(body(x['question']))
        if 'paragraphs' in x:
            p.update(body(z['paragraph_text']) for z in x['paragraphs'])
        else:
            p.update(body(z.split('\n',1)[-1]) for z in x['evidence'])
    assert i+1==n
summary={}
for ds in ('hotpot','wiki'):
    data=read(D/'inputs'/ds/'items.json')
    newkeys={x['id'].split(':')[-1] for x in data}
    questions={body(x['question']) for x in data}
    passages={body(z.split('\n',1)[-1]) for x in data for z in x['evidence']}
    assert all(set(x)=={'id','question','evidence'} for x in data)
    assert len(questions)==len(newkeys)==len(data)==300 and not keys&newkeys
    local=list(map(lambda s:set(s.split()),sorted(questions)))
    assert not any(5*len(u&v)>=4*len(u|v) for i,u in enumerate(local) for v in local[:i])
    summary[ds]=dict(questions=verify(questions,q),passages=verify(passages,p),ids=len(newkeys),prior=len(keys),
                     npassages=Counter(len(x['evidence']) for x in data))
    keys|=newkeys
    q|=questions
    p|=passages
    print(ds,summary[ds],flush=True)
data=(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode()
path=D/'inputs/audit_canonical.json'
if path.exists():assert path.read_bytes()==data
else:path.write_bytes(data)
