"""Rebuild just the selected inputs from the two original parquet files, without our historical pool."""
from pathlib import Path
import json,hashlib,random,argparse,re,string
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
def canonical(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def normalize(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def regenerate(name,path,dest):
    index=json.loads((HERE/(name+'-index.json')).read_bytes())
    assert sha(path.read_bytes())==index['source']
    field='id' if name=='hotpot' else '_id'
    rows=pq.read_table(path,columns=[field,'question','context','supporting_facts']).take(index['rows']).to_pylist()
    visible=[];groups=[]
    for row in rows:
        qid=name+':'+row[field]
        c=row['context']
        facts=row['supporting_facts']
        if name=='hotpot':
            docs=list(zip(c['title'],c['sentences'],strict=True))
            titles=set(facts['title'])
        else:
            docs=json.loads(c)
            titles={x[0] for x in json.loads(facts)}
        evidence=[t+'\n'+' '.join(parts) for t,parts in docs]
        parts={normalize(' '.join(parts)) for t,parts in docs if t in titles}
        assert len(parts)>=2
        groups.append(parts)
        rng=random.Random(int(sha(('cross35/order/v1/'+qid).encode()),16))
        rng.shuffle(evidence)
        visible.append(dict(id=qid,question=row['question'],evidence=evidence))
    # Independent O(n^2) computation of passage connected components.
    roots=list(range(len(groups)))
    for j,g in enumerate(groups):
        matches={roots[i] for i in range(j) if not g.isdisjoint(groups[i])}|{j}
        low=min(matches)
        roots=[low if k in matches else k for k in roots]
    blocks=list(dict.fromkeys(roots))
    clusters=[blocks.index(k) for k in roots]
    assert clusters==index['clusters_by_row'] and len(visible)==300
    assert index['items_sha256']==sha(canonical(visible))
    assert index['clusters_sha256']==sha(canonical(clusters))
    if dest:
        folder=dest/name
        folder.mkdir(exist_ok=True,parents=True)
        receipt={k:v for k,v in index.items() if k not in ('rows','clusters_by_row','shared_with_train')}
        for n,v in [('items',visible),('clusters',clusters),('receipt',receipt)]:
            target=folder/(n+'.json')
            if target.exists():assert target.read_bytes()==canonical(v)
            else:target.write_bytes(canonical(v))
    print(name,len(visible),len(blocks),index['items_sha256'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hotpot',type=Path)
    parser.add_argument('wiki',type=Path)
    parser.add_argument('--dest',type=Path)
    args=parser.parse_args()
    for ds in ('hotpot','wiki'):regenerate(ds,getattr(args,ds),args.dest)
