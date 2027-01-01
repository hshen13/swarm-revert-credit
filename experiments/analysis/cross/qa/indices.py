"""Map the sealed input hashes to public row numbers. Do not export answers, IDs or text."""
import sys,json,hashlib,re,string,random
from pathlib import Path
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
SRC=D.parent.parent
def read(p):return json.loads(p.read_bytes())
def dump(p,x):
    b=(json.dumps(x,sort_keys=True,indent=2)+'\n').encode()
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(text):
    return ' '.join(w for w in text.lower().translate(str.maketrans('','',string.punctuation)).split() if w not in ('a','an','the'))
def ngrams(x,L):
    terms=norm(x).split()
    return {tuple(terms[i:i+L]) for i in range(len(terms)-L+1)}
def keys(d,L):
    return set().union(*(ngrams(s.partition('\n')[2],L) for s in d['evidence']))
def main():
    path=SRC/'rounds/clean_qa_20261221/plan/clean/train.inputs.jsonl'
    assert sha(path)=='f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6'
    tr=[json.loads(s) for s in path.read_text('utf8').splitlines()]
    titles={norm(x.split('\n')[0]) for r in tr for x in r['evidence']}
    pools={l:set().union(*(keys(x,l) for x in tr)) for l in [8,13,20]}
    for ds,col,path in [('hotpot','id',(Path(__import__('os').environ['EWR_HUB'])/'datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet')),('wiki','_id',SRC/'data/raw/2wiki/dev.parquet')]:
        receipt=read(D/'inputs'/ds/'receipt.json')
        assert sha(path)==receipt['source']
        inputs=read(D/'inputs'/ds/'items.json')
        idx={ds+':'+r[col]:i for i,r in enumerate(pq.read_table(path,columns=[col]).to_pylist())}
        ids=[idx[x['id']] for x in inputs]
        assert len(set(ids))==len(ids)==300
        flags={str(l):[int(bool(keys(x,l)&pool)) for x in inputs] for l,pool in pools.items()}
        flags['titles']=[int(any(norm(z.split('\n')[0]) in titles for z in x['evidence'])) for x in inputs]
        nums={k:sum(v) for k,v in flags.items()}
        metadata=dict(receipt,rows=ids,shared_with_train=nums,clusters_by_row=read(D/'inputs'/ds/'clusters.json'))
        dump(D/(ds+'-index.json'),metadata)
        dump(D/'inputs'/ds/'sensitivity.json',flags)
        print(ds,nums)
if __name__=='__main__':main()
