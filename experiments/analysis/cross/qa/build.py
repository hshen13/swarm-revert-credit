"""Blind external samples without target answer columns."""
import sys,json,hashlib,random
from collections import defaultdict,Counter
from pathlib import Path
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
SRC=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(SRC/'rounds/clean_qa_20261221/split'))
from clusters import groups,normalize
N=300
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(s):return hashlib.sha256(s.encode()).hexdigest()
def lines(p):
    with p.open(encoding='utf8') as f:
        for t in f:
            if t.strip():yield json.loads(t)
def save(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
class Index:
    def __init__(self):
        self.exact=set()
        self.rows=[]
        self.freq=defaultdict(list)
    def add(self,s):
        if s in self.exact or not s:return
        self.exact.add(s)
        i=len(self.rows)
        self.rows.append(set(s.split()))
        for w in self.rows[-1]:self.freq[w].append(i)
    def hit(self,s):
        if not s or s in self.exact:return True
        x=set(s.split())
        # J>=4/5 requires intersection >=ceil(4|x|/5).
        idx=set()
        for w in sorted(x,key=lambda w:(len(self.freq.get(w,())),w))[:len(x)//5+1]:
            idx.update(self.freq.get(w,()))
        for i in idx:
            y=self.rows[i]
            if 5*min(len(x),len(y))<4*max(len(x),len(y)):continue
            if 9*len(x&y)>=4*(len(x)+len(y)):return True
        return False
def parse(r,ds):
    if ds=='wiki':
        uid='wiki:'+r['_id']
        ctx=json.loads(r['context'])
        support={x[0] for x in json.loads(r['supporting_facts'])}
    else:
        uid='hotpot:'+r['id']
        ctx=list(zip(r['context']['title'],r['context']['sentences'],strict=True))
        support=set(r['supporting_facts']['title'])
    assert all(isinstance(t,str) and isinstance(lines,list) and all(isinstance(s,str) for s in lines) for t,lines in ctx)
    ev=[t+'\n'+' '.join(lines) for t,lines in ctx]
    sup={normalize(' '.join(lines)) for t,lines in ctx if t in support}
    return uid,r['question'],ev,sup,r['type']

def main():
    data=SRC/'data'
    ids=set()
    qix,bix=Index(),Index()
    sources={}
    def prior(p,raw=False):
        n=0
        for d in lines(p):
            n+=1
            ids.add(d['id'].split(':')[-1])
            qix.add(normalize(d['question']))
            ev=([x['paragraph_text'] for x in d['paragraphs']] if raw
                else [s.partition('\n')[2] or s for s in d['evidence']])
            for b in ev:bix.add(normalize(b))
        sources[str(p.relative_to(SRC))]=[sha(p),n]
    for d in ('musique','hotpot','a27/hotpot'):
        for f in ('train','dev','test'):prior(data/d/(f+'.jsonl'))
    for f in ('train','dev','held'):
        p=SRC/'rounds/clean_qa_20261221/plan/clean'/(f+'.inputs.jsonl')
        if f=='train':assert sha(p)=='f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6'
        prior(p)
    prior(data/'raw/musique_dev.jsonl',True)
    output=HERE/'inputs'
    save(output/'prior.json',sources)
    for ds,uidcol,path,h in [
      ('hotpot','id',(Path(__import__('os').environ['EWR_HUB'])/'datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet'),'c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6'),
      ('wiki','_id',data/'raw/2wiki/dev.parquet','c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d')]:
        assert sha(path)==h
        rows=pq.read_table(path,columns=[uidcol,'type','question','context','supporting_facts']).to_pylist()
        assert len(set(x[uidcol] for x in rows))==len(rows)
        skip,types=Counter(),Counter()
        info=dict(source=h,total=len(rows),prior_ids=len(ids),questions=len(qix.exact),bodies=len(bix.exact))
        items,support=[],[]
        for row in sorted(rows,key=lambda x:pin('cross35/sample/v1/'+ds+'/'+x[uidcol])):
            if row[uidcol] in ids:skip['id']+=1;continue
            uid,q,ev,sup,kind=parse(row,ds)
            if len(sup)<2 or '' in sup:skip['supports']+=1;continue
            if qix.hit(normalize(q)):skip['question']+=1;continue
            if any(bix.hit(normalize(s.partition('\n')[2])) for s in ev):skip['passage']+=1;continue
            qix.add(normalize(q))
            ids.add(row[uidcol])
            random.Random(int(pin('cross35/order/v1/'+uid),16)).shuffle(ev)
            items.append(dict(id=uid,question=q,evidence=ev))
            types[kind]+=1
            support.append(sup)
            if len(items)==N:break
        clusters=groups(support)
        info.update(selected=len(items),skipped=skip,types=types,clusters=len(set(clusters)),largest=max(Counter(clusters).values(),default=0))
        print(ds,info,flush=True)
        assert len(items)==N
        for d in items:
            for s in d['evidence']:bix.add(normalize(s.partition('\n')[2]))
        for name,obj in [('items',items),('clusters',clusters)]:
            p=output/ds/(name+'.json')
            save(p,obj)
            info[name+'_sha256']=sha(p)
        save(output/ds/'receipt.json',info)
if __name__=='__main__':main()
