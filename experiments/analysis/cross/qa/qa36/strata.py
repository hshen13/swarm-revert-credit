import sys,json,hashlib
from pathlib import Path as P
import pyarrow.parquet as pq
def read(path):return json.loads(P(path).read_bytes())
def sha(path):return hashlib.sha256(P(path).read_bytes()).hexdigest()
def report(ds,path):
 field='id' if ds=='hotpot' else '_id'
 items=read(P('../inputs')/ds/'items.json')
 assert sha(P('../inputs')/ds/'items.json')==read(P(ds)/'target/plan.json')['inputs'] and len(items)==300
 assert sha(path)=={'hotpot':'c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6','wiki':'c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d'}[ds]
 labels={ds+':'+r[field]:(r['type'],r['answer'].casefold().strip() in ('yes','no')) for r in pq.read_table(path,columns=[field,'type','answer'],use_threads=False).to_pylist()}
 rows=[labels[q['id']] for q in items]
 out={}
 for g,loc,expected in [('source',P('../out')/(ds+'.json'),read('../out/receipt.json')['metrics'][ds]),('target',P(ds)/'target/metrics.json',read(P(ds)/'target/receipt.json')['sha'])]:
  assert sha(loc)==expected
  vals=read(loc)['rows']
  assert len(vals)==59400
  table={}
  for arm in ['F-GS','F-CS','S']:
   by={}
   for r in vals:
    if r['arm']!=arm:continue
    v='matched' if r['k'] else r['rule']
    by.setdefault(v,[[] for _ in range(300)])[r['item']].append(int(r['em']))
   for v,num in [('live',3),('matched',48),('full',3)]:
    assert all(len(t)==num for t in by[v])
    for attr,idx in [('type',0),('binary',1)]:
     for k in sorted(set(r[idx] for r in rows)):
      select=[i for i,t in enumerate(rows) if t[idx]==k]
      row=table.setdefault(attr+'_'+str(k),{'n':len(select)})
      row.setdefault(v,[]).append(sum(sum(by[v][i]) for i in select))
  out[g]=table
 return out
if __name__=='__main__':
 out={d:report(d,sys.argv[k]) for k,d in enumerate(('hotpot','wiki'),1)}
 print(json.dumps(out,sort_keys=True,separators=(',',':')))
