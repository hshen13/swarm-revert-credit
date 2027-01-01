"""Recompute supplemental statistics using a local, scored QA run."""
import argparse
from pathlib import Path as P
if not __debug__:
    raise RuntimeError("Enable Python assertions.")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--private",type=P,required=True,help="path to the private qa36 directory")
parser.add_argument("hotpot_validation",type=P)
parser.add_argument("wiki_dev",type=P)
args=parser.parse_args()
private=args.private.resolve(strict=True)
import sys,json,hashlib
from pathlib import Path as P
import pyarrow.parquet as pq
from collections import Counter
import numpy as np
here=P(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
sys.path.insert(0,str(here.parents[2]/'followup/split'))
from clusters import normalize,groups
from analyze import estimate,resampling
def read(path):return json.loads(P(path).read_bytes())
def sha(path):return hashlib.sha256(P(path).read_bytes()).hexdigest()
def report(ds,path):
 field='id' if ds=='hotpot' else '_id'
 items=read((private.parent/'inputs')/ds/'items.json')
 assert sha((private.parent/'inputs')/ds/'items.json')==read((private/ds)/'target/plan.json')['inputs'] and len(items)==300
 assert sha(path)=={'hotpot':'c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6','wiki':'c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d'}[ds]
 labels={ds+':'+r[field]:(r['type'],r['answer'].casefold().strip() in ('yes','no')) for r in pq.read_table(path,columns=[field,'type','answer'],use_threads=False).to_pylist()}
 rows=[labels[q['id']] for q in items]
 plan=(private/'stratified')/ds/'plan/clean'
 audit=read(plan/'split_audit.json')
 assert all(sha(plan/k)==v for k,v in audit['files_sha256'].items())
 assert audit['held_inputs']==sha((private.parent/'inputs')/ds/'items.json')
 split=read(plan/'split.json')
 assert split['held']==[q['id'] for q in items]
 labels0=[json.loads(k) for k in (plan/'train.labels.jsonl').read_bytes().splitlines()]
 assert [x['id'] for x in labels0]==split['train']
 train=[(r[-1],x['answers'][0].casefold().strip() in ('yes','no')) for r,x in zip(audit['rows'][:128],labels0,strict=True)]
 assert sum(v for k,v in train)==audit['yes_no']
 def counts(part):
  return {k:[sum(a==k and b for a,b in part),sum(a==k for a,b in part)] for k in sorted(set(a for a,b in part))}
 out=dict(train=counts(train),evaluation=counts(rows),development=counts(list(labels.values())))
 allg=groups([{normalize(z.split('\n',1)[1]) for z in item['evidence']} for item in items])
 out['all_passage_components']=len(set(allg))
 labs=np.unique(np.array(allg),return_inverse=True)[1]
 boot=resampling(labs)
 for g,loc,expected in [('source',(private.parent/'out')/(ds+'.json'),read(private.parent/'out/receipt.json')['metrics'][ds]),('target',(private/ds)/'target/metrics.json',read((private/ds)/'target/receipt.json')['sha'])]:
  assert sha(loc)==expected
  mat={a:np.zeros((3,300),dtype=np.int64) for a in ['S','F-GS','F-CS']}
  records=read(loc)['rows']
  assert len(records)==59400
  for r in records:
   if r['k']>0:mat[r['arm']][r['seed']-1,r['item']]+=int(r['em'])
  out[g]={}
  for a,b in [('S','F-GS'),('F-CS','F-GS'),('S','F-CS')]:
   est,_=estimate((mat[a]-mat[b])[None],labs,boot,100/16)
   out[g][a+' vs '+b]=est
 return out
if __name__=='__main__':
 out={'hotpot':report('hotpot',args.hotpot_validation),'wiki':report('wiki',args.wiki_dev)}
 print(json.dumps(out,sort_keys=True,separators=(',',':')))
