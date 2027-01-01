"""Recompute supplemental statistics using a local, scored QA run."""
import argparse
from pathlib import Path as P
if not __debug__:
    raise RuntimeError("Enable Python assertions.")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--private",type=P,required=True,help="path to the private qa36 directory")
parser.add_argument("wiki_train",type=P)
args=parser.parse_args()
private=args.private.resolve(strict=True)
import hashlib,json,sys
from pathlib import Path as P
from collections import Counter
import pyarrow.parquet as pq
p=args.wiki_train.resolve(strict=True)
audit=json.loads((private/'stratified/wiki/plan/clean/split_audit.json').read_bytes())
assert hashlib.sha256(p.read_bytes()).hexdigest()==audit['raw_sha256'][0]
r=pq.read_table(p,columns=['_id','type','answer'],use_threads=False).to_pylist()
binary=lambda y:y.strip().casefold() in ['yes','no']
count=lambda a:{k:[sum(binary(x['answer']) for x in a if x['type']==k),sum(x['type']==k for x in a)] for k in sorted(audit['official_counts'])}
label=[json.loads(x) for x in (private/'stratified/wiki/plan/clean/train.labels.jsonl').read_bytes().splitlines()]
for (j,i,k),x in zip(audit['rows'][:128],label,strict=True):
 assert j==0 and 'wiki:'+r[i]['_id']==x['id'] and r[i]['type']==k and [r[i]['answer']]==x['answers']
print(json.dumps(dict(official=count(r),selected=count([r[i] for j,i,k in audit['rows'][:128]])),sort_keys=True))
