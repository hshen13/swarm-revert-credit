from pathlib import Path
import hashlib,json,gzip,sys
sys.path.insert(0,'train')
from verify_train import factual_calls,row_signature
for i in (1,2,3):
 def first(root,tag):
    path=Path(root)/'results/clean_train'/(tag+'-s'+str(i))/'update_1'
    if not (path/'summary.json').exists(): return
    j=json.loads((path/'summary.json').read_bytes())
    p=path/'rollout.json'
    raw=p.read_bytes() if p.exists() else gzip.decompress((path/'rollout.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==j['files']['rollout.json']
    rows=json.loads(raw)['rows']
    assert len(rows)==64
    return j['before'],[row_signature(r,factual_calls(r)) for r in rows]
 new=first('.','F-GP')
 assert new is not None, 'incomplete initial update'
 if new is not None:
    old=first('../../followup','F-GS')
    assert old==new,'initial mismatch'
    print('paired',i,len(new[1]),sum(len(r['calls']) for r in new[1]),'prompt/completion/logprob/board fingerprints match')