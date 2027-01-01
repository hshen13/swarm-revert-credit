"""Reconstruct target splits from authorized, local Parquet files without the historical exclusion pool.

This optional helper reads training answers only after verifying the selected input and split
digests. The held files come from qa/public_inputs.py and have no answer column.
"""
from pathlib import Path
import argparse, hashlib, json, random

HERE=Path(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def canonical(row):
    return (json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def build(ds,files,inputs):
    import pyarrow.parquet as pq
    stats=HERE/'qa/qa36/stratified'/ds/'plan/clean/split_audit.json'
    audit=read(stats)
    held=inputs/ds/'items.json'
    assert digest(held.read_bytes())==audit['held_inputs']
    for p,h in zip(files,audit['raw_sha256'],strict=True):
        with p.open('rb') as src:
            d=hashlib.sha256()
            for chunk in iter(lambda:src.read(1024*1024),b''):d.update(chunk)
            assert d.hexdigest()==h,p
    key='id' if ds=='hotpot' else '_id'
    selections=audit['rows']
    def gather(cols,chosen):
        result=[None]*len(chosen)
        for shard,path in enumerate(files):
            positions=[(j,i) for j,(k,i,kind) in enumerate(chosen) if k==shard]
            rows=pq.read_table(path,columns=cols).take([i for j,i in positions]).to_pylist()
            for (j,_),row in zip(positions,rows,strict=True):
                result[j]=row
        assert all(result)
        return result
    rows=gather([key,'type','question','context'],selections)
    visible=[]
    for r,(_,_,kind) in zip(rows,selections,strict=True):
        assert r['type']==kind
        uid=ds+':'+r[key]
        ctx=r['context']
        docs=zip(ctx['title'],ctx['sentences'],strict=True) if ds=='hotpot' else json.loads(ctx)
        ev=[t+'\n'+' '.join(sentences) for t,sentences in docs]
        random.Random(int(digest(('fit36/order/'+uid).encode()),16)).shuffle(ev)
        visible.append(dict(id=uid,question=r['question'],evidence=ev))
    split={name:[x['id'] for x in seq] for name,seq in [('train',visible[:128]),('dev',visible[128:]),('held',read(held))]}
    outputs={'split.json':canonical(split),'split_audit.json':stats.read_bytes()}
    for name,part in [('train',visible[:128]),('dev',visible[128:])]:
        outputs[name+'.inputs.jsonl']=b''.join(map(canonical,part))
    for name,h in audit['files_sha256'].items():
        if name!='train.labels.jsonl':assert digest(outputs[name])==h,name
    labels=gather([key,'answer'],selections[:128])
    for r,uid in zip(labels,split['train'],strict=True):assert ds+':'+r[key]==uid
    outputs['train.labels.jsonl']=b''.join(canonical(dict(id=uid,answers=[r['answer']])) for r,uid in zip(labels,split['train'],strict=True))
    assert digest(outputs['train.labels.jsonl'])==audit['files_sha256']['train.labels.jsonl']
    return outputs

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['inputs','hotpot_0','hotpot_1','wiki','destination']:p.add_argument(n,type=Path)
    a=p.parse_args()
    data={ds:build(ds,files,a.inputs) for ds,files in [('hotpot',[a.hotpot_0,a.hotpot_1]),('wiki',[a.wiki])]}
    a.destination.mkdir(exist_ok=False,parents=True)
    for ds,files in data.items():
        folder=a.destination/ds/'plan/clean'
        folder.mkdir(parents=True,exist_ok=False)
        for name,b in files.items():(folder/name).write_bytes(b)
        print(ds,'verified 128 training and 50 check items. Keep the outputs private.')
