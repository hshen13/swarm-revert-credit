"""Factual-only projection from the existing, already validated execution replay.
No branch response, key, reference or answerer call is forwarded.
"""
import hashlib,json,os
from pathlib import Path

METHODS=('card','one','hard','R0','RD')
BRANCHES=('drop_primary','drop_backup','drop_first_accepted')
SCHEDULES=('natural','fixed_readout_w4')
def check(ok,msg):
    if not ok:raise ValueError(msg)
def raw(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def pin(buf):return hashlib.sha256(buf).hexdigest()
def digest(obj):return pin(raw(obj))
def save(path,obj):
    data=raw(obj)
    with path.open('xb') as f:f.write(data)
    return pin(data)
def read(path,expected):
    check(path.is_file() and not path.is_symlink(),'missing file')
    b=path.read_bytes()
    check(pin(b)==expected,'digest mismatch')
    obj=json.loads(b)
    check(b==raw(obj),'noncanonical file')
    return obj

def factual(row,pair):
    check(row['audit52']['branch']=='factual' and row['audit52']['pair']==pair
        and not row['audit52']['suppressed'] and row['em'] is None and row['f1'] is None,'not a factual execution')
    waves=[]
    for w in row['waves']:
        posts=[]
        for c in w['board']:
            posts.append({k:c[k] for k in ('wave','reader','share','value','key','sentence','paragraph')})
            check(set(posts[-1])==set(c),'unexpected board field')
        readers=[]
        for a in w['readers']:
            readers.append(dict(reader=a['reader'],share=a['share'],check=a['check'],triggers=a['triggers'],
                                posted=a['posted'],call=dict(text=a['call']['text'])))
        waves.append(dict(wave=w['wave'],readers=readers,board=posts))
    return dict(problem=row['problem'],waves=waves,pair=pair)

def commit(out,stream,items,pairs,*,run_seal,view_pin,batch):
    """Caller must supply the full replay iterator, expected input and execution pins."""
    check(len(items)==len(pairs)>0 and batch>0 and len(items)%batch==0,'invalid coverage')
    check(len(set(x.id for x in items))==len(items),'repeated assignment')
    out.mkdir()
    logs=[]
    expected=[(n,p) for n in range(0,len(items),batch) for p in SCHEDULES]
    for (n,p),(start,schedule,rows,_) in zip(expected,stream,strict=True):
        check(start==n and schedule==p and len(rows['factual'])==batch,'batch schedule changed')
        selected=[]
        for j,row in enumerate(rows['factual'],n):
            check(row['problem']==items[j].id,'wrong order')
            selected.append(factual(row,pairs[j]))
        name=f'{n:04}-{p}.json'
        logs.append([name,save(out/name,selected)])
    return save(out/'seal.json',dict(n=len(items),batch=batch,run=run_seal,views=view_pin,parts=logs))

def inventory(root,expected,source,view_pin,n,batch):
    check(root.is_dir() and not root.is_symlink(),'input directory missing')
    meta=read(root/'seal.json',expected)
    check(n>0 and batch>0 and n%batch==0 and meta['n']==n and meta['batch']==batch
          and meta['run']==source and meta['views']==view_pin,'wrong scope')
    names=[f'{start:04}-{p}.json' for start in range(0,n,batch) for p in SCHEDULES]
    check([name for name,_ in meta['parts']]==names and {f.name for f in root.iterdir()}=={'seal.json',*names},
          'file inventory differs')
    for name,h in meta['parts']:read(root/name,h)
    return meta
