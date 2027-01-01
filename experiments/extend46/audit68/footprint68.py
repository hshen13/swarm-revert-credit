"""Measure committed scripted block sizes. No permanently saved tape."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import archive68 as a
import capacity68 as c

def measure():
    u,_,_=c.fixture._example()
    out=[]
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        for i,(base,supplement) in enumerate(u['data']):
            ref=u['seals'][i]
            t=a.save(root,i,ref['key'],base,supplement,simulation=True)
            a.need(ref==t['receipt'],'wrong receipt')
            files=a._path(root,i)
            sizes={f.name:f.stat().st_size for f in files.iterdir()}
            out.append(dict(commit=sizes['commit.json'],payload=sum(sizes.values())-sizes['commit.json'],
                            total=sum(sizes.values()),rounded=sum((n+4095)//4096*4096 for n in sizes.values())))
        totals={key:sum(row[key] for row in out) for key in out[0]}
    return dict(schema='scripted_storage68',scope='CPU fixture only. Bytes of two private gzip members and one uncompressed ticket per block. Rounding models 4096-byte allocation per file. Directory metadata, other manifests and temporary exports excluded.',blocks=out,totals=totals)

if __name__=='__main__':print(json.dumps(measure(),sort_keys=True))
