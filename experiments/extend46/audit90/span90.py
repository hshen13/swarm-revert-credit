"""Independent historical MuSiQue span counts. No outcomes."""
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
import importlib.util,json,os
p=Path(__file__).resolve().parent/'support90.py'
if not p.exists():p=Path('/dev/shm/arr_swarm_extend46/support90.992a9I/support90.py')
assert __debug__ and sha256(p.read_bytes()).hexdigest()=='01a2dfc0562796a4724fbbc6c4f9522cc3fe57b67d8a557ddf42a473f5be31b2'
spec=importlib.util.spec_from_file_location('support_history',p)
s=importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
m=s.m
def terms(doc,k):
    name,sep,body=doc.partition('\n')
    assert sep
    w=m.legacy(body).split()
    return m.legacy(name),(' '.join(w[j-k:j]) for j in range(k,len(w)+1))
def index(rows):
    names=set();spans={8:defaultdict(set),20:defaultdict(set)}
    for x in rows:
        for k in spans:
            name,ws=terms(x,k)
            if name:names.add(name)
            for w in ws:spans[k][w].add(name)
    return names,spans
def search(src,target):
    names,spans=src
    hits={'title':False}
    for k,d in spans.items():
        same=diff=unknown=False
        for x in target:
            name,ws=terms(x,k)
            hits['title']|=name in names
            for w in ws:
                for t in d.get(w,()):
                    if not name or not t:unknown=True
                    elif name==t:same=True
                    else:diff=True
        hits[str(k)]=same or diff or unknown
        hits['same'+str(k)]=same
        hits['different'+str(k)]=diff
        hits['untitled'+str(k)]=unknown
        hits['both'+str(k)]=hits[str(k)] and hits['title']
        hits['either'+str(k)]=hits[str(k)] or hits['title']
    assert not hits['20'] or hits['8']
    return hits
def main():
    stop=m.J/'extend46/STOP'
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not stop.exists()
    views={k:m.read(k) for k in m.HASH if k.startswith('musique/')}
    support,origin=s.old_support(views)
    out={}
    for a in ('support','any'):
        idx=index(doc for x in views['musique/train'] for doc in (x['evidence'] if a=='any' else support[x['id']]))
        for b in ('support','any'):
            tally=Counter()
            for x in views['musique/held']:
                flags=search(idx,x['evidence'] if b=='any' else support[x['id']])
                tally.update({k:int(v) for k,v in flags.items()})
                tally['n']+=1
            out[a+'>'+b]=dict(tally)
    assert not stop.exists()
    return dict(scope='Historical MuSiQue only, normalized within paragraphs, counts by evaluation query.',
                source_split=origin,script=s.filehash(Path(__file__)),helper=s.filehash(p),counts=out)
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
