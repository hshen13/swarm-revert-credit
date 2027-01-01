"""Preflight the nine *historical* no-label views, CPU only. No fresh sample loader.
Only group counts leave this process. No generation, scoring or release decision.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from itertools import permutations
from html import unescape
import json,os,re,string,sys,unicodedata as u

J=Path('/workspace/arr_swarm/rounds')
R=Path('/dev/shm/arr_swarm_extend46/fit50')
HASH={
'musique/train':'f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6',
'musique/dev':'a8aaccb955450a73be9dd64b7c7aafd7b144ec26335998266d16dedbceb6d193',
'musique/held':'5a98c1f8697471b27c44aafe99401bdaedcbef484997fa4ea7636b8cd00877ff',
'wiki/train':'047411f3db1f306ff63237170212d6412cbf173e7e270a0da262c246e8801055',
'wiki/dev':'d2f5d1a9e2bdc109aad545a887c14a742c44dab7196cb540cc9d0b51c99ec006',
'wiki/held':'e079f115831fef5c80f5e688b3bfeb256af2892731c8b6b975218ee7832ef283',
'hotpot/train':'db8610646f11a74b2b15a44d09fc63895743b39deb34e51ad1ab25fe51855242',
'hotpot/dev':'0760513251660ef0fb38bd7a117dab863301fc7678bb495c9d4c7af22df0b76d',
'hotpot/held':'7934158a7cb51e386a04702377be5bb34c1b9239265f3ebe8dd61fb2cd93781f'}
N={'train':128,'dev':50,'held':300}
def h(p):return sha256(p.read_bytes()).hexdigest()
def read(key):
    d,s=key.split('/')
    f=s+'.inputs.jsonl'
    p=(J/'clean_qa_20261221/plan/clean'/f if d=='musique' else J/'cross35/inputs'/d/'items.json' if s=='held'
       else J/'cross35/qa36/stratified'/d/'plan/clean'/f)
    assert p.resolve()==p and p.is_file()
    b=p.read_bytes()
    assert sha256(b).hexdigest()==HASH[key]
    if s=='train':assert h(R/d/'plan/clean'/f)==HASH[key]
    rows=json.loads(b) if p.suffix=='.json' else list(map(json.loads,b.splitlines()))
    assert type(rows) is list and len(rows)==len({x['id'] for x in rows})==N[s]
    return rows

ASCII=str.maketrans('','',string.punctuation)
def legacy(s):return ' '.join(re.sub(r'\b(?:a|an|the)\b',' ',s.lower().translate(ASCII)).split())
def forms(text):
    assert isinstance(text,str) and text.strip()
    raw=u.normalize('NFKD',unescape(u.normalize('NFKC',text)).casefold())
    chars=(c for c in raw if u.category(c)!='Cf' and not u.combining(c))
    words=''.join(c if c.isalnum() else ' ' for c in chars).split()
    clean=[w for w in words if w not in ('a','an','the')]
    tok={legacy(text),' '.join(clean or words)}-{''}
    return tok|({''.join(words),''.join(clean)}-{''}),tok,bool(words)

def row(x,d):
    assert set(x)=={'id','question','evidence'} and type(x['id']) is str and x['id']
    assert type(x['evidence']) is list and x['evidence']
    uid=x['id'].split(':')[-1]
    q,qw,valid=forms(x['question'])
    t=set();b=set();bw=set();blank=int(not valid)
    tb=set();bb=set()
    for doc in x['evidence']:
        title,sep,body=doc.partition('\n')
        assert sep
        titles,_,ok=forms(title)
        bodies,terms,ok2=forms(body)
        t.update(titles); b.update(bodies);bw.update(terms)
        tb.add(legacy(title));bb.add(legacy(body))
        blank+=int(not ok)+int(not ok2)
    hops=set()
    if d=='musique':
        m=re.fullmatch(r'[234]hop[123]?__(\d+(?:_\d+){1,3})',uid)
        assert m
        hops.update(m[1].split('_'))
    return dict(id={uid},q=q,qw=qw,title=t,body=b,bw=bw,hops=hops,blank=blank,docs=len(x['evidence']),
                title_old=tb-{''},body_old=bb-{''},q_old={legacy(x['question'])}-{''})

def groups(rows,fields):
    parent=list(range(len(rows)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    first={}
    for i,r in enumerate(rows):
        for f in fields:
            for v in r[f]:
                a=root(i);b=root(first.setdefault((f,v),i))
                parent[max(a,b)]=min(a,b)
    return [root(i) for i in range(len(rows))]

class Near:
    """Exact per-query threshold test by a rare-token prefix, verified on fixtures."""
    def __init__(self,strings,cut):
        self.cut=cut;self.posts=defaultdict(list);self.docs=[]
        for s in set(strings):
            w=frozenset(s.split())
            if not w:continue
            for t in w:self.posts[t].append(len(self.docs))
            self.docs.append(w)
    def hit(self,s):
        w=set(s.split());n=len(w);a=self.cut
        if not n:return False
        lo=(a*n+19)//20;hi=n*20//a
        seen=set()
        for ids in sorted((self.posts.get(t,()) for t in w),key=len)[:n-lo+1]:
            for i in ids:
                if i in seen:continue
                seen.add(i)
                d=self.docs[i]
                if lo<=len(d)<=hi and (20+a)*len(d&w)>=a*(n+len(d)):return True
        return False

FIELDS=('id','q','title','body','hops','q_old','title_old','body_old','component','body_component')
def tally(views):
    rows=[x for g in views.values() for x in g]
    sizes={}
    for field,keys in [('component',('title','body')),('body_component',('body',))]:
        tags=groups(rows,keys)
        for r,v in zip(rows,tags,strict=True):r[field]={v}
        sizes[field]=dict(groups=len(set(tags)),largest=max(Counter(tags).values()))
    profiles={k:dict(n=len(rs),passages=sum(r['docs'] for r in rs),lexical_empty=sum(r['blank'] for r in rs),
                   unique_queries=len({t for r in rs for t in r['q_old']})) for k,rs in views.items()}
    pairs={}
    for a,rs in views.items():
        index={k:set().union(*(r[k] for r in rs)) for k in FIELDS}
        nq=Near((t for r in rs for t in r['qw']),17)
        nb=Near((t for r in rs for t in r['bw']),18)
        for b,others in views.items():
            if b==a:continue
            totals=Counter()
            for y in others:
                flags={k:bool(index[k]&y[k]) for k in FIELDS}
                flags['question_near']=any(nq.hit(t) for t in y['qw'])
                flags['passage_near']=any(nb.hit(t) for t in y['bw'])
                flags['direct_text']=any(flags[k] for k in ('q','body','question_near','passage_near'))
                flags['title_only']=flags['title'] and not flags['direct_text']
                flags['indirect']=flags['component'] and not flags['title'] and not flags['body']
                totals.update({k:int(v) for k,v in flags.items()})
            pairs[a+'>'+b]=dict(n=len(others),**totals)
    return dict(profiles=profiles,closure=sizes,pairs=pairs)

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'extend46/STOP').exists()
    views={k:[row(x,k.split('/')[0]) for x in read(k)] for k in HASH}
    data=tally(views)
    assert not (J/'extend46/STOP').exists()
    return dict(source=h(Path(__file__)),pinned=HASH,unicode=u.unidata_version,history_only=True,
                scope='Visible historical inputs only. No support, answer, outcome, raw or new data. No release decision.',**data)
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
