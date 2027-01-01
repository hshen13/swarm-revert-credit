"""Loss-contrast bounds from anonymous frequencies, no estimate of any response."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import isclose
from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
sys.path.insert(0,str(D))
import questions91 as q
PAT='525164f544ff7b339370e87f568b732183446ba565f473b8d5f8f9248848a69d'
QUEST='f7a3eaf526cda9d76b42a15fe0c5af75881d3932f5210d20434383c774b55e68'
VECTORS={
    'h1':(-1,1,0,0,0,0), 'hard':(0,-1,1,0,0,0), 'full0':(-1,0,1,0,0,0),
    'r1':(0,0,0,-1,1,0), 'rd':(0,0,0,0,-1,1), 'full1':(0,0,0,-1,0,1),
    'first_I':(1,-1,0,-1,1,0), 'deep_I':(0,1,-1,0,-1,1), 'full_I':(1,0,-1,-1,0,1)}
def verify(ok):
    if not ok:raise ValueError('inconsistent historical exposure')
def read(p,h=None):
    b=p.read_bytes()
    if h is not None:verify(sha256(b).hexdigest()==h)
    return json.loads(b)
def valid(pat):
    verify(type(pat) is str and len(pat)==6 and ''.join(dict.fromkeys(pat))=='012345'[:len(set(pat))])
def direct(l):
    a,b,c,d,e,f=l
    return dict(h1=b-a,hard=c-b,full0=c-a,r1=e-d,rd=f-e,full1=f-d,
        first_I=e-d-b+a,deep_I=f-e-c+b,full_I=f-d-c+a)

@lru_cache(None)
def sizes(pat):
    valid(pat)
    out={}
    for key,weights in VECTORS.items():
        grouped=Counter()
        for i,w in zip(pat,weights,strict=True):grouped[i]+=w
        verify(sum(grouped.values())==0)
        out[key]=sum(x for x in grouped.values() if x>0)
    observed=q.flags(pat)
    verify(all(bool(x)==observed[k] for k,x in out.items()))
    return out

def exhaustive(pat):
    """For the factual anchor, loss is |actual-static| for each binary draw."""
    valid(pat)
    bounds=sizes(pat)
    rows=set()
    for scores in product((0,1),repeat=len(set(pat))):
        for actual in (0,1):
            actual_losses=[abs(actual-scores[int(i)]) for i in pat]
            effects=direct(actual_losses)
            verify(effects['first_I']+effects['deep_I']==effects['full_I'])
            rows.add(tuple(effects.values()))
    for i,(name,limit) in enumerate(bounds.items()):
        verify((min(x[i] for x in rows),max(x[i] for x in rows))==(-limit,limit))
    return len(rows)

def bins(doc):
    out=Counter()
    for n,w,k,c in doc:
        verify(all(type(i) is int for i in (n,w,c)) and 1<=n<=64 and 1<=w<=4 and c>0)
        valid(k)
        verify((n,w,k) not in out)
        if k[1]!=k[2] or k[4]!=k[5]:verify(w<=2)
        if w==4:verify(k[0]==k[1]==k[2] and k[3]==k[4]==k[5])
        out[n,w,k]=c
    return out
def tally(b):
    cnt=Counter()
    for (n,w,k),m in b.items():
        for name,hit in q.flags(k).items():
            cnt[name]+=int(hit)*m
    return cnt
def check_hist(scope,d):
    verify(d['boards']=={'all':10240,'first':1280,'after':8960,'collapse_first':9280}[scope])
    verify(d['questions']=={'all':128,'first':16,'after':112,'collapse_first':128}[scope])
    verify(set(d['table'])==set(q.NAMES))
    for row in d['table'].values():
        h=row['histogram']
        verify(len(dict(h))==len(h) and all(type(k) is type(n) is int and k>=0 and n>0 for k,n in h))
        verify(sum(k*n for k,n in h)==row['roots'] and sum(n for k,n in h)==d['questions'])
        verify(sum(n for k,n in h if k)==row['questions']<=row['boards']<=min(row['roots'],d['boards']))
def summarize(b,count):
    ans={}
    for key in VECTORS:
        width=Counter();wave=Counter();bound=Fraction()
        for (n,w,k),m in b.items():
            z=sizes(k)[key]
            width[z]+=m
            bound+=Fraction(z*m,n)
            if z:wave[w]+=m
        limit=sum(x*y for x,y in width.items())
        ans[key]=dict(nonzero_possible=sum(wave.values()),max_abs_sum=limit,
                      root_mean_limit=limit/sum(b.values()),slot_mean_limit=limit/(64*count),
                      board_mean_limit=float(bound/count),board_mean_fraction=str(bound/count),
                      widths=dict(width),wave=dict(wave))
    return ans
def verify_run(name,v,ref,previous,questions):
    verify(ref['receipt']==v['receipt']==previous['receipt'])
    total=ref['summary']
    a=bins(v['patterns']);first=bins(v['first'])
    verify(first<=a and sum(first.values())==ref['steps'][0]['roots'])
    by_n=Counter();h=Counter()
    for (n,w,k),m in a.items():by_n[n]+=m
    for n,c in v['board_sizes']:
        verify(type(n) is type(c) is int and 0<=n<=64 and c>0 and n not in h)
        h[n]=c
    verify(sum(h.values())==512 and by_n==Counter({i:i*z for i,z in h.items() if i}))
    verify(sum(a.values())==total['roots']==previous['total']['post_n'])
    counts=tally(a)
    verify(counts==Counter(questions['heads'][name]))
    for label,tag in [('hard','visible_h'),('rd','visible_r')]:
        cc=total[label]['all']['counts']
        verify(counts[label]==v['counts'][tag]==cc['visible_changed']==cc['deep']==v['counts'][label])
        verify(v['counts'][label+'_boards']==total[label]['deep']['rollouts'])
        verify(counts[{'hard':'full0','rd':'full1'}[label]]<=cc['cascade']+cc['changed_insertions'])
    return a,first,h
def audit():
    verify(__debug__)
    p=read(E/'audit91/patterns.json',PAT)
    y=read(E/'audit91/questions.json',QUEST)
    verify(sha256((D/'questions91.py').read_bytes()).hexdigest()==y['script'])
    verify(p['script']==q.H==y['engine'] and y['archive_sha256']==PAT)
    verify(p['order']==['Card','H1','EWR','R0','R1','RD'])
    pins=read(D/'pins-musique.json',p['pinned'])
    verify(len(pins)==20 and set(pins)==set(p['runs'])==set(y['heads']))
    prefix=read(E/'audit91/prefix-musique.json','b8c35b3ed1d69ca28166868de2a613e79ec13c4a9358e47ee1bfd74e851d2cea')['runs']
    depth79=read(J/'audit79/depth.json')
    previous=depth79['aggregate_limits']
    total=Counter();first=Counter();sizes_board=Counter();seeds={};arm_totals={}
    for k in range(1,6):
        path=E/'audit63'/('depth-musique-'+'+'.join(f'{a}-s{k}' for a in ('R0','RD','F-CS','S'))+'.json')
        prior=read(path)
        verify(prior['script']==p['depth'])
        for a in ('R0','RD','F-CS','S'):
            name=f'{a}-s{k}'
            obj=p['runs'][name]
            verify(obj['receipt']==pins[name])
            b,f,h=verify_run(name,obj,prior['runs'][name],prefix[name],y)
            verify(f==seeds.setdefault(k,f))
            total.update(b);first.update(f);sizes_board.update(h)
            arm_totals.setdefault(a,Counter()).update(b)
    verify(sum(total.values())==previous['posted_roots'] and sizes_board[0]==previous['empty'])
    verify(sum(sizes_board.values())==previous['episodes'])
    verify(set(y['counts'])=={'all','first','after','collapse_first'})
    copy=Counter()
    for f in seeds.values():copy.update(f)
    for scope,b in [('all',total),('first',first),('after',total-first),('collapse_first',total-first+copy)]:
        d=y['counts'][scope]
        check_hist(scope,d)
        cnt=tally(b)
        verify(all(d['table'][k]['roots']==cnt[k] for k in q.NAMES))
    limits=summarize(total,previous['episodes'])
    for name,old in [('hard','hard'),('rd','rd'),('deep_I','interaction')]:
        actual=limits[name]['board_mean_limit']
        if name=='deep_I':
            verify(limits[name]['board_mean_fraction']==depth79['fraction'])
            verify(actual==depth79['absolute_upper'] and actual<=previous['interaction_abs_cap'])
            t=y['counts']['all']['table'][name]
            verify(t['questions']==depth79['full']['prompt']['questions'] and t['roots']==previous['candidate_roots'])
        else:verify(isclose(actual,previous[old+'_abs_cap'],abs_tol=1e-14))
    freq=Counter()
    for (n,w,k),c in total.items():freq[k]+=c
    for k in freq:exhaustive(k)
    verify(sum(v['counts']['pair_boards'] for v in p['runs'].values())==y['counts']['all']['table']['deep_union']['boards'])
    return dict(patterns=freq,limits=limits,arms={a:summarize(b,2560) for a,b in arm_totals.items()},
                empty=sizes_board[0],counts=y['counts'],exposures=sum(total.values()),input_sha=PAT,
                scope='Historical prompt equality. Bounds on differences, not re-answer estimates or new data.')
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True,allow_nan=False))
