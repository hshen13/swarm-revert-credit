"""Strictly equal visible-card counts. No labels, model outputs or policy IDs as features."""
from collections import Counter
from hashlib import sha256
import math, re
CAPS = (1,2,4,8)
RULES = ('first','recent','random','bm25')
ARMS = ('F-GS','F-CS','S','Posted')

def words(t):
    return re.findall(r'[^\W_]+',t.casefold())

def ranks(q,board,item,seed):
    n=len(board)
    order=list(range(n))
    def priority(i):
        return sha256(f'replay34/{item}/{seed}/{i}'.encode('ascii')).digest()
    terms=sorted(set(words(q)))
    docs=[Counter(words(' '.join(c[k] for k in ('key','value','sentence')))) for c in board]
    mean=sum(sum(d.values()) for d in docs)/max(n,1)
    df={t:sum(t in d for d in docs) for t in terms}
    idf={t:math.log1p((n-f+.5)/(f+.5)) for t,f in df.items()}
    def score(d):
        reg=1.5*(.25+.75*sum(d.values())/(mean or 1))
        return sum(idf[t]*d[t]*2.5/(d[t]+reg) for t in terms if t in d)
    scores=[score(d) for d in docs]
    return dict(first=order,recent=order[::-1],random=sorted(order,key=priority),
                bm25=sorted(order,key=lambda i:(-scores[i],i)))

def views(q,boards,item,seed):
    assert len(boards)==len(ARMS)
    least=min(map(len,boards))
    ranking=[ranks(q,b,item,seed) for b in boards]
    yield 'full',0,[list(range(len(b))) for b in boards]
    yield 'empty',0,[[] for _ in boards]
    for rule in RULES:
        last=[set() for _ in boards]
        for k in CAPS:
            m=min(k,least)
            keep=[sorted(d[rule][:m]) for d in ranking]
            for j,idx in enumerate(keep):
                assert len(idx)==len(set(idx))==m and last[j]<=set(idx)
                assert all(0<=t<len(boards[j]) for t in idx)
                last[j]=set(idx)
            yield rule,k,keep
