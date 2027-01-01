"""Historical MuSiQue projections only. No label, answer, model, or revised decision."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
import importlib.util,json,os

H='e976831abbda3ba8bb0c94e8af844b647e7c0f989e9d449937604b43fd67ba11'
OUTPUT='525164f544ff7b339370e87f568b732183446ba565f473b8d5f8f9248848a69d'
NAMES=('route','hand','paragraph_sub','paragraph','sentence_sub','sentence')
FULL=frozenset(NAMES)

def match(value,doc):
    return bool(value) and (' '+value+' ') in (' '+doc+' ')

def edge(value,hand,para,sentence):
    assert value and any(value in x for x in hand)
    possible={'route'}
    if any(match(value,x) for x in hand):possible.add('hand')
    for n,doc in [('paragraph',para),('sentence',sentence)]:
        if value in doc:possible.add(n+'_sub')
        if match(value,doc):possible.add(n)
    assert 'paragraph' not in possible or 'hand' in possible
    return frozenset(possible)

def dag(v,norm,q,row,board):
    docs=[norm(p) for p in q['evidence']]
    hands=v.hands_for(q)
    links={(w['wave'],r['reader']):r['triggers'] for w in row['waves'] for r in w['readers']}
    masks=[]
    for j,c in enumerate(board):
        w,r,p=c['wave'],c['reader'],c['paragraph']
        assert p in hands[r] and c['sentence'] in q['evidence'][p].partition('\n')[2]
        hand=[docs[k] for k in hands[r]]
        assert c['key']==q['evidence'][p].partition('\n')[0]
        sent=norm(c['sentence'])
        parents={}
        expected=set()
        for i,b in enumerate(board[:j]):
            if b['wave']+1!=w or b['reader']==r:continue
            val=norm(b['value'])
            if b['value'] in links[w,r]:expected.add(i)
            if val and any(val in x for x in hand):
                parents[i]=edge(val,hand,docs[p],sent)
        assert parents.keys()==expected and bool(parents)==(w>1)
        masks.append(parents)
    return masks,links

def paths(i,masks):
    lost={i:FULL}
    for j in range(i+1,len(masks)):
        par=masks[j]
        if par and par.keys()<=lost.keys():
            lost[j]=frozenset().union(*(lost[k]&s for k,s in par.items()))
            assert 'route' in lost[j]
    return lost

def groups(v,d,q,row,board,links,masks,i,pat):
    a,b,c,e,f,g=pat
    root=board[i]['wave']
    strict=paths(i,masks)
    assert [x for j,x in enumerate(board) if j not in strict]==v.edit(board,links,i,True)[0]
    hard=set(strict)-{i}
    if not hard:
        assert b==c and f==g
        return {}
    one=d.replay(v,row,q,i,True,1)
    rd=d.replay(v,row,q,i,True,None)
    keep={d.slot(x) for x in rd}
    repaired={j for j in hard if d.slot(board[j]) not in keep}
    assert repaired=={j for j,x in enumerate(board) if j!=i and d.slot(x) not in keep}
    interactions=sorted((g,b))!=sorted((f,c))
    result={}
    for arm,dead,diff in [('fixed',hard,b!=c),('recheck',repaired,f!=g)]:
        next_wave={j for j in dead if board[j]['wave']==root+1}
        deeper=dead-next_wave
        assert not diff or deeper
        if arm=='recheck':
            assert {j for j,x in enumerate(board) if j!=i and d.slot(x) not in {d.slot(t) for t in one}}==next_wave
        for j in dead:assert masks[j].keys()<=dead|{i}
        for name,keys in [('next',next_wave),('deep',deeper),('interaction',deeper if interactions else set())]:
            if keys:result[arm+'_'+name]=[strict[k] for k in keys]
    return result

class Tally:
    def __init__(self):
        self.sums=defaultdict(Counter)
        self.questions=defaultdict(set)
        self.total=Counter()
    def add(self,question,labels):
        self.total['roots']+=1
        for group,rows in labels.items():
            for field in NAMES:
                num=sum(field in s for s in rows)
                key=group,field
                self.sums[key].update(pairs=num,roots=int(num>0))
                if num:self.questions[key].add(question)
    def result(self):
        return dict(total=self.total,groups={g:{k:dict(self.sums[g,k],questions=len(self.questions[g,k]))
                 for k in NAMES} for g in sorted({x[0] for x in self.sums})})

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    p=Path(__file__).resolve().parents[1]/'audit91/archive91.py'
    if not p.is_file():p=Path('/dev/shm/arr_swarm_extend46/archive91.gg3qj3/archive91.py')
    assert p.resolve()==p and sha256(p.read_bytes()).hexdigest()==H
    spec=importlib.util.spec_from_file_location('historical',p)
    u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    original=u.run
    old=u.patterns
    allrows,collapsed=Tally(),Tally()
    def run(v,d,g,tasks,run,h,common):
        n=0
        norm=lru_cache(maxsize=8192)(v.norm)
        def handler(v,d,q,row):
            nonlocal n
            selected=[allrows]
            if n>=64 or run.startswith('F-CS-'):selected.append(collapsed)
            n+=1
            for t in selected:t.total['boards']+=1
            board=row['waves'][-1]['board']
            masks,links=dag(v,norm,q,row,board)
            for i,ev in enumerate(old(v,d,q,row)):
                strata=groups(v,d,q,row,board,links,masks,i,ev[1])
                for t in selected:t.add(q['id'],strata)
                yield ev
        u.patterns=handler
        z=original(v,d,g,tasks,run,h,common)
        assert n==512
        return z
    u.run=run
    data=u.main()
    canon=json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    assert sha256(canon.encode()).hexdigest()==OUTPUT
    assert allrows.total==dict(boards=10240,roots=105498) and collapsed.total['boards']==9280
    return dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),engine=H,verified_archive=OUTPUT,
                training_only=True,all=allrows.result(),collapsed=collapsed.result())
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
