"""Recheck split isolation across all six new blocks and the source split."""
from pathlib import Path
import sys,json,re,string,itertools,hashlib
from collections import defaultdict
D=Path(__file__).resolve().parent
QA=D.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def norm(s):
    return ' '.join(re.sub(r'\b(?:an|a|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def load(p):return [json.loads(x) for x in p.read_text('utf8').splitlines()]
class Block:
    def __init__(self,items):
        self.ids=set();self.q=set();self.b=set();self.t=set();self.g=set()
        for x in items:
            assert set(x)=={'id','question','evidence'}
            self.ids.add(x['id'].split(':')[-1]);self.q.add(norm(x['question']))
            for ev in x['evidence']:
                title,body=ev.split('\n',1)
                if norm(title):self.t.add(norm(title))
                s=norm(body)
                assert s
                self.b.add(s)
                tokens=s.split()
                self.g.update(tuple(tokens[i:i+8]) for i in range(len(tokens)-7))
        assert len(self.ids)==len(items)==len(self.q)
def near(xs,ys):
    order=defaultdict(list)
    for t in ys:
        y=set(t.split())
        order[len(y)].append(y)
    n=0
    for t in xs:
        x=set(t.split())
        for size in range((4*len(x)+4)//5,5*len(x)//4+1):
            for y in order.get(size,()):
                count=len(x&y)
                if 5*count>=4*(len(x)+len(y)-count):n+=1
    return n
def main():
    tests={}
    blocks={}
    for ds in ('hotpot','wiki'):
        d=D/'stratified'/ds/'plan/clean'
        audit=read(d/'split_audit.json')
        for n,h in audit['files_sha256'].items():assert sha(d/n)==h
        split=read(d/'split.json')
        for name,count in [('train',128),('dev',50),('held',300)]:
            p=QA/'inputs'/ds/'items.json' if name=='held' else d/(name+'.inputs.jsonl')
            rows=read(p) if name=='held' else load(p)
            if name=='held':assert sha(p)==audit['held_inputs']
            assert [x['id'] for x in rows]==split[name] and len(rows)==count
            if name=='train':
                labs=load(d/'train.labels.jsonl')
                assert [x['id'] for x in labs]==split[name] and all(set(g)=={'id','answers'} and len(g['answers'])==1 for g in labs)
            blocks[ds+'/'+name]=Block(rows)
    for k in ('train','dev','held'):
        blocks['musique/'+k]=Block(load(QA.parent/'clean_qa_20261221/plan/clean'/(k+'.inputs.jsonl')))
    for a,b in itertools.combinations(blocks,2):
        if not any(x in ('hotpot/train','hotpot/dev','wiki/train','wiki/dev') for x in [a,b]):continue
        l,r=blocks[a],blocks[b]
        stats={k:len(getattr(l,k)&getattr(r,k)) for k in ['ids','q','b','t','g']}
        stats.update(near_questions=near(l.q,r.q),near_passages=near(l.b,r.b))
        assert sum(stats.values())==0,(a,b,stats)
        tests[a+' vs '+b]=stats
    assert len(tests)==26
    obj=dict(tests=tests,checks=len(tests),held='same 300 absolute IDs per domain',method='Independent comparison of normalized titles, questions, passages, Jaccard >= .80 and 8-word spans.')
    p=D/'stratified/overlap.json'
    if p.exists():assert read(p)==obj
    else:p.write_text(json.dumps(obj,indent=2)+'\n','utf8')
    print(len(tests),'partition pairs verified',sha(p))
if __name__=='__main__':main()
