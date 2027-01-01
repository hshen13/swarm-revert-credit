"""Diagnostic activity, denominators and nonzero gradients by question and action."""
from pathlib import Path
import sys,json,hashlib,string,re
from collections import Counter,defaultdict
def norm(s):return ' '.join(re.sub(r'\b(?:an|a|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
D=Path(__file__).resolve().parent
RAM=(Path(__import__('os').environ['EWR_SCRATCH'])/'fit36')
def one(ds,h):
    work=RAM/ds
    d=work/'results/clean_train'/h
    labels={x['id']:set(map(norm,x['answers'])) for x in map(json.loads,(work/'plan/clean/train.labels.jsonl').read_text('utf8').splitlines())}
    assert len(labels)==128
    c=Counter()
    buckets=defaultdict(Counter)
    for i in range(1,9):
        folder=d/f'update_{i}'
        r=read(folder/'summary.json')
        assert all(sha(folder/k)==v for k,v in r['files'].items())
        rows=read(folder/'rollout.json')['rows']
        adv=read(folder/'advantages.json')['outputs']
        cap=Counter()
        nonzero=Counter()
        hands={}
        for row in rows:
            q=row['problem']
            ep=row['episode']
            ok=any(norm(x['value']) in labels[q] for x in row['waves'][-1]['board'])
            cap[q]+=int(ok)
            for wave in row['waves']:
                for z in wave['readers']:
                    empty=z['share_chars']==0
                    hands[ep,z['call']['action']]=empty
                    assert not empty or not z['posted']
                    c['reader_calls']+=1
                    c['empty_reader_calls']+=int(empty)
                    c['posted']+=int(z['posted'])
        for a in adv:
            q=a['problem']
            if a['advantage']==0:continue
            nonzero[q]+=1
            if a['reader'] is not None:
                c['active_reader_calls']+=1
                empty=hands[a['episode'],a['action']]
                c['active_empty_readers']+=int(empty)
                c['reader_mass']+=abs(a['advantage'])
                c['empty_mass']+=abs(a['advantage'])*int(empty)
            else:c['active_answerer_calls']+=1
        for q in r['questions']:
            b='binary' if labels[q]&{'yes','no'} else 'other'
            for g in (buckets[b],buckets['all']):
                g.update(questions=1,rollouts=4,boards_with_answer=cap[q],absent_four=int(cap[q]==0),zero_advantage=int(nonzero[q]==0))
        c['steps']+=len(r['optimizer_steps'])
        c['zero_gradient_steps']+=sum(a['gradient_norm']==0 for a in r['optimizer_steps'])
        c['duration']+=r['elapsed_this_attempt']
    assert buckets['all']['questions']==128 and c['steps']==64
    if not h.startswith('F-GS'):assert c['active_empty_readers']==0
    return dict(actions=c,questions=buckets)
def main():
    opt={ds:{f'{a}-s{s}':one(ds,f'{a}-s{s}') for a in ['F-GS','F-CS','S'] for s in [1,2,3]} for ds in ('hotpot','wiki')}
    p=D/'exposure.json'
    if p.exists():assert read(p)==opt
    else:p.write_text(json.dumps(opt,indent=2,allow_nan=False)+'\n','utf8')
    print('Training activity',sha(p))
if __name__=='__main__':main()
