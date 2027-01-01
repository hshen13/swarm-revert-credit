"""CPU-only reinspection of fit50 MuSiQue training. Stdin arguments J k SHA.
Read final training receipts and aggregate root events by question internally.
Never export example identities or scores attached to text. No inference.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,os,re,sys

def same(first):
    events=first[1]
    counts=Counter()
    for _,_,_,rc,d in events:
        x,y=d['S_vs_FCS'],d['RD_vs_R0']
        assert y-x==d['interaction']
        if x or y:assert rc['hard_lost']
        counts.update(roots=1,changed_x=int(x!=0),changed_y=int(y!=0),
                      changed_both=int(x!=0 and y!=0),equal_nonzero=int(x==y!=0),
                      exclusive=int((x!=0)!=(y!=0)),different=int(y!=x),
                      opposite=int((x<0<y) or (y<0<x)),x_pos_y_neg=int(y<0<x),x_neg_y_pos=int(x<0<y),
                      different_with_restoration=int(x!=y and rc['saved_original_descendants']>0))
    return dict(counts)

def coverage(pairs,universe):
    assert 2<=len(pairs)<=5
    rows=[]
    for cohort in pairs:
        assert len(cohort)==4 and all(x<=universe for x in cohort)
        rows.append({q:sum(q in x for x in cohort) for q in universe})
    # One observation per question. Histograms identify no individual.
    n=len(rows)
    t=Counter(sum(row[q]>0 for row in rows) for q in universe)
    arms=Counter(sum(row[q] for row in rows) for q in universe)
    both=Counter()
    for q in universe:
        if all(row[q] for row in rows):
            both.update(common=1,common_arm=int(any(all(q in group[i] for group in pairs) for i in range(4))))
    return dict(per_seed=[[sum(v==i for v in row.values()) for i in range(5)] for row in rows],
                number_of_seeds=[t[i] for i in range(n+1)],
                number_of_runs=[arms[i] for i in range(n*4+1)],
                every_seed=both['common'],every_seed_same_arm=both['common_arm'])

def run(j,k,pin):
    assert __debug__ and 2<=k<=5 and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert j==Path('/workspace/arr_swarm/rounds/extend46') and re.fullmatch('[0-9a-f]{64}',pin)
    code=j/'audit62/overlap.py'
    assert sha256(code.read_bytes()).hexdigest()=='83179a921f4c283e5794a54b3839bb096e74af7b6fe73ba1d5c8df727072da2e'
    sys.path.insert(0,str(code.parent))
    import overlap as module
    assert Path(module.__file__).resolve()==code
    g=module.g
    v,tasks,_=g.validate_runtime()
    assert not v.BINARY46 and len(tasks)==128
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    src=Path(snapshot(v.BASE))
    assert src.name==v.REV
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(src,local_files_only=True))
    out=dict(script=pin,helper=g.sha(code),runtime=g.RUNTIME,dataset='musique',seeds=list(range(1,k+1)),
             scope='Same 128 training questions across four arms and seeds. Descriptive overlap, no evaluation.',
             first=[],overlap_pins=[],questions={})
    events={label:[] for label in module.LABELS}
    for s in range(1,k+1):
        path=code.parent/f'overlap-musique-4-s{s}.json'
        h=g.sha(path)
        record=g.read(path,h)
        heads=[a+f'-s{s}' for a in module.a.MODES]
        assert heads==record['heads'] and set(heads)==set(record['runs'])
        assert record['runtime']==g.RUNTIME and record['script']==out['helper']
        first=None
        bins=[]
        for head in heads:
            block,sets,ref=module.profile(head,v,tasks,prompts)
            if first is None:first=block
            assert block==first and ref==record['runs'][head] and block[0]==record['first_union']
            bins.append(sets)
        for label in module.LABELS:
            terms=[d[label] for d in bins]
            tally=Counter(''.join('1' if q in x else '0' for x in terms) for q in tasks)
            assert dict(tally)==record['questions'][label]
            events[label].append(terms)
        assert h==g.sha(path)
        out['first'].append(same(first))
        out['overlap_pins'].append(h)
    for name,cohorts in events.items():
        out['questions'][name]=coverage(cohorts,set(tasks))
    return out

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),sort_keys=True,allow_nan=False))
