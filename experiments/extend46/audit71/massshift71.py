"""Independently recount paired first-update advantage deltas. Training only.
Read only the six committed four-arm batches, never invoke the paired writer.
Export anonymous aggregates. L1 mass is not gradient magnitude.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum,isclose
from pathlib import Path
import json,os

J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46/fit50')
PAIRS={'hard':('F-CS','S','F_CS_vs_S'),'rd':('R0','RD','R0_vs_RD')}


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def summarize(entries,questions):
    values=[x for q,s,x in entries]
    mass=fsum(map(abs,values))
    assert mass>0
    per=defaultdict(list)
    for q,s,x in entries:per[q].append(x)
    assert set(per)==set(questions) and len(per)==16
    signed=[fsum(xs) for xs in per.values()]
    absolute=[fsum(map(abs,xs)) for xs in per.values()]
    hits=Counter(len({s for q,s,x in entries if q==k and x!=0}) for k in questions)
    return dict(actions=len(values),changed=sum(x!=0 for x in values),positive=sum(x>0 for x in values),
        negative=sum(x<0 for x in values),max_abs=max(map(abs,values)),sum_abs=mass,sum_signed=fsum(values),
        largest_action_fraction=max(map(abs,values))/mass,largest_question_fraction=max(absolute)/mass,
        possible_signed_sums_excluding_one_question=[fsum(values)-max(signed),fsum(values)-min(signed)],
        questions_by_seed_hits=[hits[i] for i in range(4)])


def check_pair(ds,seed):
    p=J/f'audit50/paired-{ds}-s{seed}.json'
    pin=sha(p)
    d=json.loads(p.read_bytes())
    assert d['passed'] and d['same_union'] and d['same_initial_weights'] and not d['violations']
    assert d['dataset']==ds and d['seed_index']==seed and d['stage']=='completed'
    copies={}
    questions=None
    ref=None
    for arm in ('F-CS','S','R0','RD'):
        loc=R/ds/'results/clean_train'/f'{arm}-s{seed}'/'update_1'
        summary=loc/'summary.json'
        assert summary.resolve()==summary
        h=sha(summary)
        entry=json.loads(summary.read_bytes())
        assert entry['arm']==arm and entry['seed_index']==seed and entry['step']==1
        if questions is None:questions=entry['questions']
        assert len(set(questions))==len(questions)==16 and entry['questions']==questions
        def read(n):
            z=loc/n
            raw=z.read_bytes()
            assert z.resolve()==z and sha256(raw).hexdigest()==entry['files'][n]
            return json.loads(raw)
        scores=read('scores.json')
        assert scores['scoring']['union_sha256']==d['union_sha256']
        actions=read('advantages.json')['outputs']
        common=[tuple(row.get(k) for k in ('problem','episode','action','text','seed','reader','wave')) for row in actions]
        if ref is None:ref=common
        assert common==ref and {row['problem'] for row in actions}==set(questions)
        assert len({row['episode'] for row in actions})==64 and len({(row['episode'],row['action']) for row in actions})==len(actions)
        copies[arm]=(h,actions)
        assert sha(summary)==h
    published=dict(paired=pin,summaries={a:copy[0] for a,copy in copies.items()})
    by={}
    for mode,(a,b,key) in PAIRS.items():
        values=[(x['problem'],seed,y['advantage']-x['advantage'])
                for x,y in zip(copies[a][1],copies[b][1],strict=True)]
        s=summarize(values,questions)
        stored=d[key]['advantages']['all']
        assert s['actions']==stored['n'] and s['changed']==stored['changed']
        assert all(isclose(s[f],stored[f],abs_tol=1e-12,rel_tol=1e-12) for f in ('sum_abs','sum_signed','max_abs'))
        assert s['questions_by_seed_hits'][1]==stored['affected_questions']
        assert d[key]['advantages']['all_except_cascades']['changed']==0
        published[mode]=s
        by[mode]=values
    published['joint']=dict(both=sum(x!=0 and y!=0 for (_,_,x),(_,_,y) in zip(*by.values(),strict=True)),
        different=sum(x!=y for (_,_,x),(_,_,y) in zip(*by.values(),strict=True)),
        opposite=sum(x*y<0 for (_,_,x),(_,_,y) in zip(*by.values(),strict=True)))
    assert sha(p)==pin
    return questions,by,published


def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    report=dict(training_only=True,script=sha(Path(__file__).resolve()),datasets={})
    for ds in ('wiki','musique'):
        episodes=[check_pair(ds,s) for s in (1,2,3)]
        questions=episodes[0][0]
        assert all(q==questions for q,_,_ in episodes)
        totals={m:summarize([x for _,rows,_ in episodes for x in rows[m]],questions) for m in PAIRS}
        report['datasets'][ds]=dict(seeds=[z for _,_,z in episodes],pooled=totals)
    return report


if __name__=='__main__':
    print(json.dumps(main(),allow_nan=False,sort_keys=True))
