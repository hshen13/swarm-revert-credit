"""Label side only. Require complete replayed records for every predeclared arm in one dataset.
No generation imports. Keep labels, hidden clusters and private archives in separate processes.
The independent archive reviewer must issue the external release digest after full CPU replay.
"""
from pathlib import Path
import importlib.util
import re
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_qa56',D.parent/'answer56/score.py')
qa=importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)
need=qa.require
digest=qa.digest

def paired(plans,records,release,*,plan_pin,release_pin,cluster_pin,clusters,load_labels,binary_policy):
    """Aggregate the same three eligible waves separately from the fourth.
    release = {arm: {protocol: {records: canonical hash, replay: full inventory hash}}}.
    plans[arm] is the externally pinned common blind plan for each protocol.
    All arms must contain the same seed / question / ordinal and position schedule.
    """
    need(type(binary_policy) is bool and callable(load_labels),'explicit scoring mode and delayed label loader')
    plans=qa._snapshot(plans,plan_pin)
    release=qa._snapshot(release,release_pin)
    need(plans and set(plans)==set(release)==set(records),'missing arms')
    private={}
    first=None
    seen=set()
    for arm,by in plans.items():
        need(set(by)==set(records[arm])==set(release[arm])=={'natural','fixed'},'missing protocol')
        if first is None:first=by
        need(by==first and [x for x in by['natural'] if x['wave']<4]==by['fixed'],'common slots differ')
        private[arm]={}
        for p,plan in by.items():
            x=release[arm][p]
            need(set(x)=={'records','replay'} and type(x['replay']) is str and
                 re.fullmatch('[0-9a-f]{64}',x['replay']),'missing archive verification')
            need(all(r['cluster']==r['question'] for r in plan),'nonblind cluster')
            qa.errors.sealed(plan,dict(complete=True,n_rows=len(plan),archive_sha256=x['records'],
                             plan_sha256=digest(plan),protocol=p))
            rows=qa._snapshot(records[arm][p],x['records'])
            qa._validate_records(plan,rows,p)
            private[arm][p]=rows
        h=release[arm]['natural']['replay']
        need(h==release[arm]['fixed']['replay'] and h not in seen,'mismatched or repeated replay receipt')
        seen.add(h)
    from collections import Counter
    counts=Counter((x['question'],x['seed'],x['rollout'],x['wave']) for x in first['natural'])
    need(len(set(counts.values()))==1 and all(counts[q,s,r,w]>0 for q,s,r,_ in counts for w in range(1,5)),
         'unequal draws or incomplete board')
    # Clusters are a separate, precommitted question-to-cluster projection, never an inference input.
    pairs=qa._snapshot(clusters,cluster_pin)
    questions={z['question'] for z in first['natural']}
    need(type(pairs) is list and all(type(row) is list and len(row)==2 and
         all(type(n) is int and n>=0 for n in row) for row in pairs) and
         len(pairs)==len(questions) and set(dict(pairs))==questions,'bad cluster projection')
    hidden=dict(pairs)
    labels=load_labels()
    output={}
    for arm,by in plans.items():
        output[arm]={}
        for p in ('natural','fixed'):
            ranges=(('all',None),('common',3),('wave4',4)) if p=='natural' else (('common',3),)
            for name,wave in ranges:
                ix=[i for i,z in enumerate(by[p]) if wave is None or
                    (wave==3 and z['wave']<=3) or (wave==4 and z['wave']==4)]
                plan=[dict(by[p][i],cluster=hidden[by[p][i]['question']]) for i in ix]
                rows=[private[arm][p][i] for i in ix]
                output[arm][p+'_'+name]=qa.score(plan,rows,labels,plan_sha256=digest(plan),
                    records_sha256=digest(rows),protocol=p,binary_policy=binary_policy)
    return dict(plan=plan_pin,release=release_pin,clusters=cluster_pin,results=output)
