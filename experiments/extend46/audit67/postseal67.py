"""Offline EM evaluation for the one-wave ablation. No generation imports.

Use in a separate process on a verified packet. Precommit the scoring code,
arm list, ordered plans, identities and split before collection. The reviewer
pins all archives and the packet independently of the scoring process. Receipt
integrity cannot establish how the examples were selected or a GPU activated.
"""
from collections import Counter
from itertools import product
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from hashlib import sha256
import re

D=Path(__file__).resolve().parent
J=D.parent

def _load(name,path):
    spec=spec_from_file_location(name,path)
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

qa=_load('_qa56_score',J/'answer56/score.py')
metrics=_load('_depth67_metrics',D/'metrics67.py')
digest=qa.digest
check=qa.require
SCHEDULES=('natural','fixed')
RANGES={'natural':('all','common','wave4'),'fixed':('common',)}
LIMITS='assigned blocks base_calls new calls completion_tokens'
BILL=LIMITS+' posted unposted uncalled reused extra_completion prompt_tokens cached_prompt_tokens uncached_prompt_tokens total_tokens uncached_tokens cut'

def source():
    files=(D/'postseal67.py',D/'metrics67.py',J/'answer56/score.py',J/'answer55/errors.py')
    return digest({p.relative_to(J).as_posix():sha256(p.read_bytes()).hexdigest() for p in files})

def _pin(x):
    return type(x) is str and bool(re.fullmatch('[0-9a-f]{64}',x))

def _shape(obj,keys):
    check(type(obj) is dict and set(obj)==set(keys.split()),'unexpected fields')

def _positions(plans):
    _shape(plans,'natural fixed')
    check([r for r in plans['natural'] if r['wave']<=3]==plans['fixed'],'different common waves')
    qs,seeds,reps=(sorted({v[k] for v in plans['natural']}) for k in ('question','seed','rollout'))
    counts=Counter()
    ix={}
    for p in SCHEDULES:
        seq=plans[p]
        _,draws=qa.errors.sealed(seq,dict(plan_sha256=digest(seq),archive_sha256=digest(seq),
                                           protocol=p,complete=True,n_rows=len(seq)))
        check(draws==[0],'extra draws')
        n=4 if p=='natural' else 3
        groups={}
        for pos in seq:
            q,s,r,w,h=(pos[k] for k in ('question','seed','rollout','wave','reader'))
            check(q==pos['cluster'] and 1<=w<=n and 0<=h<16,'hidden cluster or ineligible position')
            groups.setdefault((q,s,r),[]).append(pos)
            counts[p,q,s,r,w]+=1
        check(list(groups)==list(product(qs,seeds,reps)),'incomplete or reordered design')
        for (q,s,r),g in groups.items():
            check([(z['wave'],z['reader']) for z in g]==sorted((z['wave'],z['reader']) for z in g)
                  and all(counts[p,q,s,r,w] for w in range(1,n+1)),'missing wave or changed order')
        ix[p]=groups
    check(len(set(counts.values()))==1,'unbalanced position sampling')
    return qs,seeds,reps,ix

def _load_table(loader,pin,questions,kind):
    try:obj=loader()
    except Exception:
        raise ValueError('isolated table loader failed') from None
    rows=qa._snapshot(obj,pin)
    check(type(rows) is list and all(type(row) is list and len(row)==2 and type(row[0]) is int for row in rows)
          and [row[0] for row in rows]==questions,'wrong coverage or order')
    if kind=='clusters':
        check(all(type(y) is int and y>=0 for _,y in rows),'invalid hidden cluster')
        return dict(rows)
    return qa._labels(dict(rows),set(questions))

def _stage(plans,plan,seals,review,packet,arms,pins,simulation):
    _shape(pins,'plans plan manifest review packet export_source scoring_source clusters labels')
    check(all(_pin(v) for v in pins.values()) and pins['scoring_source']==source(),'invalid commitments')
    plans=qa._snapshot(plans,pins['plans'])
    plan=qa._snapshot(plan,pins['plan'])
    seals=qa._snapshot(seals,pins['manifest'])
    review=qa._snapshot(review,pins['review'])
    packet=qa._snapshot(packet,pins['packet'])
    _shape(plan,'version simulation design split source policies keys upper')
    _shape(review,'schema simulation plan manifest source policies ledger totals protocols waves')
    _shape(packet,'schema plan manifest review source blocks')
    check(plan['version']==66 and plan['simulation'] is review['simulation'] is simulation
          and review['schema']==('scripted66' if simulation else 'replay66')
          and packet['schema']==('scripted67' if simulation else 'replay67'),'simulation boundary')
    check(_pin(plan['source']) and review['source']==plan['source'] and _pin(review['ledger'])
          and _pin(plan['design']) and _pin(plan['split'])
          and review['plan']==packet['plan']==pins['plan']
          and review['manifest']==packet['manifest']==pins['manifest']
          and packet['source']==pins['export_source'] and packet['review']==pins['review'],'release mismatch')
    check(type(arms) is list and arms and all(type(a) is str and a for a in arms)
          and len(set(arms))==len(arms),'wrong roster')
    qs,seeds,reps,ix=_positions(plans)
    check(len(plan['policies'])==len(review['policies'])==len(arms)*len(seeds),'missing policy')
    blocks=packet['blocks']
    check(type(blocks) is list and type(seals) is list and len(blocks)==len(plan['keys'])==len(seals)
          ==len(arms)*len(seeds)*len(reps)*len(qs)*2==plan['upper']['blocks'],'incomplete blocks')
    seen=set()
    counts={p:Counter() for p in SCHEDULES}
    waves={p:{} for p in SCHEDULES}
    pending={arm:{p:[] for p in SCHEDULES} for arm in arms}
    at=0
    for (arm,seed),policy,receipt in zip(product(arms,seeds),plan['policies'],review['policies'],strict=True):
        _shape(policy,'arm seed policy activation')
        _shape(receipt,'policy base paired')
        identity=policy['policy']
        check((policy['arm'],policy['seed'])==(arm,seed) and type(policy['seed']) is int and
              receipt['policy']==identity and _pin(policy['activation']) and _pin(identity)
              and _pin(receipt['paired']) and identity not in seen,'policy mismatch')
        seen.add(identity)
        refs={p:[] for p in SCHEDULES}
        for p in SCHEDULES:
            for i,(q,r) in enumerate(product(qs,reps)):
                pos=ix[p][q,seed,r]
                key=dict(policy=identity,plan=digest(pos),index=i,protocol=p)
                record,seal=blocks[at],seals[at]
                _shape(seal,'key archive blob extra')
                _shape(record,'key seal rows one')
                check(digest(key)==digest(record['key'])==digest(seal['key'])==digest(plan['keys'][at])
                      and record['seal']==digest(seal),'reassigned block')
                for name in ('archive','blob','extra'):
                    h=seal[name]
                    check(_pin(h) and h not in seen,'duplicate archive')
                    seen.add(h)
                rows,one=record['rows'],record['one']
                check(type(one) is list and len(one)==len(pos),'incomplete one-hop assignment')
                qa._validate_records(pos,rows,p)
                refs[p].append(dict(archive=seal['archive'],plan=key['plan'],policy=identity,rows=digest(rows)))
                for a,row,z in zip(pos,rows,one,strict=True):
                    status=row['status']
                    _shape(z,'H1 R1' if status=='posted' else '')
                    check(all(t is None or type(t) is str and t and t==t.strip()
                              and '\n' not in t and '\r' not in t for t in z.values()),'malformed answer')
                    if status=='posted':
                        # When the deeper edit never removed a later original, the
                        # one-wave request equals its full-depth counterpart.
                        for short,full in [('H1','EWR'),('R1','RD')]:
                            deep=any(c['wave']>a['wave']+1 and c not in row['boards'][full]
                                     for c in row['boards']['factual'])
                            check(deep or z[short]==row['answers'][full],'identical input disagrees')
                    pending[arm][p].append((a,status,dict(row['answers'],**z)))
                    counts[p].update(['assigned',status])
                    waves[p].setdefault(str(a['wave']),Counter()).update(['assigned',status])
                counts[p]['blocks']+=1
                at+=1
        check(receipt['base']==digest(refs),'base rows differ from reviewed inventory')
    total=Counter()
    _shape(review['protocols'],'natural fixed')
    _shape(plan['upper'],LIMITS)
    _shape(review['totals'],BILL)
    for obj in (plan['upper'],review['totals'],*review['protocols'].values()):
        check(type(obj) is dict and all(type(v) is int and v>=0 for v in obj.values()),'invalid count')
    check(digest(waves)==digest(review['waves']),'inconsistent assignment by wave')
    for p,n in counts.items():
        observed=review['protocols'][p]
        _shape(observed,BILL)
        check(observed['prompt_tokens']==observed['cached_prompt_tokens']+observed['uncached_prompt_tokens']
              and observed['total_tokens']==observed['prompt_tokens']+observed['completion_tokens']
              and observed['uncached_tokens']==observed['uncached_prompt_tokens']+observed['completion_tokens']
              and observed['extra_completion']<=observed['completion_tokens']
              and observed['cut']<=observed['calls'],'token budget mismatch')
        check(all(observed[k]==n[k] for k in ('assigned','posted','unposted','uncalled','blocks')) and
              observed['new']+observed['reused']==2*n['posted'] and
              observed['new']+observed['base_calls']==observed['calls'],'protocol budget mismatch')
        total.update(observed)
    check(dict(total)==review['totals'] and total['assigned']==plan['upper']['assigned'] and
          all(0<=total[k]<=limit for k,limit in plan['upper'].items()),'wrong release totals')
    return pending,qs

def _compute(plans,plan,seals,review,packet,*,arms,pins,load_clusters,load_labels,simulation):
    check(callable(load_labels) and callable(load_clusters),'use delayed loaders')
    pins=dict(pins)
    pending,qs=_stage(plans,plan,seals,review,packet,arms,pins,simulation)
    # No later access to any caller-owned plan, packet or review object.
    hidden=_load_table(load_clusters,pins['clusters'],qs,'clusters')
    labels=_load_table(load_labels,pins['labels'],qs,'labels')
    out={}
    for arm,pairs in pending.items():
        out[arm]={}
        for p,assigned in pairs.items():
            converted=[]
            for pos,status,answers in assigned:
                scores={k:int(y is not None and qa._norm(y) in labels[pos['question']])
                        for k,y in answers.items()}
                parsed=tuple(k for k,y in answers.items() if y is not None)
                converted.append((dict(pos,cluster=hidden[pos['question']]),dict(status=status,scores=scores),parsed))
            for name in RANGES[p]:
                group=[z for z in converted if name=='all' or (z[0]['wave']==4)==(name=='wave4')]
                a,y,parsed=zip(*group,strict=True)
                report=metrics.summarize(list(a),list(y),protocol=p)
                all_counts=Counter(k for item in y for k in item['scores'])
                parsed_counts=Counter(k for keys in parsed for k in keys)
                n=report['all']['statuses']['posted']
                report['readouts']={}
                for k in metrics.BRANCHES:
                    check(all_counts[k]==(len(a) if k in metrics.INTACT else n),'unpaired readout')
                    report['readouts'][k]=dict(assigned=all_counts[k],parsed=parsed_counts[k],
                                               unparsed=all_counts[k]-parsed_counts[k])
                out[arm][p+'_'+name]=report
    return dict(schema='simulation67' if simulation else 'postseal67',commitment=digest(pins),
                scope='Post-seal EM errors of static edits against regenerated continuations. No training effect.',
                results=out)

def score(plans,plan,seals,review,packet,*,arms,pins,load_clusters,load_labels):
    """Real replay only. Loaders return sorted [[anonymous_id, value], ...]
    where value is a cluster index or a nonempty list of answer aliases.
    """
    return _compute(plans,plan,seals,review,packet,arms=arms,pins=pins,
                    load_clusters=load_clusters,load_labels=load_labels,simulation=False)
