"""Offline consistency checks for source transfer, target fits and allocation."""
import csv
from collections import Counter
from pathlib import Path
import json, sys, hashlib, math, re
C=Path(__file__).resolve().parent
Q=C/'qa'
T=Q/'qa36'
A=C/'team'
sys.path[:0]=[str(Q),str(T)]
import verify,compare
from parse_split import allocation

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def pins(p):
    rows=[s.split('  ') for s in p.read_text('utf8').splitlines()]
    out={k:v for v,k in rows}
    assert len(out)==len(rows) and all(re.fullmatch('[0-9a-f]{64}',h) for h in out.values())
    return out
def table(rows):return {(r['arm'],r['rule'],r['k']):r for r in rows}
def export(name,rows):
    fields=list(rows[0])
    with (Path(sys.argv[1])/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields)
        out.writeheader()
        out.writerows(rows)
def bindings():
    src=read(C/'sources.json')
    for n,x in src.items():
        assert sha(C.parent/n)==x['released']
    for p in [Q/'freeze.sha256',Q/'team.sha256',Q/'follow.sha256',T/'train.sha256',T/'evaluation.sha256',T/'finished.sha256']:
        for n,h in pins(p).items():
            q=p.parent/n
            if q.exists():
                k=q.relative_to(C.parent).as_posix()
                assert src.get(k,{'original':sha(q)})['original']==h,k
            else:
                assert n.endswith(('.jsonl','/items.json','/split.json')),n
    assert sha(C/'legacy/verify_train.py')=='40327cbf4ade77352849aa3e6eb4bb9830db2decbab43dc0d06373f123550f47'
    assert sha(C.parent/'followup/code/swarm/clean_train.py')=='6020cc7f338f9f3b824f695254dd4c9237b63da45a038dd28191db368405b805'
    assert read(Q/'out/plan.json')['sha']==sha(Q/'freeze.sha256')
    assert read(Q/'out/sealed.json')['freeze']==sha(Q/'follow.sha256')
    assert read(Q/'out/receipt.json')['seal']==sha(Q/'out/sealed.json')
    overlaps=read(T/'stratified/overlap.json')
    assert overlaps['checks']==len(overlaps['tests'])==26 and not any(any(v.values()) for v in overlaps['tests'].values())
    assert len(pins(T/'completed.sha256'))==20
    for ds in ('hotpot','wiki'):
        ix=read(Q/(ds+'-index.json'))
        labels=read(Q/'inputs'/ds/'clusters.json')
        assert len(set(ix['rows']))==len(ix['rows'])==300 and max(ix['rows'])<ix['total'] and min(ix['rows'])>=0
        assert labels==ix['clusters_by_row'] and len(set(labels))==ix['clusters']
        assert hashlib.sha256(json.dumps(labels,separators=(',',':')).encode()).hexdigest()==compare.PINS[ds]
        assert ix['items_sha256']==pins(Q/'freeze.sha256')[f'inputs/{ds}/items.json']
        audit=read(T/'stratified'/ds/'plan/clean/split_audit.json')
        assert audit['held_inputs']==ix['items_sha256']
        assert len(set((i,j) for i,j,t in audit['rows']))==len(audit['rows'])==178
        assert Counter(t for i,j,t in audit['rows'][:128])==audit['training_types']
        assert sum(audit['official_counts'].values())==audit['total']
        runtime=pins(T/ds/'runtime.sha256')
        for n,h in audit['files_sha256'].items():
            assert h==pins(T/'train.sha256')[f'stratified/{ds}/plan/clean/{n}']
            if n!='dev.inputs.jsonl':assert runtime['plan/clean/'+n]==h
        assert runtime['plan/clean/overlap.json']==sha(T/'stratified/overlap.json')
        assert read(Q/(ds+'-robust-plan.json'))['script']==src['cross/qa/robust.py']['original']
        d=T/ds/'target'
        seal=read(d/'sealed.json')
        plan=read(d/'plan.json')
        assert plan['inputs']==ix['items_sha256'] and plan['dataset']==ds
        assert plan['model']==read(Q/'out/plan.json')['model'] and plan['settings']==sha(Q/'freeze.sha256')
        assert plan['heads']==sha(d/'heads.json') and plan['seeds']==[1,2,3]
        assert set(read(d/'heads.json'))=={f'{a}-s{s}' for a in verify.ARMS for s in range(1,4)}
        assert plan['training']==sha(T/'completed.sha256') and plan['code']==sha(T/'evaluation.sha256')
        assert seal['plan']==sha(d/'plan.json') and seal['stack']==sha(Q/'out/stack.json')
        assert seal['base']==sha(Q/'out/sealed.json') and seal['source_metrics']==read(Q/'out/receipt.json')['metrics'][ds]
        assert read(d/'receipt.json')['seal']==sha(d/'sealed.json')
    print('PASS. Manifest links, 26 overlap reports, selected row inventories and target seals.')

def activity():
    records=read(T/'exposure.json')
    rows=[]
    for ds,heads in records.items():
        assert set(heads)==set(read(T/ds/'target/heads.json'))
        audit=read(T/'stratified'/ds/'plan/clean/split_audit.json')
        for a in verify.ARMS:
            acts,allq,binary=Counter(),Counter(),Counter()
            for s in (1,2,3):
                item=heads[f'{a}-s{s}']
                v=item['actions']
                qs=item['questions']
                assert qs['all']['questions']==128 and qs['all']['rollouts']==512 and v['steps']==64
                assert qs['binary']['questions']==audit['yes_no']==qs['binary']['zero_advantage']
                assert Counter(qs['all'])==Counter(qs['binary'])+Counter(qs['other'])
                assert 0<=v['zero_gradient_steps']<=64 and 0<=v['empty_mass']<=v['reader_mass']
                if a!='F-GS':assert v['empty_mass']==v['active_empty_readers']==0
                acts.update(v)
                allq.update(qs['all'])
                binary.update(qs['binary'])
            rows.append(dict(dataset=ds,arm=a,**acts,**allq,binary_presentations=binary['questions'],
                             binary_zero=binary['zero_advantage'],empty_mass_pct=100*acts['empty_mass']/acts['reader_mass']))
    export('exposure',rows)
    print('Training hours summed across 18 fits',round(sum(r['duration'] for r in rows)/3600,3))

def allocation_checks():
    data=read(A/'summary.json')
    seal=data['seal']
    assert seal==read(A/'seal.json') and seal['design']==sha(Q/'team.sha256') and seal['stack']==sha(A/'stack.json')
    assert seal['n']==45*256==sum(r['total'] for r in data['scores'])
    assert len(data['sender_failures_per_256'])==10 and not any(data['sender_failures_per_256'].values())
    assert allocation('ANSWER: 0 1 2')==[0,1,2] and allocation('ANSWER: 0 1 2\nextra') is None
    assert len(data['scores'])==21
    for r in data['scores']:
        assert len(r['by_seed'])*256==r['total'] and sum(r['by_seed'])==r['correct']==0
        assert r['valid']==r['relative_product']==r['em']==0 and r['trunc']==100 and r['completion']==192
        if r['rule'] in ('own','fixed'):assert r['both_valid_senders']==100
    totals=read(A/'call_counts.json')
    assert len(totals)==10 and sum(v['distinct'] for v in totals.values())==data['distinct_allocator_calls']
    for v in totals.values():
        assert v['at_limit']==v['distinct'] and v['tokens']==192*v['distinct'] and v['parsed']==0
    print('Distinct base allocator calls',totals['base']['distinct'])
    gaps=[]
    for kind,n in [('block',64),('counts',20)]:
        assert len(data[kind])==14
        for r in data[kind]:
            assert r['sums']==[0]*n and r['delta']==0 and r['ci']==[0,0]
            assert r['p']==r['holm']==verify.convolution({'0':n},0,n,768)==1
            gaps.append(dict(clustering=kind,**{k:v for k,v in r.items() if k!='sums'}))
    export('allocation',data['scores'])
    export('allocation_contrasts',gaps)
    print('Allocator calls',data['distinct_allocator_calls'],'valid decisions 0. No policy comparison is informative.')

def sensitivity(source):
    rows=[]
    for ds,methods in read(Q/'out/robust.json').items():
        plan=read(Q/(ds+'-robust-plan.json'))
        for mode in ['support','all_evidence','strict_support']:
            group=methods[mode]
            n=plan['kept'] if mode=='strict_support' else 300
            if mode!='strict_support':
                assert group['n_clusters']==plan[mode]['n']
                assert group['scores']==methods['support']['scores']
            def em(arm,rule):
                if rule=='transfer':return em(arm,'full')-em(arm,'head')
                if rule=='attenuation':return em(arm,'full')-em(arm,'matched')
                if arm=='Solo':rule='long'
                rec=group['scores'][arm+'_'+rule]
                assert rec['n']==n*3*(16 if rule=='matched' else 1)
                return 100*rec['correct']/rec['n']
            for r in group['gaps']:
                k=r['condition']
                verify.close(em(r['left'],k)-em(r['right'],k),r['delta'])
                verify.close(sum(r['per_seed'])/3,r['delta'])
                rows.append(dict(dataset=ds,mode=mode,items=n,clusters=group['n_clusters'],**r))
            if mode=='support':
                for m in source[ds]['means']+source[ds]['pooled_means']+source[ds]['baselines']:
                    key=m['arm']+'_'+('matched' if m['rule']=='average' else m['rule'])
                    if key in group['scores']:
                        assert group['scores'][key]=={'n':m['n'],'correct':m['correct']}
    export('sensitivity',rows)

def qa_results():
    source=read(Q/'out/summary.json')
    target=read(T/'summary.json')
    delta=read(T/'comparison.json')
    verify.verify(source)
    verify.verify(target)
    compare.audit(delta)
    sensitivity(source['datasets'])
    scores,gaps,changes,counts=[],[],[],[]
    def gap(r):
        return dict(left=r['left'],right=r['right'],rule=r['rule'],k=r['k'],
            em_pp=100*r['em_numerator']/r['em_denominator'],numerator=r['em_numerator'],denominator=r['em_denominator'],
            lower=r['em_pp']['ci95'][0],upper=r['em_pp']['ci95'][1],em_by_seed=r['em_pp']['per_seed'],
            f1_pp=r['f1_pp']['delta'],prompt_change=r['prompt_tokens']['delta'],
            p=r.get('p_two_sided'),holm=r.get('p_holm'))
    for ds,diff in delta['datasets'].items():
        for domain,fields in [('source',source),('target',target)]:
            study=fields['datasets'][ds]
            assert study['n_clusters']==diff['n_clusters']
            assert table(study['means']+study['pooled_means'])==table(diff[domain+'_means'])
            for m in study['means']+study['pooled_means']+study['baselines']:
                scores.append(dict(dataset=ds,training=domain,arm=m['arm'],rule=m['rule'],k=m['k'],
                     correct=m['correct'],n=m['n'],em_pct=100*m['correct']/m['n'],f1_pct=m['f1_pct'],
                     seed_correct=[s['correct'] for s in m['per_seed']],cards=m['cards_mean'],
                     prompt=m['prompt_tokens_mean'],completion=m['completion_tokens_mean'],cut=m['cut'],parsed=m['parsable']))
                if m['rule']=='live' and m['arm'] in verify.ARMS:
                    print(ds,domain,m['arm'],'live EM',round(scores[-1]['em_pct'],2))
            for family in ('primary','grid','live','controls'):
                gaps.extend(dict(dataset=ds,training=domain,family=family,**gap(r)) for r in study[family])
        for k in ('direct','interaction'):
            changes.extend(dict(dataset=ds,type=k,source=r['source_em_pp'],target=r['target_em_pp'],
                                holm_30=r['p_holm_30'],**gap(r)) for r in diff[k])
        counts.extend(dict(dataset=ds,**r) for r in diff['card_match'])
    for name,rows in [('scores',scores),('gaps',gaps),('changes',changes),('card_counts',counts)]:
        export(name,rows)
    print('PASS. 126 source tests, 126 target tests and 60 paired changes. QA intervals are reported endpoints.')


def trainer_sources():
    """Intercept the two code outputs before install.py stages any private data."""
    import os, runpy, tempfile
    from unittest.mock import patch
    class StopAfterCode(Exception):pass
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,EWR_SCRATCH=tmp):
        prepare=runpy.run_path(str(T/'install.py'))['customize']
        folder=Path(tmp).resolve()
        train=folder/'train'
        train.mkdir()
        legacy=C/'legacy/verify_train.py'
        (train/'verify_train.py').write_bytes(legacy.read_bytes())
        src=C.parent/'followup/code/swarm/clean_train.py'
        (folder/'code/swarm').mkdir(parents=True)
        (folder/'code/swarm/clean_train.py').write_bytes(src.read_bytes())
        for ds in ('hotpot','wiki'):
            manifest=pins(T/ds/'runtime.sha256')
            seen=[]
            def check_code(path,content):
                n=path.relative_to(folder/ds).as_posix()
                assert hashlib.sha256(content).hexdigest()==manifest[n],n
                seen.append(n)
                if len(seen)==2:raise StopAfterCode()
            with patch.dict(prepare.__globals__,SHM=folder,Q=folder,store=check_code):
                try:prepare(ds)
                except StopAfterCode:pass
            assert seen==['code/swarm/clean_train.py','train/verify_train.py']
    print('PASS. Rebuilt and hashed both dataset-specific trainers and training verifiers.')


def strata():
    """Reconcile the two alternative partitions separately with each published total."""
    methods=(('F-GS','Group'),('F-CS','Card only'),('S','EWR'))
    original=read(T/'strata.json')
    source=read(Q/'out/summary.json')['datasets']
    target=read(T/'summary.json')['datasets']
    assert set(original)==set(source)==set(target)=={'hotpot','wiki'}
    output=[]
    checks=0
    for ds,training in original.items():
        assert set(training)=={'source','target'}
        types=read(Q/(ds+'-index.json'))['types']
        partitions={'type':{'type_'+key for key in types},'binary':{'binary_True','binary_False'}}
        assert {k:r['n'] for k,r in training['source'].items()}=={k:r['n'] for k,r in training['target'].items()}
        for domain,summary in [('source',source[ds]),('target',target[ds])]:
            bank=table(summary['means']+summary['pooled_means'])
            data=training[domain]
            assert set(data)==partitions['type']|partitions['binary']
            assert all(data['type_'+k]['n']==v for k,v in types.items())
            for partition,labels in partitions.items():
                assert sum(data[k]['n'] for k in labels)==summary['n_questions']==300
                for view,rule,cap,mult in [('live','live',0,3),('full','full',0,3),('matched','average',None,48)]:
                    for j,(a,label) in enumerate(methods):
                        row=bank[a,rule,cap]
                        total=0
                        for k in sorted(labels):
                            rec=data[k]
                            assert set(rec)=={'n','live','matched','full'}
                            assert type(rec['n']) is int and rec['n']>0 and len(rec[view])==3
                            n=rec['n']*mult
                            hits=rec[view][j]
                            assert type(hits) is int and 0<=hits<=n
                            output.append(dict(dataset=ds,training=domain,partition=partition,subgroup=k,
                                               view=view,arm=a,method=label,questions=rec['n'],n=n,
                                               correct=hits,em_pct=100*hits/n))
                            total+=hits
                        assert total==row['correct'] and row['n']==300*mult
                        verify.close(100*total/row['n'],row['em_pct'])
                        checks+=1
    assert checks==72 and len(output)==180
    export('strata',output)
    print('PASS. Each partition reproduces 36 published totals. Method order is Group, Card only, EWR.')

def posthoc():
    import runpy
    script=runpy.run_path(str(A/'one_field.py'))
    match=script['match']
    # The second vector needs the first message. A complete matching requires reassignment.
    demo={(0,0,0),(0,1,0),(1,0,0)}
    inverse=match(demo,(0,2))
    assert set(inverse.values())==demo and all(v[j]==y for (j,y),v in inverse.items())
    try:match(demo,(0,))
    except ValueError:pass
    else:raise AssertionError('An impossible assignment was accepted')
    proof=read(A/'one_field.json')
    assert [r['allowed_fields'] for r in proof]==['XYZ','XZ']
    for r in proof:
        assert r['graphs']==40 and r['covered_views_by_sender']==[128,128]
        assert r['distinct_transcripts']==r['cases']==r['exact']==256 and r['perfect_blocks']==64
    print('PASS. Synthetic matching and aggregate counts. The existence proof requires observed marginal supports.')
    grid=runpy.run_path(str(Q/'appendix/grid.py'))['render']()
    (Path(sys.argv[1])/'grid.tex').write_text(grid,encoding='utf-8',newline='\n')
    print('PASS. Target grid with 32 card means, 96 EM scores, 96 gaps and 8 pooled values.')


def additional_checks():
    """Link the two CPU-only follow-ups to the earlier public inventories."""
    details=read(T/'sensitivity.json')
    counts=read(T/'train_counts.json')
    strata=read(T/'strata.json')
    robust=read(Q/'out/robust.json')
    summaries={k:read(p)['datasets'] for k,p in [('source',Q/'out/summary.json'),('target',T/'summary.json')]}
    def inventory(bundle,total,types=None,binary=None):
        for pair in bundle.values():
            assert len(pair)==2 and all(type(v) is int for v in pair)
            assert 0<=pair[0]<=pair[1] and pair[1]>0
        assert sum(pair[1] for pair in bundle.values())==total
        if types is not None:assert {k:v[1] for k,v in bundle.items()}==types
        if binary is not None:assert sum(v[0] for v in bundle.values())==binary
    assert set(details)=={'hotpot','wiki'}
    n=0
    for ds,d in details.items():
        ix=read(Q/(ds+'-index.json'))
        audit=read(T/'stratified'/ds/'plan/clean/split_audit.json')
        assert set(d['development'])==set(d['train'])==set(d['evaluation'])==set(ix['types'])
        inventory(d['development'],ix['total'])
        inventory(d['evaluation'],300,ix['types'],strata[ds]['source']['binary_True']['n'])
        inventory(d['train'],128,audit['training_types'],audit['yes_no'])
        for k,(yesno,total) in d['evaluation'].items():
            b,m=d['development'][k]
            assert yesno<=b and total-yesno<=m-b
        if ds=='wiki':
            assert counts['selected']==d['train']
            inventory(counts['official'],audit['total'],audit['official_counts'])
            for k,(yesno,total) in counts['selected'].items():
                b,m=counts['official'][k]
                assert yesno<=b and total-yesno<=m-b
            print('2WikiMultiHopQA yes/no questions in official training and selected training:')
            for subset in ('official','selected'):
                b,m=map(sum,zip(*counts[subset].values()))
                print(subset,b,'of',m,f'({100*b/m:.3f}%)')
        previous=robust[ds]['all_evidence']
        assert d['all_passage_components']==previous['n_clusters']==read(Q/(ds+'-robust-plan.json'))['all_evidence']['n']
        for model,data in summaries.items():
            matched={r['left']+' vs '+r['right']:r for r in data[ds]['primary'] if r['rule']=='average'}
            assert set(d[model])==set(matched) and len(matched)==3
            for key,summary in matched.items():
                estimate=d[model][key]
                assert summary['em_denominator']==14400
                verify.close(estimate['delta'],100*summary['em_numerator']/14400)
                assert len(estimate['per_seed'])==3
                for actual,correct in zip(estimate['per_seed'],summary['em_numerator_per_seed'],strict=True):
                    verify.close(actual,100*correct/4800)
                lo,hi=estimate['ci95']
                assert -100<=lo<=hi<=100
                if model=='source':
                    old,=[r for r in previous['gaps'] if r['condition']=='matched' and
                          r['left']==summary['left'] and r['right']==summary['right']]
                    assert estimate=={k:old[k] for k in ['delta','ci95','per_seed']}
                n+=1
    assert n==12
    print('PASS. Composition totals, 12 matched gaps, 36 seed gaps and six earlier all-passage intervals.')
    print('Recomputing target intervals or reclassifying answers needs private inputs.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    bindings()
    trainer_sources()
    activity()
    allocation_checks()
    qa_results()
    strata()
    posthoc()
    additional_checks()
