"""Verify anonymous gate strata, receipts, shadow checks, and scripted routing."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json,sys,math
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
sys.path.insert(0,str(J/'relay55'))
import activation,synth
def sha(p):return sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())

def check_record(f):
    doc=load(f)
    ds=doc['dataset']
    ix=doc['seed']
    assert f.name==f'surface-{ds}-s{ix}-{doc["pair"]}.json'
    assert doc['script']==sha(D/'surface.py') and doc['norm']==sha(J/'audit54/outcome.py')
    heads=['F-CS','S'] if doc['pair']=='direct' else ['R0','RD']
    assert set(doc['runs'])=={f'{arm}-s{ix}' for arm in heads}
    common=[]
    summary=Counter()
    for key,entry in doc['runs'].items():
        path=E/f'fit50/verified/{ds}/{key}.json'
        dec=load(E/f'audit51/decomp-{ds}-{key}.json')
        r=load(path)
        assert entry['receipt']==sha(path)==dec['receipt']
        assert r['backend']=='trainer_union50' and r['optimizer_steps']==64 and r['rollouts']==512 and not r['review']
        assert r['runtime']==doc['runtime'] and r['run']==key==dec['head'] and ds==dec['dataset']==r['dataset']
        assert dec['script']==sha(J/'audit51/decompose.py')
        assert len(dec['steps'])==len(entry['steps'])==8
        totals={k:Counter() for k in entry['stats']}
        full=Counter()
        for i,(t,s) in enumerate(zip(entry['steps'],dec['steps'],strict=True),1):
            p=E/f'audit50/shadow-{ds}-{key}-{i}.json'
            h=load(p)
            assert h['script']==sha(J/'audit50/shadow.py') and s['shadow']==sha(p) and h['training_only']
            assert h['runtime']==r['runtime'] and (h['dataset'],h['head'],h['step'])==(ds,key,i)
            assert t['step']==s['step']==i and t['summary']==h['source']==r['files'][f'results/clean_train/{key}/update_{i}/summary.json']
            assert all(s['counts'][k]==v for k,v in h['counts'].items())
            if i==1:
                assert r['union_sha256']==h['union_sha256']
                common.append((t['stats'],h['counts'],h['contrasts'],h['physical'],r['union_sha256'],r['initial'],r['dev'],r['caps']))
            agg=Counter()
            for label,obs in t['stats'].items():
                totals[label].update(obs)
                agg.update(obs)
            assert agg['rollouts']==64 and agg['roots']==s['counts']['roots'] and agg['cascades']==s['counts']['hard_cascades']
            u=h['contrasts']
            assert math.isclose(u['RD_vs_R0']['sum_signed']-u['S_vs_FCS']['sum_signed'],u['interaction']['sum_signed'],abs_tol=1e-12)
            full.update(physical=h['physical'],hard_changed=u['S_vs_FCS']['changed'],repaired_changed=u['RD_vs_R0']['changed'],
                        interaction=u['interaction']['changed'],roots=agg['roots'],cascades=agg['cascades'],
                        joint=s['counts']['joint'],rescued=s['counts']['saved_original_descendants'])
        assert {k:dict(v) for k,v in totals.items()}==entry['stats']
        assert full['roots']==dec['totals']['roots'] and full['cascades']==dec['totals']['hard_cascades']
        assert full['joint']==dec['totals']['joint'] and full['rescued']==dec['totals']['saved_original_descendants']
        g=E/f'audit54/gates-{ds}-s{ix}.json'
        if g.exists():
            prior=load(g)
            assert doc['verifier']==load(E/f'audit54/groups-{ds}-s{ix}.json')['verifier']
            for label,obs in totals.items():
                other=prior['arms'][key.rsplit('-s',1)[0]][label]
                assert all(obs[k]==other[k] for k in ('rollouts','roots','cascades','correct'))
                if label=='no_alias':assert obs['episodes_cascades']==other['with_cascades']
        m=totals['no_alias']
        assert m['visible']+m['not_visible']==m['rollouts'] and m['visible_correct']+m['not_visible_correct']==m['correct']
        assert m['has_empty_alias']==0 and m['sentence_only_correct']<=m['sentence_only']<=m['visible']
        assert m['visible_outside_question_correct']<=m['visible_outside_question']<=m['visible']
        for arm in ('hard','repaired'):
            assert m[arm+'_lost_correct_absent_question']<=m[arm+'_lost_correct']<=m[arm+'_last_span_lost']<=m['cascades']
            assert m['episodes_'+arm+'_last_span_lost']<=m['episodes_cascades']
        assert full['interaction']<=full['joint'] and full['hard_changed']<=full['cascades']
        full.update(missing=m['rollouts'],missing_correct=m['correct'],missing_cascades=m['cascades'])
        print(key,dict(full))
        summary.update(m)
    assert common[0]==common[1]
    for group,counts in doc['distinct'].items():
        for k,v in counts.items():
            values=[a['distinct'].get(group,{}).get(k,0) for a in doc['runs'].values()]
            assert max(values)<=v<=min(128,sum(values))
    print('combined',doc['pair'],ix,dict(summary))
    print('distinct',[(k,v) for k,v in doc['distinct']['no_alias'].items() if k in ('cascades','hard_last_span_lost','hard_lost_correct_absent_question','visible_correct')])
    return summary

def rehearsal():
    result={}
    for name in ('qwen','mini'):
        r=load(E/f'relay55/{name}.json')
        ref=load(E/f'relay53/{name}.json')
        assert r['plan']==sha(J/'relay55/native.sha256')
        assert all(r[k]==ref[k] for k in ('runtime','revision','caps','tokenizer','stops'))
        m=r['manifest']
        activation.validate_manifest(m,r['manifest_sha256'])
        assert set(m[0])==set(synth.FIELDS)
        assert Counter(x['role'] for x in m)==r['roles']=={'source':24,'other':24,'answerer':16}
        assert all(sum(x[k] for x in m)==r[k] for k in ('prompt_tokens','completion_tokens'))
        assert len({a['seal'] for a in r['simulation'].values()})==3
        for schedule,base in ref['simulation']['counts'].items():
            vals=[]
            for mode in ('sources','others','all'):
                z=r['simulation'][mode]
                assert z['trace']==ref['simulation']['trace']
                x=z['counts'][schedule]
                assert all(x[k]==v for k,v in base.items() if k!='adapted_calls')
                assert x['calls']==sum(z['roles'][schedule].values())
                vals.append(x['adapted_calls'])
            assert vals[0]+vals[1]==vals[2]==z['roles'][schedule]['reader']
        print(name,r['manifest_sha256'],r['prompt_tokens'],r['completion_tokens'],vals)
        result[name]=[(row['request_id'],row['role'],row['slot'],row['source_slots']) for row in m]
    assert result['qwen']==result['mini']

def count_again():
    r=load(E/'audit55/recount-wiki-first-six.json')
    assert r['script']==sha(D/'recount.py')
    results={}
    for tag,v in r['sources'].items():
        f=E/f'audit55/surface-wiki-s{tag}.json'
        s=load(f)
        assert v==sha(f) and s['verifier']==r['verifier'] and s['runtime']==r['runtime']
        result=Counter()
        for run,entry in s['runs'].items():
            c=r['runs'][run]
            t=entry['stats']['no_alias']
            assert all(v==t[k] for k,v in c.items() if not k.startswith('exact_return_'))
            assert sum(v for k,v in c.items() if k.startswith('exact_return_'))==c['hard_lost_correct_absent_question']
            assert c.get('exact_return_value_sentence',0)==c['hard_lost_correct_absent_question']
            assert r['distinct'][run]['correct_no_question']==entry['distinct']['no_alias']['hard_lost_correct_absent_question']
            result.update(c)
        assert r['distinct'][tag]['correct_no_question']==s['distinct']['no_alias']['hard_lost_correct_absent_question']
        results[tag]=result
    assert len(r['runs'])==6
    for k in ('correct_no_question','exact_return','in_value','in_sentence'):
        assert r['distinct']['all'][k]==r['distinct']['seed_1'][k]+r['distinct']['seed_2'][k]-r['both_seeds']==7
    print('checked independent recount',[(k,v['hard_last_span_lost'],v['exact_return_value_sentence']) for k,v in results.items()])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    both=Counter()
    for f in sorted((E/'audit55').glob('surface-*.json')):
        t=check_record(f)
        if f.name.startswith('surface-wiki-s1-'):both.update(t)
    print('s1 total',dict(both))
    count_again()
    rehearsal()
