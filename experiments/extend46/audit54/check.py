"""Validate anonymous TRAIN aggregates, link receipts to summaries and CPU export proofs."""
from pathlib import Path
import json,hashlib,sys,math
from collections import Counter
D=Path(__file__).resolve().parent
root=D.parent
E=root/'evidence'
sys.path.insert(0,str(root/'relay54'))
import identity54 as ident

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes(),object_pairs_hook=ident.distinct)

def export_checks():
    pins=root/'relay54/pins-wiki-s1.json'
    for model,ds in [('mini','musique'),('qwen','wiki')]:
        p=read(E/'relay54'/f'preflight-{model}.json')
        assert p['pins']==sha(pins) and p['script']==sha(root/'relay54/preflight54.py')
        runs=['base']+(sorted(read(pins)) if model=='qwen' else [])
        to_check=p['records']
        assert [x['run'] for x in to_check]==runs
        assert len(set(x['adapter_sha256'] for x in to_check))==len(runs)
        assert len(set(x['source_adapter_sha256'] for x in to_check))==len(runs)
        for i,r in enumerate(to_check):
            assert r['model']==model and r['dataset']==ds and not r['train_answerer']
            assert r['runtime_sha256']==ident.RUNTIMES[model,ds] and r['caps']==ident.caps(model,ds)
            assert r['model_files_sha256']==ident.digest(ident.FILES[model])
            assert r['tokenizer_sha256']==ident.FILES[model]['tokenizer.json']
            assert r['identity_sha256']==sha(root/'relay54/identity54.py')
            assert (r['base'],r['repo'],r['model_revision'],r['tokenizer']['stops'])==ident.MODELS[model]
            assert r['tokenizer']==to_check[0]['tokenizer']
            a=r['adapter']
            if not i:
                assert r['mode']=='base' and a is r['adapter_sha256'] is r['source_adapter_sha256'] is None
                continue
            assert r['mode']=='reader' and a['adapter_id']==i and a['proof']['tensors']==256
            receipt,files=ident.receipt(E/'fit50/verified/wiki',r['run'],'wiki',r['runtime_sha256'],read(pins)[r['run']])
            assert a['receipt_sha256']==receipt and a['source']==files and a['export'][ident.CONFIG]==files[ident.CONFIG]
            assert a['source'][ident.WEIGHT]==r['source_adapter_sha256'] and a['export'][ident.WEIGHT]==r['adapter_sha256']
        print(model,'base +',len(to_check)-1,'offline reader exports checked')

def check(ds,seed):
    assert ds in ('wiki','musique','hotpot') and seed in list('12345')
    suffix=f'{ds}-s{seed}.json'
    f=E/'audit54'/('groups-'+suffix)
    data=read(f)
    oc=read(E/'audit54'/('outcome-'+suffix))
    old=read(root/'audit53'/('report-'+suffix))
    assert data['script']==sha(D/'groups.py') and data['cost']==sha(root/'audit50/cost.py')
    assert oc['script']==sha(D/'outcome.py') and oc['groups']==sha(f)
    assert data['dataset']==ds and data['seed']==int(seed) and data['same_tasks_and_replicates']
    assert data['policy_step']==sha(root/'../../../../acl_verified_20261224/private/runtime/code/swarm/ours_a19_train.py')
    assert set(data['arms'])==set(oc['arms'])=={'F-CS','S','R0','RD','F-GS','F-GP'}
    assert set(old['arms'])=={'F-CS','S','R0','RD'}
    alignment=data['step_one']
    assert all(alignment[k] for k in ['same_sampled_actions','same_answers_credit','same_boards','same_factual'])
    arrays,initial=set(),set()
    budgets=Counter()
    for a,arm in data['arms'].items():
        run=f'{a}-s{seed}'
        file=E/f'fit50/verified/{ds}/{run}.json'
        r=read(file)
        assert r['run']==run and r['dataset']==ds and not r['review'] and r['backend']=='trainer_union50'
        assert sha(file)==arm['receipt'] and r['runtime']==data['runtime'] and r['union_sha256']==alignment['same_union']
        initial.add((r['initial'],r['dev'],tuple(r['caps'])))
        c,b=arm['counts'],arm['cost']
        budgets.update(b)
        if a in old['arms']:assert old['arms'][a]['budget']==b
        assert b['optimizer_steps']==r['optimizer_steps']==64 and b['policy_trajectories']==r['rollouts']==512
        assert b['steps']==8==len(arm['steps']) and b['questions']==128==c['questions']
        assert b['policy_calls']==b['reader_calls']+b['answerer_calls'] and c['answerer']==b['answerer_calls']
        assert c['posted']==b['posts'] and c['posted']+c['unposted']==b['reader_calls']
        assert 512<=c['answerer']<=1536 and 0<=b['final_cut']<=512
        assert b['zero_gradient_steps']==len(arm['zero_gradient_steps'])
        if a!='F-GS':assert c['unposted_nonzero']==0
        total=Counter()
        for i,s in enumerate(arm['steps'],1):
            assert s['step']==i and s['summary']==r['files'][f'results/clean_train/{run}/update_{i}/summary.json']
            t=s['counts']
            assert t['questions']==16 and 0<=t['all_zero_score']<=t['constant_score']<=16
            for col in ['posted','unposted','answerer']:
                assert 0<=t[col+'_negative']<=t[col+'_nonzero']<=t[col]
            for col in ['distinct_boards_','distinct_final_']:
                assert sum(t.get(col+str(n),0) for n in range(1,5))==16
            if i==1:
                arrays.add(tuple(sorted((k,v) for k,v in t.items() if not k.startswith(('posted_','unposted_')))))
            total.update(t)
        assert dict(total)==c
        x=oc['arms'][a]
        assert x['binary'].get('correct_missing_exact_value',0)==0
        sums=Counter(x['binary'])+Counter(x['other'])
        z=x['zero_step_unique_rollouts']
        assert bool(z)==bool(arm['zero_gradient_steps'])
        assert sums['rollouts']==512 and sums['answerer_calls']==c['answerer']
        assert sums['final_zero_advantage']+c['answerer_nonzero']==512
        assert sums['credited']+sums['correct_missing_exact_value']==sums['em']
        print(a,'EM board-missing binaryEM otherEM nonzero-reader-advantages policy-cuts final-cuts',
            sums['em'],sums['correct_missing_exact_value'],x['binary'].get('em',0),x['other'].get('em',0),
            c['posted_nonzero']+c['unposted_nonzero'],round(100*b['policy_cuts']/b['policy_calls'],2),round(100*b['final_cut']/512,2))
    assert len(initial)==len(arrays)==1
    p=alignment['group_all_vs_posted']
    for a in ('F-GS','F-GP'):
        c=data['arms'][a]['steps'][0]['counts']
        assert c['unposted_nonzero']==(p['unposted_changed'] if a=='F-GS' else 0)
        for h in ('posted','unposted','answerer'):assert p[h]==c[h]
    assert p['posted_changed']==p['answerer_changed']==0
    print('verified',ds,seed,{k:budgets[k] for k in ['questions','policy_trajectories','policy_calls','optimizer_steps','zero_gradient_steps','final_cut']})

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    check(*sys.argv[1:])
    export_checks()
