"""Offline verification of the anonymized training aggregates and scripted intervention runs."""
from pathlib import Path
import json,hashlib
J=Path(__file__).resolve().parents[1]
E=J/'evidence'
def read(name):return json.loads((E/name).read_bytes())
def sha(path):return hashlib.sha256((J/path).read_bytes()).hexdigest()
def manifest(p,remote=False):
    paths=set()
    for line in (J/p).read_text(encoding='utf-8').splitlines():
        h,k=line.split('  ',1)
        assert k not in paths and not Path(k).is_absolute() and '..' not in Path(k).parts
        paths.add(k)
        path=(E/k if remote and k.startswith('relay55/') and k.endswith('.json') else J/k)
        assert sha(path)==h,k
    print(p,len(paths),sha(p))

def training():
    d=read('audit56/groups-wiki-s12.json')
    for k,file in [('script','audit56/group_pair.py'),('outcome','audit54/outcome.py'),('groups','audit54/groups.py')]:
        assert d[k]==sha(file)
    frozen=read('audit54/groups-wiki-s1.json')
    assert d['verifier']==frozen['verifier'] and d['runtime']==frozen['runtime']
    inactive={}
    for seed in (1,2):
        same=set()
        for arm in ['F-GP','F-GS','S','F-CS']:
            k=arm+'-s'+str(seed)
            item='fit50/verified/wiki/'+k+'.json'
            ref=read(item)
            assert (ref['dataset'],ref['run'],ref['backend'],ref['rollouts'],ref['optimizer_steps'])==('wiki',k,'trainer_union50',512,64)
            assert not ref['review'] and d['runtime']==ref['runtime']
            same.add((ref['union_sha256'],ref['initial'],tuple(ref['caps']),ref['dev']))
            if not arm.startswith('F-G'):continue
            r=d['runs'][k]
            assert r['receipt']==sha(E/item)
            c=r['counts']
            a=r['all_questions']
            assert a['questions']==128 and a['rollouts']==512 and a['em']==a['credited']+a['correct_missing_exact_value']
            assert a['active_readers']==c['posted_nonzero']+c['unposted_nonzero']
            if arm=='F-GP':assert not c['unposted_nonzero']
            assert a['active_answerer']==c['answerer_nonzero']==512-a['final_zero_advantage']
            assert a['active']==a['active_answerer']+a['active_readers']
            assert a['answerer_calls']==c['answerer']
            inactive[k]=bool(r['zero_steps'])
            z=r['zero_questions']
            assert r['zero_steps']==2*r['zero_groups']==len(r['zero_slots'])
            assert r['distinct_batches']==32
            if inactive[k]:
                assert r['zero_slots']==[[6,4,1,0],[6,8,2,0]]
                assert z['questions']==4 and z['rollouts']==z['level_zero']==z['final_zero_advantage']==16
                assert not any(z.get(k,0) for k in ['active','any_alias','binary','credited'])
                assert z['em']==z['correct_missing_exact_value']
            else:assert not z
            if seed==1:
                assert frozen['arms'][arm]['counts']==c
                assert len(frozen['arms'][arm]['zero_gradient_steps'])==r['zero_steps']
            print(k,'inactive questions',r['all_inactive_questions'],'zero batches',r['zero_groups'],'zero EM',z.get('em',0))
        assert len(same)==1
    assert len(inactive)==4 and sum(inactive.values())==3 and len(d['pairs'])==6
    for pair,x in d['pairs'].items():
        a,b=pair.split(' vs ')
        assert x['shared_batches']==32 and x['shared_questions']==128
        assert x['shared_zero_batches']==int(inactive[a] and inactive[b])
        assert x['shared_zero_questions']==4*x['shared_zero_batches']

def rehearsal():
    manifest('answer56/native.sha256',True)
    a,b=[read(f'answer56/{n}.json') for n in ['qwen','mini']]
    assert a['input_sha256']==b['input_sha256'] and a['tokenizer']!=b['tokenizer']
    for d in a,b:
        base=read('relay55/'+d['name']+'.json')
        assert d['manifest']==sha('answer56/native.sha256')
        for k in ['caps','tokenizer','stops','revision','runtime']:assert d[k]==base[k]
    for mode,num in [('fixed',3),('natural',4)]:
        left,right=[d['protocols'][mode] for d in [a,b]]
        assert left['seals']!=right['seals'] and left['plan']!=right['plan']
        for k in ['scripted_trace','statuses','structures']:assert left[k]==right[k]
        for x in left,right:
            t,status,s=x['counts'],x['statuses'],x['structures']
            assert t['views']==48 and t['positions']==48*16*num==sum(s.values())==sum(status.values())
            assert s['no_root']==status['unposted']+status['uncalled']
            assert status['posted']==sum(v for k,v in s.items() if k!='no_root')
            assert t['calls']==t['readers']+t['answerers'] and t['readers']==t['adapted_calls']
            assert t['cut']==0 and t['static_readout_saved']<=status['posted']*5
        print('scripted',mode,t['positions'],status['posted'],left['scripted_trace'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    assert sha('audit55/evidence.sha256')=='482f28ffaeac962c1d52e42c5968085e3acd3b875139a46dfd46423c6a668ff9'
    manifest('audit55/evidence.sha256')
    training()
    rehearsal()
    if (J/'audit56/evidence.sha256').exists():manifest('audit56/evidence.sha256')
