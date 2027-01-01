"""Anonymous training and CPU pilot receipts, verified offline. Never starts inference."""
from collections import Counter
from pathlib import Path
import hashlib,json,sys
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
sys.path.insert(0,str(J/'relay58'))
import pilot as p

def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_bytes())
def pins(path):
    ext=set()
    for s in path.read_text().splitlines():
        a,k=s.split('  ',1)
        if k.startswith(('/','..')):
            ext.add(k)
            continue
        assert not Path(k).is_absolute() and '..' not in Path(k).parts
        if path.parent==p.D:
            # Only remote input pins are mapped to the local evidence mirror.
            x,=[t for t in [J/k,E/k] if t.is_file()]
        else:
            x=J/k
            if path.parent==D/'initial' and k=='audit58/check.py':
                x=path.parent/'check.py'
        assert h(x)==a,k
    return ext

def pilot_pins():
    assert h(p.D/'ready.sha256')=='43c1ae5d1b5dff0d18891ca9cfa0c271d6e14952cda4491c76596ee919c2046a'
    assert not pins(p.D/'ready.sha256')
    assert pins(p.D/'inputs.sha256')=={'/workspace/arr_sd_shared/fetch_then_run.sh','/workspace/arr_shared/gpu_run.sh',
                  '/workspace/arr_sd_shared/launch.sh','../clean_qa_20261221/environment.sh'}
    r=read(E/'relay58/prepared.json')
    profile,=[k for k in read(E/'relay54/preflight-qwen.json')['records'] if k['run']==p.RUN]
    manifest=read(E/'relay55/qwen.json')['manifest']
    p.verify._manifest(manifest)
    a=profile['adapter']
    receipt=E/f'fit50/verified/wiki/{p.RUN}.json'
    assert p.PIN==h(receipt)==a['receipt_sha256'] and read(receipt)['checkpoint']==a['source']
    assert p.ID==a['adapter_id'] and p.verify.MANIFEST==p.digest(manifest)
    assert p.digest(p.supplement.policy())==p.EXTRA and p.verify.POLICY==p.digest(p.supplement.old.policy())
    assert r['anchor']==dict(schema=1,run=p.RUN,receipt=p.PIN,profile=p.digest(profile),manifest=p.digest(manifest),
        stages=list(p.STAGES),labels=list(p.LABELS),policy=p.verify.POLICY,supplement=p.EXTRA,lock=h(p.D/'inputs.sha256'),
        code=h(p.D/'pilot.py'),limits=list(p.TIMES),pilot_only=True)
    assert r['tensors']==a['proof']['tensors']==256 and r['map']==a['proof']['tensor_map_sha256']
    assert r['export']==profile['adapter_sha256'] and r['requests']==len(manifest)==64
    assert r['roles']==Counter(x['role'] for x in manifest)
    assert r['hf_forwards']==4*len(manifest)
    req=[x['prompt_tokens']+j for x in manifest for j in range(x['completion_tokens'])]
    assert r['vllm_input_tokens']==sum(req)*len(p.verify.SERVE)
    assert r['vllm_requests']==len(req)*len(p.verify.SERVE)
    print('CPU preflight',len(req),sum(req),h(E/'relay58/prepared.json'))

def group(arm):
    base=E/'audit56/groups-wiki-s12.json'
    a=E/f'audit58/inactive-wiki-{arm}.json'
    b=E/f'audit58/contrast-wiki-{arm}.json'
    g,c,ref=map(read,[a,b,base])
    paths=read(E/f'audit58/paths-wiki-{arm}.json')
    assert paths['reference']==h(b) and paths['script']==h(D/'paths.py') and paths['runs'].keys()==c['runs'].keys()
    strata={'binary','alias_retained','alias_lost','no_direct_alias','unchanged_board'}
    assert set(paths['distinct'])==strata
    assert g['arm']==c['arm']==arm and c['script']==h(D/'contrast.py') and c['source']==h(a)
    assert g['reference']==h(base) and g['script']==h(D/'overlap.py') and ref['runtime']==c['runtime']
    assert set(g['runs'])==set(c['runs'])=={arm+'-s'+s for s in '123'}
    total=Counter()
    for s in '123':
        name=arm+'-s'+s
        if s!='3':assert g['runs'][name]==ref['runs'][name]
        z=g['runs'][name]
        u=c['runs'][name]
        q=E/f'fit50/verified/wiki/{name}.json'
        assert z['receipt']==u['receipt']==h(q) and u['union']==read(q)['union_sha256']
        assert read(q)['runtime']==c['runtime'] and read(q)['backend']=='trainer_union50'
        stat=Counter(u['counts'])
        assert set(paths['runs'][name])==strata
        recomputed=Counter()
        for tag,counts in paths['runs'][name].items():
            parts=Counter(counts)
            assert parts['cascade']==(0 if tag=='unchanged_board' else parts['roots'])
            assert parts['sign_reversal']==parts['negative_to_positive']+parts['positive_to_negative']
            assert parts['retained_changed']==(0 if tag=='alias_lost' else parts['changed'])
            assert parts['same_reader_returns']<=parts['deeper']<=parts['cascade']
            assert tag!='no_direct_alias' or parts['changed']==0
            recomputed.update(parts)
        for key in ['roots','card','ewr','cascade','sign_reversal','changed','changed_abs_over_001','nonzero_to_zero','zero_to_nonzero']:
            assert recomputed[key]==stat[key]
        assert stat['group']==z['counts']['posted_nonzero'] and stat['roots']==z['counts']['posted']
        assert stat['em']==z['all_questions']['em'] and stat['rollouts']==z['all_questions']['rollouts']==512
        for tag,x,y,dep in [('', 'card','ewr','cascade'),('_readmit','r0','rd','repaired_cascade')]:
            assert stat[x]+stat['zero_to_nonzero'+tag]-stat['nonzero_to_zero'+tag]==stat[y]
            assert stat['sign_reversal'+tag]+stat['zero_to_nonzero'+tag]+stat['nonzero_to_zero'+tag]<=stat['changed'+tag]<=stat[dep]<=stat['roots']
        assert stat['zero_group_with_recursive_signal']<=stat['changed'] and stat['changed_abs_over_001']<=stat['changed']
        shadow=E/f'audit50/shadow-wiki-F-CS-s{s}-1.json'
        if s!='3' or shadow.exists():
            l=read(shadow)
            assert l['union_sha256']==u['union'] and l['runtime']==c['runtime']
            first=Counter(u['first'])
            for key,val in [('roots','roots'),('cascade','hard_cascades'),('sign_reversal','hard_sign_flips'),
                            ('repaired_cascade','repaired_cascades'),('sign_reversal_readmit','repaired_sign_flips')]:
                assert first[key]==l['counts'][val]
            assert first['changed']==l['contrasts']['S_vs_FCS']['changed']
            assert first['changed_abs_over_001']==l['contrasts']['S_vs_FCS']['gt_1em3']
            assert first['changed_readmit']==l['contrasts']['RD_vs_R0']['changed']
        total.update(stat)
    cov=g['coverage']
    assert Counter(cov['all'])==Counter(cov['binary'])+Counter(cov['other'])
    allq=Counter(cov['all'])
    assert allq['questions']==128
    for key in ('active','active_readers','active_answerer','em','any_alias'):
        assert sum(allq[key+'_'+str(k)] for k in range(4))==128
    assert sum(allq[f'active_{k}']*(3-k) for k in range(4))==sum(r['all_inactive_questions'] for r in g['runs'].values())
    assert allq['active_0']==c['silent_questions']
    assert allq['always_silent_rollouts']==12*c['silent_questions']==Counter(c['silent'])['rollouts']
    assert allq['always_silent_em']==Counter(c['silent'])['em']
    assert all(0<=v<=min(total[k],128) for k,v in c['distinct_questions'].items())
    for key in ['cascade','sign_reversal','changed','zero_to_nonzero']:
        counts=[x.get(key,0) for x in paths['distinct'].values()]
        assert max(counts)<=c['distinct_questions'][key]<=sum(counts)
    for tag in sorted(strata):
        combo=sum((Counter(z[tag]) for z in paths['runs'].values()),Counter())
        assert all(0<=n<=min(128,combo[k]) for k,n in paths['distinct'][tag].items())
        print(tag,dict(combo))
    print(arm,dict(total),'silent',c['silent'],'distinct',c['distinct_questions'])

def depth(seeds):
    r=read(E/f'audit58/depth-wiki-s{seeds}.json')
    assert r['script']==h(D/'depth.py') and r['paths']==h(D/'paths.py')
    pooled=Counter()
    for seed in seeds:
        ref=E/f'audit53/availability-wiki-s{seed}.json'
        assert r['refs'][seed]==h(ref)
        for name,data in read(ref)['runs'].items():
            z=Counter(r['runs'][name])
            assert all(z[k]==data['totals'][k] for k in ('roots','hard_cascades','hard_lost'))
            assert z['roots']>=z['hard_cascades']==z['one_only']+z['deep']
            assert z['hard_lost']==z['immediate']+z['further']
            assert max(z['deep_self'],z['deep_other'])<=z['deep']<=min(z['further'],z['deep_self']+z['deep_other'])
            assert z['hard_cascades']+z['many_direct']<=z['immediate']
            pooled.update(z)
    assert pooled==Counter(r['pooled'])
    for k in pooled:
        for what in ('questions','board_root_cut'):
            counts=r[what]
            assert max(counts[s][k] for s in seeds)<=counts['pooled'][k]<=sum(counts[s][k] for s in seeds)
            for s in seeds:
                values=[counts[n][k] for n in r['runs'] if n.endswith('-s'+s)]
                assert max(values)<=counts[s][k]<=sum(values)
        assert r['questions']['pooled'][k]<=r['board_root_cut']['pooled'][k]<=pooled[k]
    print('depth',seeds,dict(pooled))

def scripted():
    run=read(D/'shallow.json')
    ev=read(D/'events.json')
    assert ev['plan']==h(D/'DEPTH_PLAN_zh.md') and ev['script']==h(D/'events.py') and ev['seal']==run['seal']
    assert set(ev['results'])==set(run['by_kind'])
    ref=J/'audit52/scripted_agreement.json'
    data=read(ref)
    assert run['ref']==h(ref) and run['script']==h(D/'shallow.py') and run['paths']==h(D/'paths.py')
    assert run['seal']==data['seal']==read(J/'relay52/SMOKE.json')['seal']
    assert set(run['by_kind'])==set(data['by_kind']) and len(run['by_kind'])==5
    total=Counter()
    for kind,gestures in run['by_kind'].items():
        assert set(gestures)=={'drop_primary','drop_backup','drop_first_accepted'}
        for key,v in gestures.items():
            old=data['by_kind'][kind][key]
            assert all(v[k]==old[k] for k in ('n','root','scripted','hard','hard_false_keep','hard_false_loss'))
            assert v['shallow']==v['n']==v['hard']+v['extra_loss']
            assert v['shallow_false_keep']==v['n']-v['scripted'] and v['shallow_false_loss']==0
            for role in ('mediator','terminal'):
                event=ev['results'][kind][key][role]
                n=event['n']
                assert n==v['n'] and 0<=event['observed']<=n
                for method in ('card','one','hard','R0','RD'):
                    fp=event[method+'_false_keep']
                    fn=event[method+'_false_loss']
                    assert 0<=fp<=n-event['observed'] and 0<=fn<=event['observed'] and event[method+'_wrong']==fp+fn
                    if role=='terminal':
                        reference,tag=(v,'shallow') if method=='one' else (old,method)
                        assert event['observed']==v['scripted']
                        assert fp==reference[tag+'_false_keep'] and fn==reference[tag+'_false_loss']
                for a,b in (('one','hard'),('hard','RD'),('R0','RD')):
                    prefix=a+'_vs_'+b
                    gain=event[prefix+'_gain']
                    diff=event[prefix+'_disagreement']
                    assert gain==event[a+'_wrong']-event[b+'_wrong'] and abs(gain)<=diff<=n
                    assert (diff-gain)%2==0
                if role=='mediator':assert not event['one_vs_hard_disagreement']
            total.update(v)
    assert total['n']==2592
    print('scripted',dict(total))

def pairs():
    ds=[read(E/f'audit58/contrast-wiki-{arm}.json')['runs'] for arm in ('F-GS','F-GP')]
    init=set()
    rt=set()
    for s in '123':
        items=[r[a+'-s'+s] for r,a in zip(ds,['F-GS','F-GP'])]
        assert items[0]['union']==items[1]['union']
        independent=[{k:v for k,v in obj['first'].items() if 'group' not in k} for obj in items]
        assert independent[0]==independent[1]
        for a in ('F-GS','F-GP'):
            receipt=read(E/f'fit50/verified/wiki/{a}-s{s}.json')
            init.add(receipt['initial'])
            rt.add(receipt['runtime'])
            assert (receipt['optimizer_steps'],receipt['rollouts'])==(64,512) and not receipt['review']
    assert len(init)==len(rt)==1
    assert read(E/'fit50/verified/wiki/F-GP-s3.json')['report']=='e964b7939eee7dae215a35143220a9c286f218e6460e0652323cf3bd5cbcff00'
    print('group controls',len(ds)*3,'verified')

if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    pilot_pins()
    depth('12')
    scripted()
    for a in ('F-GS','F-GP'):
        assert a in ('F-GS','F-GP')
        group(a)
    pairs()
    assert h(J/'learning/test46.py')==read(J/'audit52/scripted_agreement.json')['files']['test46.py']
    assert h(D/'initial/evidence.sha256')=='a2a32f3bb521cf3ad9a23bf1250ba846cabeaa77cb4a6f6065784f8f679b8fe7'
    assert not pins(D/'initial/evidence.sha256')
    assert not pins(D/'evidence.sha256')
    print('OK, CPU and static evidence only')
