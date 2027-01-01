"""Local integrity check of frozen static contrasts. No model or held-question access."""
from pathlib import Path
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import sys
from seed_check import E, J, RT, INITIAL, DEV, VERIFIER, read, sha, helper
D=Path(__file__).resolve().parent
MAIN=('F-CS','R0','RD')
STEPS=('S_minus_Card','RD_minus_R0','R0_minus_Card','RD_minus_S','RD_minus_Card','R0_minus_S')
PINS={'F-CS':'6a348a00ee614b501c7dd86bbd0860df96dd6846fff27a8321fd7619db9461b3',
      'RD':'47e5bdcc024faba8665fdcce4e4da6999d84393dbd840af2dd076133c7f21450',
      'R0':'e87d0bc5f81bb9e4faac65672356c3e6ae2bb4564e46bf23015f6b81ace1ba17'}

def validate(t):
    parts=t['counts']
    d=t['distinct_questions']
    assert set(d)==set(parts)
    z=Counter(parts['all'])
    for groups in [('no_descendant','next_only','deep'),('rd_no_loss','rd_next_only','rd_deep'),('binary','nonbinary'),
                   *(tuple(k for k in parts if k.startswith(prefix)) for prefix in ['hard_depth_','root_wave_'])]:
        assert sum((Counter(parts.get(k,{})) for k in groups),Counter())==z
    assert z['hard_cascades']==sum(parts.get(k,{}).get('roots',0) for k in ('deep','next_only'))
    assert z['joint']==parts.get('joint',{}).get('roots',0)
    for tag,counts in parts.items():
        assert set(d[tag])==set(counts)
        for key,v in counts.items():
            assert type(v)==int and 0<=d[tag][key]<=min(v,128) and bool(d[tag][key])==bool(v)
        if tag=='coverage':
            assert d[tag]['rollouts']==128
            continue
        c=Counter(counts)
        assert c['interaction_changed']==c['positive']+c['negative']==c['gate_changed']+c['gate_unchanged']<=c['joint']
        assert c['interaction_changed']==c['binary']+c['nonbinary']
        assert c['saved_original_descendants']==c['saved_next_wave']+c['saved_deeper']
        assert c['saved_next_wave']==c['next_wave_lost']-c['rd_next_wave_lost']
        assert c['saved_deeper']==c['deeper_lost']-c['rd_deeper_lost']
        assert c['roots_with_rescue']<=c['saved_original_descendants']
        assert c['hard_sign_flips']==c['S_minus_Card_flip'] and c['repaired_sign_flips']==c['RD_minus_R0_flip']
        assert c['direct_score_changed']==c['R0_minus_Card_changed'] and c['recursive_score_changed']==c['RD_minus_S_changed']
        assert c['same_sign_delta']+c['opposite_sign_delta']<=min(c['S_minus_Card_changed'],c['RD_minus_R0_changed'])
        assert c['opposite_sign_delta']<=c['interaction_changed']
        for k in STEPS:
            n=c[k+'_changed']
            assert n==c[k+'_increased']+c[k+'_decreased']<=c['roots']
            assert n>=c[k+'_abs_gt_001']
            assert c[k+'_flip']==c[k+'_positive_to_negative']+c[k+'_negative_to_positive']
            assert c[k+'_flip']+sum(c[k+'_'+s] for s in ('positive_to_zero','negative_to_zero','zero_to_positive','zero_to_negative'))<=n
            if k in STEPS[:2]:assert n<=c['hard_cascades']
    return z

def arm_records(arm,first):
    p=E/f'audit60/paired-wiki-{arm}.json'
    if arm in PINS:assert sha(p)==PINS[arm]
    a=read(p)
    assert a['runtime']==RT and a['verifier']==VERIFIER
    for field,file in [('script','audit60/paired_traces.py'),('paths','audit58/paths.py'),
                       ('shadow','audit50/shadow.py'),('decomposer','audit51/decompose.py')]:
        assert sha(J/file)==a[field]
    assert not a['held_questions'] and not a['generated_replies']
    data=a['runs']
    assert set(a['refs'])=={arm+'-s'+s for s in '123'} and set(data)==set(a['refs'])|{'pooled'}
    for name,ref in a['refs'].items():
        s=name[-1]
        f=E/f'fit50/verified/wiki/{name}.json'
        g=E/f'audit51/decomp-wiki-{name}.json'
        r,b=read(f),read(g)
        assert sha(f)==b['receipt']==ref['receipt'] and sha(g)==ref['decomp']
        assert r['run']==b['head']==name and r['backend']=='trainer_union50'
        assert r['runtime']==RT and r['initial']==INITIAL and r['dev']==DEV
        assert not r['review'] and (r['rollouts'],r['optimizer_steps'])==(512,64)
        assert len(b['steps'])==len(ref['steps'])==8
        c=Counter()
        for i,(st,h) in enumerate(zip(b['steps'],ref['steps'],strict=True),1):
            file=E/f'audit50/shadow-wiki-{name}-{i}.json'
            z=read(file)
            assert sha(file)==st['shadow']==h and st['step']==z['step']==i
            assert z['training_only'] and z['runtime']==RT and z['head']==name
            assert z['source']==r['files'][f'results/clean_train/{name}/update_{i}/summary.json']
            assert all(st['counts'][k]==v for k,v in z['counts'].items())
            c.update(st['counts'])
            for contrast,k in [('S_vs_FCS','S_minus_Card'),('RD_vs_R0','RD_minus_R0')]:
                effect=z['contrasts'][contrast]
                c[k+'_changed']+=effect['changed']
                c[k+'_abs_gt_001']+=effect['gt_1em3']
            c['interaction_changed']+=z['contrasts']['interaction']['changed']
            if i==1:
                pair=read(E/f'audit50/paired-wiki-s{s}.json')
                assert pair['passed'] and not pair['violations']
                assert pair['union_sha256']==r['union_sha256']==z['union_sha256']
                facts=(z['counts'],z['contrasts'],z['physical'])
                assert first.setdefault(s,facts)==facts
        assert all(c[k]==v for k,v in b['totals'].items())
        values=validate(data[name])
        assert data[name]['counts']['coverage']['rollouts']==512
        assert all(c[k]==values[k] for k in set(c)&set(values))
        if s in '12':
            old=read(E/'audit58/depth-wiki-s12.json')['runs'][name]
            assert (old['deep'],old['immediate'],old['further'])==(data[name]['counts'].get('deep',{}).get('roots',0),values['next_wave_lost'],values['deeper_lost'])
    group=data['pooled']
    assert set(group['counts'])==set.union(*(set(data[k]['counts']) for k in a['refs']))
    for tag,counts in group['counts'].items():
        assert Counter(counts)==sum((Counter(data[k]['counts'].get(tag,{})) for k in a['refs']),Counter())
        for field,num in counts.items():
            seeds=[data[k]['distinct_questions'].get(tag,{}).get(field,0) for k in a['refs']]
            assert max(seeds)<=group['distinct_questions'][tag][field]<=min(num,128,sum(seeds))
    if arm=='R0':
        old=E/'audit59/r0-traces.json'
        assert sha(old)=='6d0ce60947d2e4085020a0a7d9f2a46080b972c032dedcd30f5213c77ae79f35'
        prev=read(old)
        assert a['refs']==prev['refs']
        for run,info in prev['runs'].items():
            for stat,tags in info.items():
                for tag,fields in tags.items():
                    for k,n in fields.items():
                        assert data[run][stat].get(tag,{}).get(k,0)==n,(run,tag,k)
    values=validate(group)
    print(arm,'roots, cascades, deep, joint, saved, interaction, opposite sign, questions affected by opposite sign',
          values['roots'],values['hard_cascades'],group['counts'].get('deep',{}).get('roots',0),values['joint'],
          values['saved_original_descendants'],values['interaction_changed'],values['opposite_sign_delta'],
          group['distinct_questions']['all']['opposite_sign_delta'])
    return values

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if sys.argv[1:] not in ([],['--with-S']):raise ValueError('use --with-S once all four arms have been accepted')
    first={}
    arms=MAIN+(('S',) if sys.argv[1:] else ())
    total=sum((arm_records(k,first) for k in arms),Counter())
    print('exposures only',[(k,total[k]) for k in ('roots','hard_cascades','joint','interaction_changed','opposite_sign_delta','saved_original_descendants')])
    per_pair=Counter()
    for seed,(c,stats,n) in first.items():
        pair=read(E/f'audit50/paired-wiki-s{seed}.json')
        assert not stats['interaction']['changed']
        assert stats['S_vs_FCS']==stats['RD_vs_R0']
        for tag in ('F_CS_vs_S','R0_vs_RD'):
            item=pair[tag]
            u=item['advantages']['posted_cascade']
            v=item['advantages']['all_except_cascades']
            assert u['n']==c['hard_cascades']==c['repaired_cascades']
            assert u['changed']==stats['S_vs_FCS']['changed']
            assert u['sign_reversals']==c['hard_sign_flips']==c['repaired_sign_flips']
            assert u['n']+v['n']==item['advantages']['all']['n']
            assert not v['changed'] and not item['teacher']['all']['same_input_token_logp']['changed']
            per_pair[tag+'_identical_inputs']+=item['teacher']['all']['same_input']
        per_pair.update(cascades=u['n'],changed=u['changed'],flips=u['sign_reversals'],outside=v['n'])
    print('paired first update per contrast',dict(per_pair))
    surface=helper('audit55','check.py','8a9788e2cc5ccffc1f4ee4d55b212d46e385cb6cbde80ee0b18075bdd1404405')
    with redirect_stdout(StringIO()):
        surface.check_record(E/'audit55/surface-wiki-s3-readmit.json')
    print('seed 3 readmission trace cross-check passed')
    m=D/'evidence.sha256'
    if m.is_file():
        lines=m.read_text().splitlines()
        for line in lines:
            h,key=line.split('  ',1)
            assert sha(J/key)==h,key
        print('manifest',len(lines),sha(m))
