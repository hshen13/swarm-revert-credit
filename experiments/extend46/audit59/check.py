"""Offline cross-checks on R0 aggregate training diagnostics and scripted development seals."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())

def training():
    result=E/'audit59/r0-traces.json'
    assert h(result)=='6d0ce60947d2e4085020a0a7d9f2a46080b972c032dedcd30f5213c77ae79f35'
    out=read(result)
    for field,path in [('script','audit59/r0_traces.py'),('paths','audit58/paths.py'),('shadow','audit50/shadow.py'),
                       ('decomposer','audit51/decompose.py')]:
        assert h(J/path)==out[field]
    assert not out['generated_replies'] and not out['held_questions']
    src=out['runs']
    assert set(src)=={'R0-s1','R0-s2','R0-s3','pooled'}
    for name,info in out['refs'].items():
        seed=name[-1]
        f=E/f'fit50/verified/wiki/{name}.json'
        g=E/f'audit51/decomp-wiki-{name}.json'
        rec,dec=read(f),read(g)
        assert info['receipt']==h(f)==dec['receipt'] and info['decomp']==h(g)
        assert rec['runtime']==out['runtime'] and rec['backend']=='trainer_union50'
        assert rec['run']==name==dec['head'] and (rec['rollouts'],rec['optimizer_steps'])==(512,64)
        assert not rec['review'] and len(dec['steps'])==len(info['steps'])==8
        totals=Counter()
        counts=src[name]['counts']['all']
        for i,(step,pin) in enumerate(zip(dec['steps'],info['steps'],strict=True),1):
            path=E/f'audit50/shadow-wiki-{name}-{i}.json'
            z=read(path)
            assert z['runtime']==out['runtime'] and h(path)==step['shadow']==pin and z['training_only']
            assert z['source']==rec['files'][f'results/clean_train/{name}/update_{i}/summary.json']
            assert z['head']==name and step['step']==z['step']==i
            assert all(step['counts'][k]==v for k,v in z['counts'].items())
            totals.update(step['counts'])
            for arm,key in [('RD_vs_R0','RD_minus_R0'),('S_vs_FCS','S_minus_Card')]:
                effect=z['contrasts'][arm]
                totals[key+'_changed']+=effect['changed']
                totals[key+'_abs_gt_001']+=effect['gt_1em3']
            totals['interaction_changed']+=z['contrasts']['interaction']['changed']
            if i==1:
                assert z['union_sha256']==rec['union_sha256']
                for group in ('F-GS','F-GP'):
                    other=read(E/f'audit58/contrast-wiki-{group}.json')['runs'][group+'-s'+seed]
                    assert other['union']==rec['union_sha256']
                    assert z['counts']['roots']==other['first']['roots']
                    assert z['counts']['hard_cascades']==other['first']['cascade']
                    assert z['counts']['hard_sign_flips']==other['first']['sign_reversal']
                    assert z['counts']['repaired_sign_flips']==other['first']['sign_reversal_readmit']
                    assert z['contrasts']['S_vs_FCS']['changed']==other['first']['changed']
                    assert z['contrasts']['RD_vs_R0']['changed']==other['first']['changed_readmit']
        assert all(totals[k]==v for k,v in dec['totals'].items())
        assert all(totals[k]==v for k,v in counts.items() if k in totals)
        if seed in '12':
            b=read(E/'audit58/depth-wiki-s12.json')['runs'][name]
            assert b['deep']==src[name]['counts'].get('deep',{}).get('roots',0)
            assert b['immediate']==counts['next_wave_lost'] and b['further']==counts['deeper_lost']
    pooled=src['pooled']
    for tag,values in pooled['counts'].items():
        for k,value in values.items():
            n=[src[name]['counts'].get(tag,{}).get(k,0) for name in out['refs']]
            q=[src[name]['distinct_questions'].get(tag,{}).get(k,0) for name in out['refs']]
            assert sum(n)==value and max(q)<=pooled['distinct_questions'][tag][k]<=min(128,sum(q),value)
    for name,r in src.items():
        part=r['counts']
        z=Counter(part['all'])
        for tags in [('no_descendant','next_only','deep'),('rd_no_loss','rd_next_only','rd_deep'),('binary','nonbinary')]:
            assert sum((Counter(part.get(k,{})) for k in tags),Counter())==z
        assert z['hard_cascades']==sum(part.get(k,{}).get('roots',0) for k in ('deep','next_only'))
        assert z['interaction_changed']==z['positive']+z['negative']<=z['joint']
        assert z['saved_original_descendants']==z['next_wave_lost']+z['deeper_lost']-z['rd_next_wave_lost']-z['rd_deeper_lost']
        for prefix in ['S_minus_Card','RD_minus_R0']:
            assert z[prefix+'_flip']==z[prefix+'_positive_to_negative']+z[prefix+'_negative_to_positive']
            assert z[prefix+'_changed']==z[prefix+'_increased']+z[prefix+'_decreased']<=z['hard_cascades']
        print(name,z['roots'],z['hard_cascades'],z['joint'],z['saved_original_descendants'],z['interaction_changed'])

def simulation():
    path=D/'scripted.json'
    assert h(path)=='2ae1bbd449777fb99fe27bc9534c151e4e36e3c299390aa575da24192bbfbc98'
    z=read(path)
    assert z['program']==h(D/'grade.py')
    old=read(J/'audit58/events.json')['results']
    assert set(z['results'])=={'natural','fixed_readout_w4'}
    for proto,result in z['results'].items():
        assert set(result['kinds'])==set(old)
        for name,s in result['kinds'].items():
            assert s['questions']==27 and s['families']==1 and len(s['events'])==6
            for group,d in s['events'].items():
                role,tag=group.split('.')
                ref=old[name][tag][role]
                assert d['correct']==ref['observed'] and s['assigned']==ref['n']
                assert sum(d[k] for k in ('correct','other','uncalled','rejected','malformed','abstain'))==s['assigned']
                for m in ('one','card','hard','R0','RD'):
                    assert d[m+'.wrong']==ref[m+'_wrong']==d[m+'.false_keep']+d[m+'.false_loss']
                for a,b in (('one','hard'),('hard','RD'),('R0','RD')):
                    k=a+'_vs_'+b
                    assert d[k+'.gain']==d[a+'.wrong']-d[b+'.wrong']==ref[k+'_gain']
                    assert abs(d[k+'.gain'])<=d[k+'.disagreement']==ref[k+'_disagreement']
        assert sum(s['assigned'] for s in result['kinds'].values())==864
        print(proto,z['counts'][proto]['calls'],'scripted calls')
    assert z['results']['natural']['kinds']==z['results']['fixed_readout_w4']['kinds']

def scratch(root):
    import project as p
    s=read(D/'scripted.json')
    ref=p.read(root/'receipt.json',s['reference'])
    assert h(root/'calls/seal.json')==ref['run']
    assert ref['projector']==h(D/'project.py') and ref['runner']==h(D/'dev_run.py')
    for part in read(root/'calls/seal.json')['records']:
        assert h(root/'calls'/part['file'])==part['sha256']
    p.inventory(root/'facts',ref['factual'],ref['run'],ref['input'],864,24)
    p.inventory(root/'pred',s['predictions'],ref['factual'],ref['input'],864,24)
    handoff=p.read(root/'grade/seal.json',s['feed'])
    assert handoff['predictions']==s['predictions'] and handoff['receipt']==s['reference']
    assert len(handoff['parts'])==72 and all(h(root/'grade'/k)==v for k,v in handoff['parts'])
    print('four private development archives verified')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    training()
    simulation()
    if len(sys.argv)>1:scratch(Path(sys.argv[1]))
    manifest=D/'evidence.sha256'
    if manifest.exists():
        lines=manifest.read_text().splitlines()
        for line in lines:
            value,key=line.split('  ',1)
            assert h(J/key)==value,key
        print('manifest',len(lines),h(manifest))
