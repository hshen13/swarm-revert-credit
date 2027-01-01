"""Local cross-checks, no private archives, secrets or GPU."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
sys.path.insert(0,str(J/'answer57'))
import bound as b
def h(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def manifest(f):
    lines=f.read_text().splitlines()
    for line in lines:
        value,k=line.split('  ',1)
        assert h(J/k)==value,k
    print(f.name,len(lines),h(f))

def empirical():
    paths={k:E/f'audit57/{k}-wiki-s12.json' for k in ('prompts','recount','cross')}
    p,r,c=[read(x) for x in paths.values()]
    assert p['script']==h(D/'prompts.py') and c['script']==h(D/'cross.py') and r['script']==h(D/'recount8.py')
    assert c['reference']==h(paths['prompts']) and c['counts_and_questions_reproduced'] and c['runs']==8
    assert p['runtime']==r['runtime'] and r['verifier']==c['verifier']
    g2=read(E/'audit56/groups-wiki-s12.json')
    pool=Counter()
    lex=Counter()
    timing=Counter()
    total=Counter()
    for seed in '12':
        groups=read(E/f'audit54/groups-wiki-s{seed}.json')
        for a in ('F-GS','F-GP'):
            auto=groups['arms'][a]
            pre=g2['runs'][a+'-s'+seed]
            assert auto['receipt']==pre['receipt'] and auto['counts']==pre['counts']
            assert pre['zero_steps']==len(auto['zero_gradient_steps'])
        report=read(J/f'audit53/report-wiki-s{seed}.json')
        assert report['availability']==p['availability'][seed]==h(E/f'audit53/availability-wiki-s{seed}.json')
        seeds=Counter()
        for pair in ('direct','readmit'):
            path=E/f'audit55/surface-wiki-s{seed}-{pair}.json'
            assert r['sources'][seed+'-'+pair]==h(path)
            for k,ref in read(path)['runs'].items():
                z=Counter(p['runs'][k]['counts'])
                a=report['arms'][k.split('-s')[0]]
                assert ref['receipt']==a['receipt']==p['runs'][k]['receipt']
                assert z['roots']==a['availability']['roots']
                assert z['next_other']==z['other']+z['linked']
                assert z['linked']==sum(v for key,v in z.items() if key.startswith('linked_'))
                assert z['other']==sum(v for key,v in z.items() if key.startswith('other_'))
                assert z['linked']-z['linked_removed']==a['availability']['shared_children']
                assert z['linked_new_trigger_set']==a['availability']['shared_set_changed']
                for prop,val in r['runs'][k].items():
                    if not prop.startswith('exact_return'):assert ref['stats']['no_alias'][prop]==val
                lex.update(r['runs'][k])
                seeds.update(z)
        print('seed',seed,dict(seeds))
        pool.update(seeds)
        total.update(report['summed_occurrences'])
        timing.update(report['summed_timing'])
    assert total['hard_lost']==timing['descendants']==total['no_insert']+timing['joint_lost']
    assert timing['joint_lost']==timing['self']+timing['delay_1'] and not total['rescued_roots']
    assert pool['linked']-pool['linked_removed']==sum(pool['linked_'+k] for k in ['new_trigger_set','reordered','same_trigger_new_text'])
    assert set(p['runs'])==set(r['runs']) and len(r['runs'])==8
    assert all(val<=min(128,sum(p['distinct'][s].get(k,0) for s in '12'))
               for k,val in p['distinct']['all'].items())
    print('pooled',dict(pool),'joint',total['joint'],timing['joint_lost'],c['distinct_training_questions_joint'])
    print('no-alias',dict(lex),r['distinct']['all'])

def protocol():
    manifest(J/'answer57/native.sha256')
    pins=read(J/'answer57/pins-wiki-s2.json')
    assert len(pins)==6
    policies=set()
    inventories=set()
    traces={}
    for name in ('qwen','mini'):
        log=read(E/f'answer57/{name}.json')
        assert log['source']==b.source_hash() and log['manifest']==h(J/'answer57/native.sha256')
        base=read(E/f'relay54/preflight-{name}.json')['records'][0]
        assert log['profiles']['base']==base
        assert set(log['profiles'])==set(log['simulated'])==({'base'}|set(pins) if name=='qwen' else {'base'})
        for key,idt in log['profiles'].items():
            for attr in ('tokenizer','model_revision','model_files_sha256','runtime_sha256','identity_sha256','caps'):
                assert idt[attr]==base[attr]
            if key!='base':
                a=idt['adapter']
                path=E/f'fit50/verified/wiki/{key}.json'
                assert a['receipt_sha256']==h(path)==pins[key] and a['source']==read(path)['checkpoint']
                assert a['proof']['tensors']==256 and a['export']['adapter_model.safetensors']==idt['adapter_sha256']
            exp=log['simulated'][key]
            policies.add(exp['policy'])
            inventories.add(exp['inventory'])
            for proto,z in exp['protocols'].items():
                assert traces.setdefault(proto,z['trace'])==z['trace']
                t=z['counts']
                assert t['assigned']==8*4*(b.paired.END[proto]-1)
                assert t['adapted_calls']==(0 if key=='base' else t['reader'])
                assert t['calls']==t['reader']+t['answerer']<=t['upper']
                assert t['completion_tokens']+t['prompt_tokens']==t['total_tokens']
    assert len(policies)==len(inventories)==8 and len(traces)==2
    print('8 scripted profiles. CPU seals and token accounting verified.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    assert h(J/'audit56/evidence.sha256')=='9cdf154fbfe0ef11b0444b8dac38e27e254c4fe2c025b2b518e478b26f659c17'
    manifest(J/'audit56/evidence.sha256')
    empirical()
    protocol()
    if (D/'evidence.sha256').exists():manifest(D/'evidence.sha256')
