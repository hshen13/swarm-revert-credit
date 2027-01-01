"""Read only CPU checks of sealed updates. Never export prompts, labels or trajectories."""
from collections import Counter
import hashlib,json,math,sys
from pathlib import Path

def read(p,pin=None):
    b=p.read_bytes()
    if pin:assert hashlib.sha256(b).hexdigest()==pin
    return json.loads(b)

def inspect(folder,config):
    s=read(folder/'summary.json')
    assert s['rollouts']==64 and len(s['optimizer_steps'])==8
    def load(f):return read(folder/f,s['files'][f])
    x=load('rollout.json')
    y=load('scores.json')
    t=y['scoring']
    g=Counter()
    assert x['inference_stack']['enforce_eager'] is False and x['inference_stack']['scheduler_verified']
    assert len(x['rows'])==64 and set(Counter(r['problem'] for r in x['rows']).values())=={4}
    g.update(steps=1,policy_trajectories=64,questions=16,optimizer_steps=8)
    caps=config['reader_cap'],config['answerer_cap']
    assert caps in ((32,16),(64,32))
    for r in x['rows']:
        assert not r['waves'][0]['board_before']
        last=r['waves'][-1]
        final=last['answerer']
        assert final
        g['final_cut']+=int(final['finish']=='length')
        g['unparsable']+=not r['parsable']
        g['posts']+=len(last['board'])
        calls=[]
        for w in r['waves']:
            calls.extend((a['call'],0) for a in w['readers'])
            if w['answerer'] is not None:calls.append((w['answerer'],1))
        assert len(calls)<=67 and sum(c['completion_tokens'] for c,_ in calls)<=64*caps[0]+3*caps[1]
        for c,a in calls:
            assert c['cap']==caps[a] and c['finish'] in ('stop','length')
            assert 0<c['completion_tokens']<=caps[a] and (c['finish']!='length' or c['completion_tokens']==caps[a])
            g['policy_calls']+=1
            g['policy_cuts']+=c['finish']=='length'
            g['policy_input']+=c['prompt_tokens']
            g['policy_output']+=c['completion_tokens']
    assert g['policy_input']==x['prompt_tokens'] and g['policy_output']==x['completion_tokens']
    assert len(y['factual'])==64 and y['arm']==s['arm']==config['arm']
    assert t['scorer_stack']['generated_tokens']==0 and set(t['score_paths'])=={'trainer_forward48'}
    g['scored_boards']=len(t['log_scores'])
    for group,logps in zip(t['trainer_calls'],t['log_scores'],strict=True):
        for call,logp in zip(group,logps,strict=True):
            assert math.isfinite(logp) and math.fsum(call['tokens'])==logp and logp<=1e-6
            g['alias_sequences']+=1
            g['teacher_input']+=call['prompt_tokens']
            g['teacher_target']+=call['completion_tokens']
    assert (g['teacher_input'],g['teacher_target'])==(t['prompt_tokens'],t['completion_tokens'])
    g['edits']=len(y['edits'])
    if y['arm'] in ('R0','RD'):
        for e in y['edits']:
            a=e['trace']
            hard=len(a['cone'])>1
            surviving=len(a['rd']['removed'])>1
            assert (not surviving or hard) and surviving==(e['correction'] is not None)
            g['hard_cascades']+=hard
            g['rd_cascades']+=surviving
            g['substituted_roots']+=bool(a['r0']['inserted'])
            g['avoided_cascades']+=int(hard and not surviving)
    assert g['scored_boards']==64+g['edits']+g['rd_cascades']
    return g

if __name__=='__main__':
    assert __debug__
    root=Path.cwd()
    assert root.name in ('wiki','musique','hotpot') and root.parent.name=='fit48'
    folders=sorted((root/'results/clean_train').glob('*-s*'))
    for d in folders:
        if sys.argv[1:] and d.name not in sys.argv[1:]:continue
        summaries=sorted(d.glob('update_*/summary.json'))
        if not summaries:continue
        config=read(d/'config.json')
        assert [s.parent.name for s in summaries]==['update_'+str(i+1) for i in range(len(summaries))]
        counts=sum([inspect(p.parent,config) for p in summaries],Counter())
        print(d.name,json.dumps(counts,sort_keys=True))
