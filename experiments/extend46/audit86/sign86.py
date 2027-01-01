"""Fixed-trajectory training credit audit. No evaluation, generation, or updates."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from itertools import combinations
from math import exp,fsum,isclose,isfinite
import importlib.util,json,os,sys
J=Path('/workspace/arr_swarm/rounds/extend46')
PROTOCOL='128ba2d049d8eafeb78359e8713726ced39fb8655d0bfb15c54ef86f660bb25a'
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
APER='949ccc369e437dc6c9b7d3a48fbc44c94de2b8a342ca7446eb262f5b7df227a8'
COST='87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96'
def close(a,b):
    assert isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)
def total(seq):
    seq=list(seq)
    out={}
    for k in sorted(set().union(*(t.keys() for t in seq))):
        v=[c.get(k,0) for c in seq]
        out[k]=sum(v) if all(type(z) is int for z in v) else fsum(v)
    return out

def partition(before,after,ids):
    n=len(ids)
    assert n==len(before)==len(after) and all(isfinite(x) for x in before+after)
    t=Counter(episodes=1,empty=int(not n),roots=n)
    delta=[b-a for a,b in zip(before,after)]
    t['changed']=sum(v!=0 for v in delta)
    t['changed_rate']=t['changed']/max(1,n)
    t['sign_flip']=sum(a*b<0 for a,b in zip(before,after))
    t['episode_changed']=int(any(delta))
    t['episode_nonuniform']=int(len(set(delta))>1)
    t['episode_single_direction']=int(bool(delta) and min(delta)*max(delta)>0)
    t['episode_mixed_delta']=int(bool(delta) and min(delta)<0<max(delta))
    t['episode_mixed_before']=int(bool(before) and min(before)<0<max(before))
    t['episode_mixed_after']=int(bool(after) and min(after)<0<max(after))
    mu=fsum(delta)/max(1,n)
    t['energy']=fsum(x*x for x in delta)
    t['uniform']=n*mu**2
    t['within']=fsum((x-mu)**2 for x in delta)
    close(t['energy'],t['within']+t['uniform'])
    t['reader_within']=t['same_reader_within']=0.
    for i,j in combinations(range(n),2):
        a,b=before[i]-before[j],after[i]-after[j]
        role='same_reader' if ids[i]==ids[j] else 'reader'
        if a*b<0:status='flip'
        elif a==0 and b!=0:status='split'
        elif b==0 and a!=0:status='tie'
        elif a==b==0:status='both_tie'
        else:status='stable'
        t[role+'_pairs']+=1
        t[role+'_'+status]+=1
        t[role+'_within']+=(delta[i]-delta[j])**2/n
        t[role+'_strict']+=status=='flip' and min(abs(a),abs(b))>.001
    close(t['within'],t['reader_within']+t['same_reader_within'])
    for name in ('energy','uniform','within','reader_within','same_reader_within'):
        t[name+'_board']=t[name]/max(1,n)
    for name in ('flip','strict','split','tie'):
        t['episodes_reader_'+name]=int(t['reader_'+name]>0)
        t['per_episode_reader_'+name]=t['reader_'+name]/max(1,t['reader_pairs'])
    t['eligible']=int(bool(t['reader_pairs']))
    return dict(t)

def exposure(t,role,v,call):
    t[role]+=1
    if v:
        t[role+'_active']+=1
        t[role+'_neg']+=v<0
        for name in ('completion','prompt'):t[role+'_'+name]+=call[name+'_tokens']

def opposition(group, before, after, cascade, hit, protected, uncovered, deep):
    """Root-wise sign crossing vs posted group reward. No filtering by effect size."""
    assert all(map(isfinite,(group,before,after)))
    if not cascade:assert before==after
    prev=before*group<0
    new=after*group<0
    event='kept' if prev and new else 'introduced' if new else 'removed' if prev else 'neither'
    changed=before!=after
    reverse=before*after<0
    strict=min(abs(group),abs(before),abs(after))>.001
    t=Counter(n=1,opposed_before=int(prev),opposed_after=int(new),changed=int(changed),
              reversed=int(reverse),activated=int(not before and after!=0),silent=int(before!=0 and not after),
              in_cascade=int(cascade),saved=int(protected),deep=int(deep),uncovered=int(uncovered),hit=int(hit),
              opposite_strict=int(new and strict),equal=int(before==after and new),group_zero=int(group==0),
              delta_abs=abs(after-before),effect_abs=abs(after),opposed_abs=abs(after) if new else 0.)
    t[event]=1
    if prev or new:
        for k,flag in [('strict',strict),('hit',hit),('cascade',cascade),('group_pos',group>0),
                       ('group_neg',group<0),('saved',protected),('uncovered',uncovered),
                       ('is_deep',deep),('weight_change',changed),('reverse',reverse)]:
            t[event+'_'+k]=int(flag)
        t[event+'_abs']=abs(after)
    return t

def add_pair(counts,prefix,x):
    for key,v in x.items():counts[prefix+'_'+key]+=v

def batch(g,v,prompts,tasks,rows,scores,weights,arm):
    table=scores['scoring']['union_calls']
    idx=scores['scoring']['union_index']
    pos,tail=0,len(idx['D'])
    out=dict(X=[],Y=[],actions=[])
    for j,r in enumerate(rows):
        p,ep=r['problem'],r['episode']
        q,gold=tasks[p]
        groups=[set(map(v.norm,aliases)) for aliases in prompts.aliases(gold)]
        def value(cards,keys):
            present={v.norm(c['value']) for c in cards}
            return sum(exp(fsum(table[i]['tokens'])) for z,i in zip(groups,keys,strict=True) if z&present)
        board=r['waves'][-1]['board']
        links={(w['wave'],a['reader']):a['triggers'] for w in r['waves'] for a in w['readers']}
        assert idx['D'][pos]==idx['H'][pos]==idx['P'][pos]==idx['G'][j]
        base=value(board,idx['G'][j])
        assert base==scores['factual'][ep][1]
        others=[scores['factual'][y['episode']][1] for y in rows if y['problem']==p and y['episode']!=ep]
        assert len(others)==3
        group=base-fsum(others)/3
        t=Counter(episodes=1,group_zero=int(group==0),group_negative=int(group<0),
                  group_positive=int(group>0),zero_score=int(base==0))
        pos+=1
        posted=[]
        for wave in r['waves']:
            for a in wave['readers']:
                call=a['call']
                actual=weights[ep,call['action']]
                role='posted' if a['posted'] else 'unposted'
                exposure(t,role,actual,call)
                exposure(t,'gs_'+role,group,call)
                if arm=='F-GS':assert actual==group
                if arm=='F-GP':assert actual==(group if a['posted'] else 0)
                if a['posted']:posted.append((wave['wave'],a,actual))
                elif arm!='F-GS':assert actual==0
            for c in wave.get('answerer_samples',()):
                exposure(t,'answer',weights[ep,c['action']],c)
        d,h,p0,rd,ids=[],[],[],[],[]
        for i,(card,(wave,a,actual)) in enumerate(zip(board,posted,strict=True)):
            assert (card['wave'],card['reader'],card['value'])==(wave,a['reader'],a['card']['value'])
            direct=board[:i]+board[i+1:]
            hard=v.edit(board,links,i,True)[0]
            r0=v.replay46(r,q,i,False)[0]
            repaired=v.replay46(r,q,i,True)[0]
            added=r0!=repaired
            c=base-value(direct,idx['D'][pos])
            s=base-value(hard,idx['H'][pos])
            w=base-value(r0,idx['P'][pos])
            z=base-value(repaired,idx['P'][tail if added else pos])
            if direct==hard:assert c==s and w==z and not added
            if arm in g.ARMS[:4]:
                assert actual==dict(zip(g.ARMS[:4],(c,s,w,z)))[arm]
            for label,credit in [('card',c),('ewr',s),('r0',w),('rd',z)]:
                t[label+'_active']+=credit!=0
                t[label+'_opposes_group']+=credit*group<0
                t[label+'_only']+=bool(credit) and not group
                t['group_without_'+label]+=bool(group) and not credit
            t['deep']+=any(k not in hard and k['wave']>wave+1 for k in board)
            t['cascade']+=direct!=hard
            t['repaired']+=added
            # Preserve each root as a matched comparison. "uncovered" checks any exact accepted alias.
            def covered(b):
                values={v.norm(c['value']) for c in b}
                return any(group & values for group in groups)
            hit=v.norm(card['value']) in set(map(v.norm,gold))
            protected=any(q in repaired and q not in hard for q in direct)
            for letter,b1,b2,pre,post in [('X',direct,hard,c,s),('Y',r0,repaired,w,z)]:
                lost=covered(b1) and not covered(b2)
                deep=any(k not in b2 and k['wave']>wave+1 for k in board)
                add_pair(t,letter,opposition(group,pre,post,b1!=b2,hit,protected,lost,deep))
            ids.append(card['reader'])
            d.append(c);h.append(s);p0.append(w);rd.append(z)
            pos+=1
            tail+=int(added)
        out['X'].append(partition(d,h,ids))
        out['Y'].append(partition(p0,rd,ids))
        out['actions'].append(dict(t))
    assert pos==len(idx['D'])==len(idx['H']) and tail==len(idx['P']) and len(rows)==len(idx['G'])==64
    return {k:total(z) for k,z in out.items()}

def check(g,grp,cost,v,tasks,settings,prompts,arm,seed,first):
    proof,pin,updates=g.prove(arm,seed)
    head=proof['run']
    home=g.W/'results/clean_train'/head
    def read(path):return g.read(path,proof['files'][path.relative_to(g.W).as_posix()])
    cfg=read(home/'config.json')
    assert cfg==dict(settings,arm=arm,seed_index=seed,seed_offset=(seed-1)*1000)
    steps=[]
    for num,entry in enumerate(updates,1):
        assert entry['step']==num and entry['credit']['path']=='trainer_union50'
        work=home/f'update_{num}'
        info=read(work/'summary.json')
        assert entry['summary_sha256']==g.sha(work/'summary.json')
        assert info['credit']['reader_credit']==arm and info['credit']['reader_score']==info['credit']['answerer_score']=='s_sync'
        rows=read(work/'rollout.json')['rows']
        scores=read(work/'scores.json')
        outs=read(work/'advantages.json')['outputs']
        names=list(tasks)[16*(num-1):16*num]
        assert names==info['questions']
        calls,weights=g.index_actions(rows,outs,seed,num,names)
        stats,_=g.check_credits(arm,rows,tasks,scores,weights)
        t,_=grp.analyze(rows,outs,scores,arm,v,set())
        charge,union=cost.inspect_update(work,cfg,entry['summary_sha256'])
        opt=v.optimizer(rows,outs,weights.copy(),info,names,calls)
        assert all(entry[k]==z for k,z in opt.items())
        block=batch(g,v,prompts,tasks,rows,scores,weights,arm)
        a=Counter(block['actions'])
        assert a['posted']==charge['posts']==stats['posts']
        assert a['answer']==charge['answerer_calls']
        for role,name in [('posted','posted'),('unposted','unposted'),('answer','answerer')]:
            assert a[role]==t[name] and a[role+'_active']==t[name+'_nonzero'] and a[role+'_neg']==t[name+'_negative']
        for tag in ['prompt','completion']:
            n=sum(a[label+'_'+tag] for label in ('posted','unposted','answer'))
            assert 2*n==charge['optimizer_'+tag+'_tokens'] and n==charge['old_policy_'+tag+'_tokens']
        if num==1:
            sample=g.digest([[{k:v for k,v in x.items() if k!='advantage'} for x in outs],
                  [y['waves'][-1]['board'] for y in rows],scores['factual'],
                  [x['advantage'] for x in outs if x['reader'] is None]])
            assert union==proof['union_sha256']
            common=(sample,union,proof['dev'],block['X'],block['Y'],
                    {k:v for k,v in a.items() if not k.startswith(('posted_','unposted_'))})
            assert first.setdefault(seed,common)==common
        steps.append(dict(summary=entry['summary_sha256'],counts=block,correct=stats['correct']))
    assert len(steps)==8 and g.sha(J/f'fit50/verified/musique/{head}.json')==pin
    return dict(receipt=pin,union=proof['union_sha256'],steps=steps,
        totals={key:total(step['counts'][key] for step in steps) for key in ('X','Y','actions')})

def main(controls):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    f=J/'audit61/groups8.py'
    assert f.resolve()==f and sha256(f.read_bytes()).hexdigest()==GPIN
    spec=importlib.util.spec_from_file_location('groups8',f)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W and g.ARMS[:4]==('F-CS','S','R0','RD')
    grp=g.load(g.GROUPS,APER)
    cost=g.load(g.COST,COST)
    v,tasks,fixed=g.validate_runtime()
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    scope=[(arm,s) for s in range(1,6) for arm in g.ARMS[:4]]
    for name in controls:
        assert name in {f'{a}-s{s}' for a in ['F-GS','F-GP'] for s in range(1,6)}
        arm,k=name.rsplit('-s',1)
        scope.append((arm,int(k)))
    assert not controls and len(scope)==len(set(scope))
    runs={};first={}
    for arm,s in scope:
        assert not (J/'STOP').exists()
        runs[f'{arm}-s{s}']=check(g,grp,cost,v,tasks,fixed,prompts,arm,s,first)
    assert not (J/'STOP').exists()
    return dict(script=g.sha(Path(__file__)),plan=PROTOCOL,groups=GPIN,exposure=APER,cost=COST,
        training_only=True,runtime=g.RUNTIME,shared_first=True,runs=runs,
        scope='Matched group sign comparisons on frozen training trajectories only. No decoding or held questions.')
if __name__=='__main__':print(json.dumps(main(sys.argv[1:]),sort_keys=True,allow_nan=False))
