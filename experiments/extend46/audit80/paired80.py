"""Check an accepted MuSiQue control and EWR on CPU. Only first batch is paired."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from math import isfinite,fsum
import importlib.util,json,os,sys
J=Path('/workspace/arr_swarm/rounds/extend46')
SOURCE=J/'audit61/groups8.py'
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
COST='87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96'

def count(rows,answers):
    t=Counter(posts=len(rows),answerers=len(answers))
    for hit,v,h,n,p in rows:
        assert type(hit) is bool and isfinite(v+h)
        key=('hit' if hit else 'other')+('_positive' if v>0 else '_negative' if v<0 else '_zero')
        t[key]+=1
        t[key+'_tokens']+=n
        t['shifted']+=v!=h
    for label,i in [('match',0),('ewr',1),('shuffle',2)]:
        active=[r for r in rows if r[i]]
        t[label+'_active_readers']=len(active)
        t[label+'_reader_completion']=sum(r[3] for r in active)
        t[label+'_reader_prompt']=sum(r[4] for r in active)
        t[label+'_nonhit_active']=sum(not r[0] for r in active)
        t[label+'_hit_active']=sum(r[0] for r in active)
    t['active_answers']=sum(v!=0 for v,n,p in answers)
    t['answer_completion']=sum(n for v,n,p in answers if v)
    t['answer_prompt']=sum(p for v,n,p in answers if v)
    assert t['match_active_readers']==sum(x[0] for x in rows)
    assert Counter(r[1] for r in rows)==Counter(r[2] for r in rows)
    assert t['ewr_active_readers']==t['shuffle_active_readers'] and t['shifted']!=1
    t['rollouts']=1;t['empty']=int(not rows)
    t['same_support']=int(all(bool(a)==bool(b) for a,b,_,_,_ in rows))
    t['moved']=int(len(rows)>1);t['changed_by_shuffle']=int(t['shifted']>0)
    t['same_signed_total']=int(fsum(q[1] for q in rows)==fsum(q[2] for q in rows))
    return t

def summarize(batch):
    z=Counter()
    for x in batch:z.update(x)
    return dict(z)

def measure(g,rows,raw,weights,arm,tasks):
    measured=[]
    for row in rows:
        ep=row['episode']
        names=set(map(g.norm,tasks[row['problem']][1]))
        ordered=[];seeds=[];answers=[]
        for w in row['waves']:
            for a in w['readers']:
                call=a['call']
                key=(ep,call['action'])
                if not a['posted']:
                    assert weights[key]==0 and key not in raw
                    continue
                hit=g.norm(a['card']['value']) in names
                ordered.append((key,hit,raw[key],call['completion_tokens'],call['prompt_tokens']))
                seeds.append(call['seed'])
            for c in w.get('answerer_samples',()):
                answers.append((weights[ep,c['action']],c['completion_tokens'],c['prompt_tokens']))
        perm=g.permute(ep,seeds,[z[2] for z in ordered])
        items=[]
        for (key,hit,val,n,p),shuf in zip(ordered,perm,strict=True):
            assert weights[key]=={'S':val,'MATCH':float(hit),'SHUFFLE':shuf}[arm]
            items.append((hit,val,shuf,n,p))
        measured.append(count(items,answers))
    return Counter(summarize(measured))

def verify(g,v,cost,tasks,fixed,arm,seed,shared):
    proof,pin,updates=g.prove(arm,seed)
    head=proof['run']
    home=g.W/'results/clean_train'/head
    def get(path):return g.read(path,proof['files'][path.relative_to(g.W).as_posix()])
    assert get(home/'config.json')==dict(fixed,arm=arm,seed_index=seed,seed_offset=(seed-1)*1000)
    label={'MATCH':'match','S':'ewr','SHUFFLE':'shuffle'}[arm]
    prev=None
    steps=[]
    for i,r in enumerate(updates,1):
        assert r['step']==i and r['credit']['path']=='trainer_union50'
        work=home/f'update_{i}'
        summary=get(work/'summary.json')
        assert r['summary_sha256']==g.sha(work/'summary.json')
        if prev is None:assert summary['before']['weights']==g.INITIAL
        else:assert summary['before']==prev
        prev=summary['after']
        rule=summary['credit']
        assert rule['reader_credit']==arm and rule['answerer_score']=='s_sync'
        assert rule['reader_score']==('match' if arm=='MATCH' else 's_sync')
        questions=list(tasks)[16*(i-1):16*i]
        assert summary['questions']==questions
        costs,union=cost.inspect_update(work,get(home/'config.json'),r['summary_sha256'])
        rollout=get(work/'rollout.json');stack=rollout['inference_stack']
        assert stack['model_revision']==stack['tokenizer_revision']==g.REV
        assert stack['seed']==g.BASE_SEED and rollout['seed_offset']==(seed-1)*1000
        rows=rollout['rows']
        scores=get(work/'scores.json')
        outputs=get(work/'advantages.json')['outputs']
        assert r['stack_sha256']==g.digest(stack)==shared.setdefault('stack',g.digest(stack))
        teacher=g.digest(scores['scoring']['scorer_stack'])
        assert teacher==shared.setdefault('teacher',teacher)
        calls,weights=g.index_actions(rows,outputs,seed,i,questions)
        stats,raw=g.check_credits(arm,rows,tasks,scores,weights)
        opt=v.optimizer(rows,outputs,weights.copy(),summary,questions,calls)
        assert all(r[key]==n for key,n in opt.items())
        t=measure(g,rows,raw,weights,arm,tasks)
        assert t['same_signed_total']==t['rollouts']==stats['rollouts']==64
        assert t['posts']==stats['posts']==costs['posts']==len(raw)
        assert t['answerers']==stats['answerers']==costs['answerer_calls']
        assert t['empty']==stats['empty']
        if arm=='MATCH':assert stats['matching_posts']==t['match_active_readers']
        if arm=='SHUFFLE':assert stats['changed_assignments']==t['shifted']
        for field in ('prompt','completion'):
            charge=t[label+'_reader_'+field]+t['answer_'+field]
            assert costs['optimizer_'+field+'_tokens']==2*charge
            assert costs['old_policy_'+field+'_tokens']==charge
        assert sum(x['actions'] for x in summary['optimizer_steps'])==2*(t[label+'_active_readers']+t['active_answers'])
        if i==1:
            assert union==proof['union_sha256']
            sample=g.digest([[{k:v for k,v in m.items() if k!='advantage'} for m in outputs],
                [r['waves'][-1]['board'] for r in rows],scores['factual'],
                [m['advantage'] for m in outputs if m['reader'] is None]])
            first=(sample,union,raw,dict(t),proof['dev'])
            assert shared.setdefault('first',first)==first
        steps.append(dict(summary=r['summary_sha256'],counts=dict(t),calls=len(calls),em=stats['correct']))
    assert len(steps)==8 and prev['weights']==proof['after'] and pin==g.sha(J/f'fit50/verified/musique/{head}.json')
    return dict(receipt=pin,union=proof['union_sha256'],steps=steps,counts=summarize(z['counts'] for z in steps))

def run(other,seed):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    assert other in ('MATCH','SHUFFLE') and 1<=seed<=5
    assert SOURCE.resolve()==SOURCE and sha256(SOURCE.read_bytes()).hexdigest()==GPIN
    spec=importlib.util.spec_from_file_location('audit8',SOURCE)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,fixed=g.validate_runtime()
    cost=g.load(g.COST,COST)
    shared={}
    reports={a:verify(g,v,cost,tasks,fixed,a,seed,shared) for a in ('S',other)}
    assert not (J/'STOP').exists()
    return dict(script=g.sha(Path(__file__)),groups=GPIN,cost=COST,runtime=g.RUNTIME,seed=seed,
                control=other,records=reports,training_only=True,matched_first=True,
                scope='Observed assignments for the named arms. Reassignments on fixed calls are arithmetic only. No generation.')
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1],int(sys.argv[2])),sort_keys=True,allow_nan=False))
