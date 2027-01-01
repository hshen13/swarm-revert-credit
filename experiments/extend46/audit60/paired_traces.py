"""Static paired training-only diagnostics, one writer arm per invocation. No new replies. No held/dev reads.
'deep' means a hard cut spans >1 wave. Contrasts are FULL rule differences
within that stratum, not the causal effect of removing the deeper wave alone.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import importlib.util,json,math,os,re,sys

D=Path(__file__).resolve().parent
J=D.parent
ROOT=Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
RT='b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6'
ARMS=("F-CS","S","R0","RD")
SHADOW='29740bfe508206f6cbd32b43aa0239062ffb6ae229b0efe743a51dcf403fbcc5'
DECOMP='dfdc6dd48d369fa3cc7c1b8a8e8a5c40f324b7f8f248e4decd6b1fa8d6f1fe55'
PATHS='4769c83e0b351c82939078037328657e12dc2e78531e7f57ffb4c426bfe6e634'


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def verified(p,h):
    buf=p.read_bytes()
    assert sha256(buf).hexdigest()==h
    return json.loads(buf)


def cuts(board,links):
    # Independent dominator intersection, matching audit58/paths.py.
    gone=[set() for _ in board]
    causes=[]
    for i,c in enumerate(board):
        parents=[causes[k] for k,b in enumerate(board[:i]) if b['wave']==c['wave']-1 and
                 b['reader']!=c['reader'] and b['value'] in links[c['wave'],c['reader']]]
        assert bool(parents)==(c['wave']>1)
        ancestors=set.intersection(*parents) if parents else set()
        causes.append(ancestors|{i})
        for k in ancestors:gone[k].add(i)
    return gone


def preflight(writer,pins):
    rt=Path('runtime.sha256')
    assert sha(rt)==RT and sha(J/'audit58/paths.py')==PATHS
    assert sha(J/'audit51/decompose.py')==DECOMP and sha(J/'audit50/shadow.py')==SHADOW
    lock={name:h for h,name in (x.split('  ',1) for x in rt.read_text().splitlines())}
    paths=['train/verify_train.py','plan/clean/train.inputs.jsonl','plan/clean/train.labels.jsonl']
    for name in paths+[k for k in lock if k.startswith('code/') and k.endswith('.py')]:
        assert sha(Path(name))==lock[name]
    tasks={}
    data=[[json.loads(line) for line in Path(p).read_bytes().splitlines()] for p in paths[1:]]
    for q,label in zip(*data,strict=True):
        assert q['id']==label['id'] and q['id'] not in tasks
        tasks[q['id']]=(q,label['answers'])
    assert len(tasks)==128
    refs={}
    for seed,pin in enumerate(pins,1):
        arm=f'{writer}-s{seed}'
        ref=verified(J/f'audit51/decomp-wiki-{arm}.json',pin)
        assert ref['script']==DECOMP and ref['head']==arm and ref['dataset']=='wiki'
        rec=verified(J/f'fit50/verified/wiki/{arm}.json',ref['receipt'])
        assert rec['runtime']==RT and rec['backend']=='trainer_union50' and rec['run']==arm and rec['dataset']=='wiki'
        assert rec['rollouts']==512 and not rec['review'] and rec['optimizer_steps']==64 and len(ref['steps'])==8
        for step,x in enumerate(ref['steps'],1):
            folder=Path('results/clean_train')/arm/f'update_{step}'
            assert x['step']==step
            sh=verified(J/f'audit50/shadow-wiki-{arm}-{step}.json',x['shadow'])
            assert sh['dataset']=='wiki' and sh['script']==SHADOW and sh['step']==step and sh['head']==arm and sh['training_only']
            assert sh['runtime']==RT and sh['source']==rec['files'][str(folder/'summary.json')]
            for key in ('summary','rollout','scores','advantages'):
                path=folder/(key+'.json')
                assert sha(path)==rec['files'][str(path)]
        refs[arm]=(ref,rec)
    return refs,lock,tasks


def verify_repair(board,links,root,result,trace,cascade):
    # Independently recover original survivors from the inserted positions.
    # The frozen verifier checks textual validity and novelty of each substitute.
    pos=lambda c:(c['wave'],c['reader'])
    original={pos(c):j for j,c in enumerate(board)}
    changed={pos(c):c for c in result}
    assert len(changed)==len(result) and list(changed)==sorted(changed)
    new={p:changed[p] for p in changed if p not in original}
    assert [list(p) for p in new]==trace['inserted']
    target=pos(board[root])
    assert all(p>target for p in new)
    active=defaultdict(set)
    removed=[]
    for p in sorted(set(original)|set(new)):
        wave,reader=p
        valid=(wave==1 or any(k!=reader and val in links[p] for k,val in active[wave-1]))
        if p in original:
            i=original[p]
            if i==root or (cascade and wave>target[0] and not valid):
                assert p not in changed
                removed.append(i)
                continue
            assert changed[p]==board[i]
        else:
            assert valid
        active[wave].add((reader,changed[p]['value']))
    assert removed==trace['removed']


def compare(a,b,prefix):
    delta=b-a
    return {prefix+'_'+k:int(val) for k,val in dict(
        changed=delta!=0,increased=delta>0,decreased=delta<0,
        abs_gt_001=abs(delta)>.001,flip=a*b<0,positive_to_negative=a>0>b,
        negative_to_positive=a<0<b,positive_to_zero=a>0==b,negative_to_zero=a<0==b,
        zero_to_positive=a==0<b,zero_to_negative=a==0>b).items()}


def stats(vals):
    return dict(changed=len(vals),affected_questions=len({q for d,q,e in vals}),
        affected_rollouts=len({e for d,q,e in vals}),gt_1em3=sum(abs(d)>.001 for d,q,e in vals),
        sum_abs=math.fsum(abs(d) for d,q,e in vals),sum_signed=math.fsum(d for d,q,e in vals))


def batch(v,tasks,tok,arm,seed,step,ref,rec,add):
    writer=arm.rsplit("-s",1)[0]
    assert writer in ARMS
    path=Path('results/clean_train')/arm/f'update_{step}'
    def load(name):
        p=path/(name+'.json')
        return verified(p,rec['files'][str(p)])
    summary,rows,ss,outputs=load('summary'),load('rollout')['rows'],load('scores'),load('advantages')['outputs']
    assert (summary['arm'],summary['seed_index'],summary['step'])==(writer,seed,step)
    assert len(rows)==64 and all(r['problem'] in tasks for r in rows)
    _,proof=v.board_credit(writer,rows,tasks,ss,summary,tok)
    assert proof['path']=='trainer_union50'
    weights={(x['episode'],x.get('wave'),x.get('reader')):x['advantage'] for x in outputs}
    tab=ss['scoring']
    idx=tab['union_index']
    n,tail=0,len(idx['D'])
    changes={k:[] for k in ('S_vs_FCS','RD_vs_R0','interaction')}
    counts=Counter()
    for j,r in enumerate(rows):
        q=r['problem']
        ep=r['episode']
        task,gold=tasks[q]
        binary=v.BINARY46 and len(gold)==1 and v.norm(gold[0]) in ('yes','no')
        groups=tok.aliases(gold)
        def gate(board):
            have={v.norm(c['value']) for c in board}
            return tuple(binary or any(v.norm(a) in have for a in g) for g in groups)
        def score(board,keys):
            have={v.norm(c['value']) for c in board}
            return sum(math.exp(math.fsum(tab['union_calls'][key]['tokens']))
                       for key,names in zip(keys,groups,strict=True)
                       if binary or any(v.norm(a) in have for a in names))
        b=r['waves'][-1]['board']
        links={(w['wave'],a['reader']):a['triggers'] for w in r['waves'] for a in w['readers']}
        cut=cuts(b,links)
        assert idx['D'][n]==idx['H'][n]==idx['P'][n]==idx['G'][j]
        base=score(b,idx['D'][n])
        assert ss['factual'][ep][int(not binary)]==base
        n+=1
        add(q,'coverage',dict(rollouts=1,no_posts=int(not b)))
        for i,root in enumerate(b):
            hard,shared=v.edit(b,links,i,True)
            direct=b[:i]+b[i+1:]
            assert hard==[x for k,x in enumerate(b) if k!=i and k not in cut[i]]
            re,t0=v.replay46(r,task,i,False)
            rd,td=v.replay46(r,task,i,True)
            verify_repair(b,links,i,re,t0,False)
            verify_repair(b,links,i,rd,td,True)
            lost=set(td['removed'])-{i}
            assert t0['removed']==[i] and i in td['removed'] and lost<=cut[i]
            saved=cut[i]-lost
            w=root['wave']
            dist=lambda k:b[k]['wave']-w
            deep={k for k in cut[i] if dist(k)>1}
            shallow=cut[i]-deep
            assert not cut[i] or shallow
            depth=max(map(dist,cut[i]),default=0)
            extra=re!=rd
            assert not extra or cut[i]
            inserted=td['inserted']
            assert len(rd)-len(inserted)==len(hard)+len(saved)
            a=base-score(direct,idx['D'][n])
            h=base-score(hard,idx['H'][n])
            u=base-score(re,idx['P'][n])
            z=base-score(rd,idx['P'][tail]) if extra else u
            tail+=int(extra)
            n+=1
            assert {'F-CS':a,'S':h,'R0':u,'RD':z}[writer]==weights[ep,w,root['reader']]
            term=(z-u)-(h-a)
            joint=bool(cut[i]) and (re!=direct or rd!=hard)
            gate_change=gate(direct)!=gate(re) or gate(hard)!=gate(rd)
            assert not term or joint
            if not cut[i]:assert idx['D'][n-1]==idx['H'][n-1] and a==h
            for key,delta in zip(changes,(h-a,z-u,term),strict=True):
                if delta:changes[key].append((delta,q,ep))
            ev=dict(roots=1,hard_cascades=int(bool(cut[i])),repaired_cascades=int(extra),
                inserted=len(inserted),roots_with_insertion=int(bool(inserted)),
                roots_with_rescue=int(bool(saved)),saved_original_descendants=len(saved),
                joint=int(joint),joint_saved=int(joint and bool(saved)),
                any_gate_change=int(gate_change),joint_gate_change=int(joint and gate_change),
                gate_changed=int(term!=0 and gate_change),gate_unchanged=int(term!=0 and not gate_change),
                joint_insertion_asymmetry=int(joint and inserted!=t0['inserted']),
                hard_sign_flips=int(a*h<0),repaired_sign_flips=int(u*z<0),
                direct_score_changed=int(u!=a),recursive_score_changed=int(z!=h),
                next_wave_lost=len(shallow),deeper_lost=len(deep),rd_next_wave_lost=len(lost&shallow),
                rd_deeper_lost=len(lost&deep),saved_next_wave=len(saved&shallow),saved_deeper=len(saved&deep),
                r0_inserted=len(t0['inserted']),both_insert=int(bool(t0['inserted'] and inserted)),
                same_sign_delta=int((h-a)*(z-u)>0),opposite_sign_delta=int((h-a)*(z-u)<0),
                interaction_changed=int(term!=0),positive=int(term>0),negative=int(term<0),
                binary=int(bool(term and binary)),nonbinary=int(bool(term and not binary)),
                saved=int(bool(term and saved)),insertions_differ=int(bool(term and inserted!=t0['inserted'])),
                **compare(a,h,'S_minus_Card'),**compare(u,z,'RD_minus_R0'),
                **compare(a,u,'R0_minus_Card'),**compare(h,z,'RD_minus_S'),
                **compare(a,z,'RD_minus_Card'),**compare(h,u,'R0_minus_S'))
            counts.update(ev)
            for tag in ('all','deep' if deep else 'next_only' if shallow else 'no_descendant',
                        'rd_deep' if lost&deep else 'rd_next_only' if lost else 'rd_no_loss',
                        'root_wave_'+str(w),'hard_depth_'+str(depth),'binary' if binary else 'nonbinary'):
                add(q,tag,ev)
            for tag,ok in [('joint',joint),('rescue',saved),('deep_rescue',saved&deep),
                           ('joint_no_rescue',joint and not saved),('shared_parent',shared),
                           ('deep_joint',deep and joint),('both_insert',ev['both_insert'])]:
                if ok:add(q,tag,ev)
    assert tail==len(idx['P']) and n==len(idx['H'])==len(idx['D']) and len(idx['G'])==len(rows)
    sh=verified(J/f'audit50/shadow-wiki-{arm}-{step}.json',ref['shadow'])
    assert tab['union_sha256']==sh['union_sha256'] and len(tab['union_calls'])==sh['physical']
    assert {k:stats(vals) for k,vals in changes.items()}==sh['contrasts']
    for expected in (sh['counts'],ref['counts']):
        assert all(k in counts and counts[k]==value for k,value in expected.items())
    return counts


def arguments(argv):
    if len(argv)!=4 or argv[0] not in ARMS:
        raise ValueError("usage: paired_traces.py {RD,R0,S,F-CS} SHA-s1 SHA-s2 SHA-s3")
    pins=tuple(v.lower() for v in argv[1:])
    if len(set(pins))!=3 or not all(re.fullmatch('[0-9a-f]{64}',v) for v in pins):
        raise ValueError("three distinct decomp digests required, in seed order")
    return argv[0],pins


def main():
    if not __debug__:raise RuntimeError('assertions required')
    writer,pins=arguments(sys.argv[1:])
    assert not (D/f'paired-wiki-{writer}.json').exists()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
    assert Path.cwd().resolve()==ROOT
    refs,lock,tasks=preflight(writer,pins)
    spec=importlib.util.spec_from_file_location('v',ROOT/'train/verify_train.py')
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    assert v.BINARY46
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    tok=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    output=dict(script=sha(Path(__file__)),runtime=RT,paths=PATHS,shadow=SHADOW,decomposer=DECOMP,
                verifier=lock['train/verify_train.py'],generated_replies=0,held_questions=0,refs={},runs={})
    counts=defaultdict(lambda:defaultdict(Counter))
    unique=defaultdict(set)
    for seed,(arm,(ref,rec)) in enumerate(refs.items(),1):
        def add(q,tag,events):
            for key in (arm,'pooled'):
                counts[key][tag].update(events)
                for event,value in events.items():
                    if value:unique[key,tag,event].add(q)
        totals=Counter()
        for step,source in enumerate(ref['steps'],1):
            totals.update(batch(v,tasks,tok,arm,seed,step,source,rec,add))
        assert all(k in totals and totals[k]==val for k,val in ref['totals'].items())
        assert totals==counts[arm]['all']
        assert totals['roots']==sum(counts[arm][k]['roots'] for k in ('deep','next_only','no_descendant'))
        assert totals['interaction_changed']==totals['positive']+totals['negative']
        assert counts[arm]['coverage']['rollouts']==512
        assert len(unique[arm,'coverage','rollouts'])==128
        output['refs'][arm]=dict(decomp=pins[seed-1],receipt=ref['receipt'],
                              steps=[x['shadow'] for x in ref['steps']])
        print(arm,totals['roots'],totals['hard_cascades'],totals['joint'],flush=True)
    for key,table in counts.items():
        output['runs'][key]=dict(counts=table,distinct_questions={
            tag:{name:len(unique[key,tag,name]) for name in c} for tag,c in table.items()})
    raw=(json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    dest=D/f'paired-wiki-{writer}.json'
    with dest.open('xb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    print(sha(dest))


if __name__=='__main__':main()
