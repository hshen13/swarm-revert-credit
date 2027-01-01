"""CPU-only census of training opportunities. No readout or scoring.
Run in frozen fit50/musique with empty CUDA_VISIBLE_DEVICES, Python -B.
Only anonymous aggregate frequencies and fractions leave the training worker.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from hashlib import sha256
from math import comb,prod
from pathlib import Path
import importlib.util,json,os

J=Path('/workspace/arr_swarm/rounds/extend46')
PINS=['72a8297e5cb1cad943ae3e99d0246e2dfe1842003e098e9e1fcaa83fa877b7b1',
      'a2e077eabbd1112e27a7e9dfd16f051e814c9c1a9a87ac54e60d4bd81fe9790c']
MODES=('hard','rd')


def load(name,pin):
    p=J/name
    assert p.resolve()==p and sha256(p.read_bytes()).hexdigest()==pin
    spec=importlib.util.spec_from_file_location(p.stem,p)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def by_question(posts,deep):
    """One arm. For posted-only, first weight questions, then supported seeds,
    supported replicates, and posts per replicate equally."""
    counts=Counter(k[:3] for k in posts)
    reps=Counter(k[:2] for k in counts)
    seeds=Counter(k[0] for k in reps)
    mass=lambda k:F(1,len(seeds)*seeds[k[0]]*reps[k[:2]]*counts[k[:3]])
    assert deep<=posts and sum(map(mass,posts))==1
    ratio=sum(map(mass,deep),F(0))
    return dict(posted_questions=len(seeds),posted_question_seeds=len(reps),posted_rollouts=len(counts),
                posts=len(posts),deep=len(deep),deep_questions=len({k[0] for k in deep}),
                posted_nested_mass=str(ratio))


def summarize(members):
    result={}
    for mode in MODES:
        posts,deep=Counter(),Counter()
        per_arm={}
        for arm,obj in members.items():
            per_arm[arm]=by_question(obj['posts'],obj[mode])
            posts.update(z[0] for z in obj['posts'])
            deep.update(obj[mode])
        cells=Counter()
        qs=Counter()
        for slot,n in deep.items():
            cells[slot[:-1]]+=1
            qs[slot[0]]+=n
        assert all(1<=v<=16 for v in cells.values()) and all(1<=v<=4 for v in deep.values())
        per_q=sum((F(qs[q],k) for q,k in posts.items()),F(0))/len(posts)
        result[mode]=dict(per_arm=per_arm,posts=posts.total(),posted_questions=len(posts),
                          deep=deep.total(),deep_questions=len(qs),pooled_by_question=str(per_q),
                          distinct_positions=len(deep),position_multiplicity=dict(Counter(deep.values())),
                          frame_multiplicity=dict(Counter(cells.values())),
                          ideal_hit=[float(1-prod(F(comb(16-c,m),comb(16,m)) for c in cells.values()))
                                     for m in range(1,17)])
    return result


def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    d=load('audit63/depth63.py','60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955')
    a=load('audit62/credit_signal.py',d.SIGNAL)
    g=a.setup()
    v,tasks,fixed=g.validate_runtime()
    assert len(tasks)==128 and not v.BINARY46
    all_seeds={arm:defaultdict(set) for arm in d.ARMS}
    out=dict(training_only=True,scope='Full natural training census. Exposure only. No new answers.',
             source=g.sha(Path(__file__).resolve()),runtime=g.RUNTIME,depth_pins=PINS,seeds=[],terminal_wave={})
    for seed,pin in enumerate(PINS,1):
        members={arm:defaultdict(set) for arm in d.ARMS}
        heads=[arm+f'-s{seed}' for arm in d.ARMS]
        prior=g.read(J/'audit63'/('depth-musique-'+'+'.join(heads)+'.json'),pin)
        assert prior['heads']==heads and prior['training_only'] and prior['runtime']==g.RUNTIME
        for arm,head in zip(d.ARMS,heads,strict=True):
            proof,receipt,updates=g.prove(arm,seed)
            ref=prior['runs'][head]
            assert ref['receipt']==receipt
            stats=members[arm]
            terminal=Counter()
            for step,(update,locked) in enumerate(zip(updates,ref['steps'],strict=True),1):
                assert step==update['step']==locked['step']
                filename=f'results/clean_train/{head}/update_{step}/rollout.json'
                rows=g.read(g.W/filename,proof['files'][filename])['rows']
                keys=list(tasks)[16*(step-1):16*step]
                cnt=Counter()
                for row,(q,j) in zip(rows,((q,j) for q in keys for j in range(4)),strict=True):
                    assert (row['problem'],row['replicate'])==(q,j) and row['width']==16
                    # The terminal answerer record has no reader slots, even on early stop.
                    waves=row['waves']
                    assert 2<=len(waves)<=5 and not waves[-1]['readers'] and waves[-1]['answerer']
                    assert all(w['wave']==i and w['readers'] for i,w in enumerate(waves[:-1],1))
                    terminal[len(waves)]+=1
                    board=row['waves'][-1]['board']
                    for i,card in enumerate(board):
                        wave,reader=d.slot(card)
                        assert 1<=wave<len(waves) and 0<=reader<16
                        slot=(q,seed,j,wave,reader)
                        assert slot not in stats['posts']
                        stats['posts'].add(slot)
                        cnt['roots']+=1
                        # Deep deletion requires at least one later original beyond the next wave.
                        if board[-1]['wave']<=wave+1:continue
                        losses=[]
                        for mode in MODES:
                            one,full=[d.replay(v,row,tasks[q][0],i,mode=='rd',depth) for depth in (1,None)]
                            state,lost,c=d.structure(board,i,one,full)
                            losses.append(lost)
                            if state=='deep':
                                stats[mode].add(slot)
                                cnt[mode+'_deep']+=1
                        assert losses[1]<=losses[0]
                assert locked==dict(step=step,roots=cnt['roots'],hard_deep=cnt['hard_deep'],rd_deep=cnt['rd_deep'])
            assert terminal.total()==512
            out["terminal_wave"][head]=dict(terminal)
            assert stats['rd']<=stats['hard']<=stats['posts']
            for what in ('posts',*MODES):
                assert not all_seeds[arm][what].intersection(stats[what])
                all_seeds[arm][what].update(stats[what])
        out['seeds'].append(summarize(members))
    out['pooled']=summarize(all_seeds)
    return out


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
