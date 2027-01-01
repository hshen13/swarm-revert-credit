"""Count roots for which recursion changes more than one downstream wave.
Reconstruct from final training boards and original triggers, without labels or answers.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys,os,json
from paths import dependents,sha,read,D,J

def examine(seeds):
    assert __debug__ and seeds in ('12','3','123') and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    out=dict(scope='Hard deletion only, comparing board structure to one downstream wave. No scores, regenerated actions or test tasks.',
             script=sha(Path(__file__)),paths=sha(D/'paths.py'),refs={},runs={})
    unique=defaultdict(set)
    distinct=defaultdict(set)
    for seed in seeds:
        path=J/f'audit53/availability-wiki-s{seed}.json'
        a=read(path)
        assert a['runtime']==sha(Path('runtime.sha256')) and a['script']==sha(J/'audit53/availability.py')
        assert set(a['runs'])=={arm+'-s'+seed for arm in ('F-CS','S','R0','RD')}
        out['refs'][seed]=sha(path)
        first=None
        for name,info in a['runs'].items():
            receipt=J/f'fit50/verified/wiki/{name}.json'
            assert sha(receipt)==info['receipt']
            table=read(receipt)['files']
            agg=Counter()
            for n in range(1,9):
                p=Path('results/clean_train')/name/f'update_{n}/rollout.json'
                assert sha(p)==table[p.as_posix()]
                batch=Counter()
                for row in read(p)['rows']:
                    q=row['problem']
                    b=row['waves'][-1]['board']
                    lost=dependents(b,row['waves'])
                    for k,x in enumerate(b):
                        cut=lost[k]
                        immediate={j for j in cut if b[j]['wave']==x['wave']+1}
                        further=cut-immediate
                        assert (not cut or immediate) and all(b[j]['wave']>x['wave']+1 for j in further)
                        reverse={j for j in further if b[j]['reader']==x['reader']}
                        events=dict(roots=1,hard_cascades=int(bool(cut)),hard_lost=len(cut),
                            one_only=int(bool(immediate) and not further),
                            deep=int(bool(further)),immediate=len(immediate),further=len(further),
                            deep_self=int(bool(reverse)),deep_other=int(bool(further-reverse)),
                            many_direct=int(len(immediate)>1),third_wave_root=int(x['wave']==3))
                        for event,val in events.items():
                            if not val:continue
                            for label in (name,seed,'pooled'):
                                unique[label,event].add(q)
                                distinct[label,event].add((q,tuple((c['wave'],c['reader'],c['key'],c['value'],c['sentence']) for c in b),k,tuple(sorted(cut))))
                        batch.update(events)
                for key in ('roots','hard_cascades','hard_lost'):
                    assert batch[key]==info['steps'][n-1]['counts'][key]
                if n==1:
                    if first is None:first=batch
                    assert batch==first
                agg.update(batch)
            out['runs'][name]=dict(agg)
            print(name,agg['hard_cascades'],agg['deep'],agg['further'],agg['deep_other'])
    out['questions']={label:{k:len(unique[label,k]) for k in agg} for label in [*out['runs'],*seeds,'pooled']}
    out['board_root_cut']={label:{k:len(distinct[label,k]) for k in agg} for label in out['questions']}
    out['pooled']=sum((Counter(x) for x in out['runs'].values()),Counter())
    f=D/f'depth-wiki-s{seeds}.json'
    raw=(json.dumps(out,sort_keys=True,indent=2)+'\n').encode()
    if f.exists():assert f.read_bytes()==raw
    else:
        with f.open('xb') as w:w.write(raw)
    print(sha(f),out['pooled'],out['questions']['pooled'],out['board_root_cut']['pooled'])
if __name__=='__main__':examine(sys.argv[1])
