"""Second implementation. Verifier-side reconstruction; no gold or generated continuations."""
import json,os,sys
from pathlib import Path
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'audit53'))
from availability import sha,load,module,J

def visible(cards):
    return tuple((x['key'],x['value'],x['sentence']) for x in cards)
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    ref=D/'prompts-wiki-s123.json'
    old=load(ref)
    assert set(old['runs'])=={a+'-s'+s for a in ('F-CS','S','R0','RD') for s in '123'}
    assert sha(D/'prompts.py')==old['script'] and sha(Path('runtime.sha256'))==old['runtime']
    src=Path('plan/clean/train.inputs.jsonl')
    assert sha(src)==old['inputs']
    data={q['id']:q for q in map(json.loads,src.read_bytes().splitlines())}
    v=module('ver',Path('train/verify_train.py'))
    sets=defaultdict(lambda:defaultdict(set))
    distinct=Counter()
    complete=set()
    secondary=defaultdict(set)
    for name,expect in old['runs'].items():
        seed=name[-1]
        receipt=J/f'fit50/verified/wiki/{name}.json'
        assert sha(receipt)==expect['receipt']
        files=load(receipt)['files']
        c=Counter()
        for i in range(1,9):
            p=Path('results/clean_train')/name/f'update_{i}/rollout.json'
            assert sha(p)==files[p.as_posix()]
            for row in load(p)['rows']:
                q=data[row['problem']]
                hands=v.hands_for(q)
                original=row['waves'][-1]['board']
                for index,x in enumerate(original):
                    nxt=x['wave']+1
                    retained=False
                    mark=set()
                    def note(k):
                        c[k]+=1
                        mark.add(k)
                        for g in ('all',seed,name):sets[g][k].add(row['problem'])
                    note('roots')
                    new_candidates=[y for y in original if y['wave']==nxt]
                    if not new_candidates:continue
                    note('roots_with_next_post')
                    rd,proof=v.replay46(row,q,index,True)
                    before=[z for z in original if z['wave']<nxt]
                    after=[z for z in rd if z['wave']<nxt]
                    if len(proof['removed'])>1 and proof['inserted']:secondary['joint'].add(q['id'])
                    for y in new_candidates:
                        r=y['reader']
                        if r==x['reader']:continue
                        note('next_other')
                        def links(b):return tuple(v.triggers(b,nxt,r,hands[r],q['evidence']))
                        a,b=links(before),links(after)
                        prefix='linked' if x['value'] in a else 'other'
                        note(prefix)
                        if not (set(a)&set(b)):
                            assert y not in rd
                            note(prefix+'_removed')
                            if b:note('new_route')
                            continue
                        assert y in rd
                        if set(a)!=set(b):kind='new_trigger_set'
                        elif a!=b:kind='reordered'
                        elif visible(before)!=visible(after):kind='same_trigger_new_text'
                        else:kind='same_trigger_same_text'
                        note(prefix+'_'+kind)
                        retained|=kind!='same_trigger_same_text'
                    if retained:note('roots_with_changed_retained_prompt')
                    # Distinct structural interventions, not independent draws.
                    key=(q['id'],x['reader'],nxt,tuple((z['reader'],z['wave']) for z in before),
                         visible(before),visible(after),tuple((z["reader"],z["wave"]) for z in after),tuple((z['reader'],z in rd) for z in new_candidates))
                    if key not in complete:
                        complete.add(key)
                        distinct.update(mark)
        assert c==expect['counts'],name
        print(name,c['roots'],c['roots_with_changed_retained_prompt'])
    unique={g:{k:len(vs) for k,vs in z.items()} for g,z in sets.items()}
    assert unique==old['distinct']
    report=dict(scope='Verifier-only flat counts of distinct structures with at least one next-wave post. No statistical sample size.',
        reference=sha(ref),script=sha(Path(__file__)),verifier=sha(Path('train/verify_train.py')),
        counts_and_questions_reproduced=True,runs=len(old['runs']),unique_any=distinct,
        distinct_training_questions_joint=len(secondary['joint']))
    prev=J/'audit57/cross-wiki-s12.json'
    assert sha(prev)=='2b6c9067867e7a8ea95e952e138ad403c1ee01e7c697f23d377217428748158f'
    initial=load(prev)
    assert all(distinct[key]>=value for key,value in initial['unique_any'].items())
    assert report['distinct_training_questions_joint']>=initial['distinct_training_questions_joint']
    report['previous']=sha(prev)
    dest=D/'cross-wiki-s123.json'
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as f:f.write(raw)
    print(sha(dest),report['distinct_training_questions_joint'],dict(distinct))
if __name__=='__main__':main()
