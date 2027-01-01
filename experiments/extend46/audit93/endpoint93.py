"""Endpoint certificate using stored training calls only, without replaying the proposed rule."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from math import exp,fsum
from functools import lru_cache
import importlib.util,os,json,sys
J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46')
SCAN='3dcb385ad61edf4b547caa2a26317b6a6edffa8984c31aeee885ee403de14ecb'
PINS={'wiki':'b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6',
      'musique':'8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'}
def raw(path,pin):
    assert path.resolve()==path
    b=path.read_bytes()
    assert sha256(b).hexdigest()==pin
    return json.loads(b)
def contains(sentence,phrase):
    s=sentence.split();p=phrase.split()
    return bool(p) and any(s[i:i+len(p)]==p for i in range(len(s)-len(p)+1))
def certificate(lost,first,witness):
    if not lost:return 'same'
    assert first
    if not first&witness:return 'root'
    if lost<=witness:return 'full'
    return 'interior'
def main(ds):
    assert __debug__ and ds in PINS and os.environ['CUDA_VISIBLE_DEVICES']==''
    W=R/'fit50'/ds
    assert W==Path.cwd() and sha256((W/'runtime.sha256').read_bytes()).hexdigest()==PINS[ds]
    spec=importlib.util.spec_from_file_location('checker',W/'train/verify_train.py')
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    tasks,_=v.sources()
    assert len(tasks)==128 and v.BINARY46==(ds=='wiki')
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    pc=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    scan=raw(R/'storage93.wCzrMs/files93.json',SCAN)['runs']
    nrm=lru_cache(maxsize=8192)(v.norm)
    tally=defaultdict(Counter);qcount=defaultdict(set);arms=defaultdict(Counter)
    for seed in range(1,4 if ds=='wiki' else 6):
        for arm in ('S','RD','F-CS','R0'):
            run=arm+'-s'+str(seed)
            receipt=raw(J/f'fit50/verified/{ds}/{run}.json',scan[ds+'/'+run]['receipt'])
            assert receipt['run']==run and receipt['runtime']==PINS[ds]
            for step in range(1,9):
                assert not (J/'STOP').exists()
                def get(name):
                    p=f'results/clean_train/{run}/update_{step}/{name}.json'
                    return raw(W/p,receipt['files'][p])
                rows=get('rollout')['rows'];scores=get('scores')
                assert len(rows)==64
                index=scores['scoring']['union_index']
                calls=scores['scoring']['union_calls']
                n=0;tail=len(index['D'])
                for j,row in enumerate(rows):
                    key=row['problem'];q,gold=tasks[key]
                    groups=pc.aliases(gold)
                    yn=ds=='wiki' and len(gold)==1 and nrm(gold[0]) in ('yes','no')
                    def score(board,ks):
                        have={nrm(x['value']) for x in board}
                        return sum(exp(fsum(calls[k]['tokens'])) for names,k in zip(groups,ks,strict=True)
                                   if yn or any(nrm(s) in have for s in names))
                    seq=[tuple(pc.tokenizer.encode('ANSWER: '+a[0],add_special_tokens=False)) for a in groups]
                    overlap=any(len(a)<len(b) and a==b[:len(a)] for a in seq for b in seq)
                    b=row['waves'][-1]['board']
                    pos=lambda c:(c['wave'],c['reader'])
                    src={pos(c):c for c in b}
                    assert len(src)==len(b)
                    links={(t['wave'],x['reader']):x['triggers'] for t in row['waves'] for x in t['readers']}
                    witness={p for p,c in src.items() if any(contains(nrm(c['sentence']),nrm(value)) for value in links[p])}
                    fact=score(b,index['G'][j])
                    assert fact==scores['factual'][row['episode']][int(not yn)]
                    n+=1
                    for i,root in enumerate(b):
                        direct=b[:i]+b[i+1:];hard=v.edit(b,links,i,True)[0]
                        r0=v.replay46(row,q,i,False)[0];rd=v.replay46(row,q,i,True)[0]
                        for tag,short,full,idx0,idx1 in [
                            ('fixed',direct,hard,index['D'][n],index['H'][n]),
                            ('recheck',r0,rd,index['P'][n],index['P'][tail if rd!=r0 else n])]:
                            lost=src.keys()-{pos(x) for x in full}-{pos(root)}
                            first={p for p in lost if p[0]==root['wave']+1}
                            state=certificate(lost,first,witness)
                            assert (short==full)==(state=='same')
                            z0=fact-score(short,idx0);z1=fact-score(full,idx1)
                            signal=z0!=z1
                            assert lost or not signal
                            certain=state=='root' and signal
                            deep=bool(lost-first)
                            c=Counter(roots=1,lost=len(lost),affected=int(bool(lost)),deep=int(deep),
                                      original_signal=int(signal),definite=int(certain),clean_definite=int(certain and not overlap),
                                      large_definite=int(certain and abs(z0-z1)>.001),flip_definite=int(certain and z0*z1<0),
                                      above_depth=int(certain and not deep),one_wave_clean=int(certain and not deep and not overlap))
                            c[state]+=1
                            arms[run+'/'+tag].update(c)
                            for scope in ['all']+(['collapse'] if step>1 or arm=='F-CS' else [])+(['binary' if yn else 'other'] if ds=='wiki' else []):
                                k=scope+'/'+tag;tally[k].update(c)
                                for name in ['definite','deep','above_depth','one_wave_clean','large_definite']:
                                    if c[name]:qcount[k,name].add(key)
                        n+=1;tail+=int(rd!=r0)
                assert n==len(index['H'])==len(index['D']) and tail==len(index['P'])
        print('completed seed',seed,file=sys.stderr,flush=True)
    table={k:dict(counts=t,questions={n:len(qcount[k,n]) for n in ('definite','deep','above_depth','one_wave_clean','large_definite')})
           for k,t in tally.items()}
    return dict(dataset=ds,table=table,heads=arms,scan=SCAN,runtime=PINS[ds],training_only=True,
                script=sha256(Path(__file__).read_bytes()).hexdigest())
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),sort_keys=True))
