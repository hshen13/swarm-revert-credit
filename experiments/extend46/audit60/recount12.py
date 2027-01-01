"""Independent, trainer-side recount of a fixed twelve-run snapshot. Aggregate output only."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json,os,sys,importlib.util
D=Path(__file__).resolve().parent
J=D.parent

def sha(f):return sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==Path('/dev/shm/arr_swarm_extend46/fit50/wiki')
    from swarm.ours_a21 import cone
    from swarm.learning46 import reconstruct,BINARY
    from swarm.ours_v4 import sentences,board_text
    from swarm.scoring import qa_normalize as normalize
    from swarm.tasks import TaskInput
    assert BINARY
    path=Path('train/verify_train.py')
    spec=importlib.util.spec_from_file_location('ver',path)
    v=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    tasks,_=v.sources()
    out=dict(scope='Training only, retrospective contrast. No labels enter generation and no replies are generated.',
             script=sha(Path(__file__)),runtime=sha(Path('runtime.sha256')),verifier=sha(path),sources={},runs={},distinct={})
    pooled=defaultdict(lambda:defaultdict(set))
    records=[]
    for tag in ('1-direct','1-readmit','2-direct','2-readmit','3-direct','3-readmit'):
        f=J/'audit55'/f'surface-wiki-s{tag}.json'
        data=read(f)
        assert data['runtime']==out['runtime'] and data['verifier']==out['verifier']
        assert data['script']==sha(J/'audit55/surface.py')
        out['sources'][tag]=sha(f)
        for name,base in data['runs'].items():
            receipt=J/f'fit50/verified/wiki/{name}.json'
            assert sha(receipt)==base['receipt']
            files=read(receipt)['files']
            counts=Counter()
            for i in range(1,9):
                roll=Path('results/clean_train')/name/f'update_{i}/rollout.json'
                assert sha(roll)==files[roll.as_posix()]
                for row in read(roll)['rows']:
                    key=row['problem']
                    entry,aliases=tasks[key]
                    gold={normalize(g) for g in aliases}
                    b=row['waves'][-1]['board']
                    assert b==row['waves'][-1]['board_before'] and row['waves'][-1]['answerer']
                    if len(aliases)==1 and gold<={'yes','no'}:continue
                    if any(normalize(c['value']) in gold for c in b):continue
                    def hits(text):
                        doc=normalize(text).split()
                        return {a for a in gold if any(doc[j:j+len(a.split())]==a.split() for j in range(len(doc)))}
                    def fields(board):
                        return {col:set().union(*(hits(z[col]) for z in board)) for col in ('key','value','sentence')}
                    def visible(board):return set().union(*fields(board).values())
                    visible_before=visible(b)
                    assert all(k in board_text(b,prime=True) for z in b for k in (z['key'],z['value'],z['sentence']))
                    correct=row['answer'] is not None and normalize(row['answer']) in gold
                    assert bool(row['em'])==correct
                    counts.update(rollouts=1,correct=int(correct),visible=bool(visible_before),visible_correct=bool(visible_before and correct))
                    q=TaskInput(key,'T1',entry['question'],tuple(entry['evidence']),())
                    numbered=[sentences(q,h) for h in q.policy_evidence_indices(16)]
                    writes={(w['wave'],u['reader']):u for w in row['waves'] for u in w['readers']}
                    for n,card in enumerate(b):
                        gone,_=cone(b,writes,n)
                        if len(gone)==1:continue
                        counts.update(cascades=1)
                        direct=[c for j,c in enumerate(b) if j!=n]
                        hard=[c for j,c in enumerate(b) if j not in gone]
                        rep,_=reconstruct(q,numbered,row,n,False)
                        rd,_=reconstruct(q,numbered,row,n,True)
                        for mode,first,last in (('hard',direct,hard),('repaired',rep,rd)):
                            if not visible(first) or visible(last):continue
                            counts[mode+'_last_span_lost']+=1
                            if not correct:continue
                            counts[mode+'_lost_correct']+=1
                            if hits(q.question):continue
                            counts[mode+'_lost_correct_absent_question']+=1
                            if mode=='repaired':continue
                            parsed=normalize(row['answer'])
                            which=tuple(k for k,g in fields(first).items() if parsed in g)
                            counts['exact_return_'+('_'.join(which) or 'absent')]+=1
                            for group in ['all','seed_'+tag[0],tag,name]:
                                pooled[group]['correct_no_question'].add(key)
                                if which:pooled[group]['exact_return'].add(key)
                                if 'sentence' in which:pooled[group]['in_sentence'].add(key)
                                if 'key' in which:pooled[group]['in_title'].add(key)
                                if 'value' in which:pooled[group]['in_value'].add(key)
            assert all(counts[k]==base['stats']['no_alias'][k] for k in ('rollouts','correct','visible','visible_correct','cascades',
                  'hard_last_span_lost','hard_lost_correct','hard_lost_correct_absent_question',
                  'repaired_last_span_lost','repaired_lost_correct','repaired_lost_correct_absent_question'))
            out['runs'][name]=dict(counts)
            print(name,counts['hard_lost_correct_absent_question'],{k:v for k,v in counts.items() if k.startswith('exact_return_')})
    for group,props in pooled.items():out['distinct'][group]={k:len(ids) for k,ids in props.items()}
    out['first_two']=len(pooled['seed_1']['correct_no_question']&pooled['seed_2']['correct_no_question'])
    out['all_three']=len(set.intersection(*(pooled['seed_'+s]['correct_no_question'] for s in '123')))
    prev=J/'audit57/recount-wiki-s12.json'
    assert sha(prev)=='717520c128ed104b84e6a3166bc77e2296456753fd99530ff6bf4050ca33519d'
    initial=read(prev)
    assert out['first_two']==initial['both_seeds']
    assert set(out['runs'])=={a+'-s'+s for a in ('F-CS','S','RD','R0') for s in '123'}
    for key in ('runs','sources','distinct'):
        for group,prior in initial[key].items():
            if group!='all':assert out[key][group]==prior
    out['previous']=sha(prev)
    dest=D/'recount-wiki-s123.json'
    raw=(json.dumps(out,sort_keys=True,indent=2)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as stream:stream.write(raw)
    print(sha(dest),out['distinct']['all'],out['first_two'],out['all_three'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main()
