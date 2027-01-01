"""Run the actual episode controller through the second dispatch on archived training replies.
Only first-wave responses are fixed. Never generate new completions or score answers.
"""
from pathlib import Path
from collections import Counter,defaultdict
import os,json,sys
from exposure import sha,read,W,J
from swarm.ours_a13_relay import episode
from swarm.tasks import Problem
from swarm.runtime import prompt_ids,snapshot
from transformers import AutoTokenizer
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
D=Path(__file__).resolve().parent

def replay(item,r,first,blocked):
    # A rejected first-wave post cannot change other simultaneous first-wave proposals.
    source=episode(item,16,label=r['cell'],replay=True,train_answerer=True,ordinal=r["replicate"],triggered_relay=True,score_outcome=False,
                   answerer_samples=1)
    try:
        batch=next(source)
        assert len(batch)==16 and all(q.episode==r['episode'] and q.action==w['call']['action']
                                       for q,w in zip(batch,first,strict=True))
        updates=[dict(w['call'],text='NONE') if w['reader']==blocked else w['call'] for w in first]
        qs=source.send(updates)
        if qs[0].action=='wave:2:answerer':
            assert len(qs)==1
            return {}
        assert all(q.action.startswith("wave:2:reader:") for q in qs)
        return {int(q.action.split(':')[-1]):q for q in qs}
    finally:source.close()

def audit(ds,head):
    assert ds in ('wiki','musique','hotpot') and head.split('-')[0] in ('R0','RD')
    root=W/ds
    assert Path.cwd()==root
    previous=D/f"{ds}-{head}.json"
    checked=read(previous)
    manifest=J/'fit48/verified'/ds/(head+'.json')
    assert sha(manifest)==checked['receipt']
    gate=read(manifest)
    assert all(sha(root/f)==h for f,h in gate['files'].items())
    assert gate['runtime']==sha(root/'runtime.sha256')
    f=root/'plan/clean/train.inputs.jsonl'
    assert sha(f)==read(root/'plan/clean/split_audit.json')['files_sha256'][f.name]
    data={}
    for q in map(json.loads,f.read_bytes().splitlines()):
        assert set(q)=={"id","question","evidence"}
        data[q["id"]]=Problem(q["id"],"T1","train",q["question"],(),tuple(q["evidence"]))
    assert len(data)==128
    tokenizer=AutoTokenizer.from_pretrained(snapshot('qwen35_9b'),local_files_only=True)
    def ids(q):return list(prompt_ids(tokenizer,q.text,q.thinking,system=q.system))
    count=Counter()
    events=defaultdict(set)
    for i in range(1,9):
        u=root/'results/clean_train'/head/f'update_{i}'
        e=read(u/'scores.json')['edits']
        edits={(a['episode'],a['wave'],a['reader']):a for a in e}
        for r in read(u/'rollout.json')['rows']:
            assert r['cell']==f'C:train:{i}'
            item=data[r['problem']]
            first=r['waves'][0]['readers']
            second={w['reader']:w for w in r['waves'][1]['readers']}
            initial=replay(item,r,first,None)
            assert set(initial)==set(second)
            original={j:ids(q) for j,q in initial.items()}
            assert all(seq==second[j]['call']['prompt_ids'] for j,seq in original.items())
            count['trajectories']+=1
            count['factual_reader_prompts']+=len(initial)
            for a in first:
                if not a['posted']:continue
                k=a['reader']
                later=replay(item,r,first,k)
                patch=edits[(r['episode'],1,k)]['trace']['rd']['inserted']
                same_wave=[rid for w,rid in patch if w==1]
                assert len(same_wave)<=1
                count['cuts']+=1
                count['original_slots']+=len(initial)
                count['with_simultaneous_replacement']+=bool(same_wave)
                new=later.keys()-initial.keys()
                lost=initial.keys()-later.keys()
                both=initial.keys()&later.keys()
                count['gained_slots']+=len(new)
                count['lost_slots']+=len(lost)
                count['retained_slots']+=len(both)
                if new:
                    assert same_wave and new=={k} and first[same_wave[0]]['check']=='duplicate_pair'
                    events['newly_called_original_writer'].add(item.id)
                    count['newly_called_original_writer']+=1
                if lost and new:count['both_gains_and_losses']+=1
                if not later and initial:count['skips_second_readers']+=1
                for j in both:
                    assert initial[j].seed==later[j].seed
                    stable=ids(later[j])==original[j]
                    count['identical_tokens' if stable else 'changed_tokens']+=1
                    if second[j]['posted']:
                        count['retained_posted']+=1
                        if not stable:count['retained_posted_changed_tokens']+=1
                    if not stable:events['new_prompt'].add(item.id)
    old=checked['totals']
    assert count['gained_slots']==old.get('immediate_new',0)
    assert count['lost_slots']==old.get('immediate_lost',0)
    assert count['cuts']==checked['by_root_wave']['1']['deletions']
    assert count['original_slots']==count['lost_slots']+count['retained_slots']
    assert count['retained_slots']==count['changed_tokens']+count['identical_tokens']
    result=dict(dataset=ds,run=head,source=sha(previous),script=sha(Path(__file__)),receipts_sha256=sha(manifest),
            questions={k:len(v) for k,v in events.items()},counts=count,
            scope='Actual second dispatch, no new completions. Source proposals held fixed. Slots repeated across deletions.')
    dest=D/f'{ds}-{head}-wave2.json'
    buf=(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==buf
    else:
        with dest.open('xb') as out:out.write(buf)
    print(sha(dest),count,result['questions'])

if __name__=='__main__':audit(*sys.argv[1:])
