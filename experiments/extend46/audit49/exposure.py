"""Descriptive opportunities in fresh training, using train and development inputs only."""
from pathlib import Path
import hashlib,json,math,random,re,string
from collections import Counter,defaultdict
J=Path(__file__).resolve().parents[1]
W=Path("/dev/shm/arr_swarm_extend46/fit48")
assert __debug__ and J.name=='extend46'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s.lower().translate(str.maketrans("", "", string.punctuation))).split())
def by_reader(q):
    parts=[20261126,q['id'],16,'evidence']
    seed=int.from_bytes(hashlib.blake2s(json.dumps(parts,ensure_ascii=False,separators=(',',':')).encode(),
                                       digest_size=8).digest(),'big')>>1
    ids=list(range(len(q['evidence'])))
    random.Random(seed).shuffle(ids)
    holders=defaultdict(set)
    for i,j in enumerate(ids):
        holders[norm(q['evidence'][j].partition('\n')[0])].add(i%16)
    return holders

def ceiling(ds,split):
    assert split in ('train','dev')
    plan=W/ds/'plan/clean'
    source=plan if split=='train' else (J.parent/'clean_qa_20261221/plan/clean' if ds=='musique' else
            J.parent/'cross35/qa36/stratified'/ds/'plan/clean')
    name=split+'.inputs.jsonl'
    pin=read(plan/'split_audit.json')['files_sha256'][name]
    f=source/name
    assert sha(f)==pin
    rows=[json.loads(line) for line in f.read_bytes().splitlines()]
    assert all(set(q)=={'id','question','evidence'} for q in rows)
    assert len(rows)==len(set(q['id'] for q in rows))=={'train':128,'dev':50}[split]
    candidates=set()
    doc_counts=Counter()
    duplicates=across=0
    for q in rows:
        keys=by_reader(q)
        doc_counts[len(q['evidence'])]+=1
        duplicates+=len(keys)<len(q["evidence"])
        count=sum(len(s)>1 for s in keys.values())
        if count:
            candidates.add(q["id"])
            across+=count
    return dict(n=len(rows),inputs=pin,questions_with_repeated_title=duplicates,
                questions_with_shared_title=len(candidates),shared_title_groups=across,
                docs=dict(doc_counts)),candidates

def records(arm,i):
    loc=W/'wiki/results/clean_train'/(arm+'-s1')/('update_'+str(i))
    s=read(loc/'summary.json')
    assert s['arm']==arm and s['step']==i and s['seed_index']==1
    for f,h in s['files'].items():assert sha(loc/f)==h
    scores=read(loc/'scores.json')
    assert set(scores['scoring']['score_paths'])=={'trainer_forward48'}
    return s,read(loc/'rollout.json')['rows'],scores,read(loc/'advantages.json')['outputs']

def paired():
    a,rows,x,aa=records('R0',1)
    b,rr,y,bb=records('RD',1)
    assert a['before']==b['before'] and len(rows)==len(rr)==64
    assert x['factual']==y['factual'] and x['edits']==y['edits']
    for key in ('trainer_calls','microbatches','log_scores'):assert x['scoring'][key]==y['scoring'][key]
    assert [r['episode'] for r in rows]==[r['episode'] for r in rr]
    changed=set()
    c=Counter()
    for u,v in zip(aa,bb,strict=True):
        assert set(u)==set(v) and all(u[k]==v[k] for k in u if k!='advantage')
        c['calls']+=1
        if u['advantage']==v['advantage']:continue
        slot=u['episode'],u['wave'],u['reader']
        assert slot not in changed and u['reader'] is not None
        changed.add(slot)
        delta=v['advantage']-u['advantage']
        c['changed']+=1
        c['changed_gt_1em3']+=abs(delta)>1e-3
        c['sign_switches']+=u['advantage']*v['advantage']<0
        c['abs_delta']+=abs(delta)
    edits=x['edits']
    units={(e['episode'],e['wave'],e['reader']) for e in edits if e['correction'] is not None}
    assert changed<=units
    c.update(posts=len(edits),cascades=len(units),episodes=64,affected_episodes=len({t[0] for t in changed}),
             affected_questions=len({r['problem'] for r in rows if r['episode'] in {t[0] for t in changed}}))
    return dict(initial_weights_match=True,teacher_calls_and_logps_identical=True,
                same_after_update=a['after']==b['after'],counts=dict(c))

def tally(eligible):
    totals=Counter()
    changes=Counter()
    per_question=set()
    seen=set()
    origins=Counter()
    for i in range(1,9):
        s,rows,d,actions=records("R0",i)
        seen.update(r["problem"] for r in rows)
        t={r['episode']:r for r in rows}
        totals['rollouts']+=len(rows)
        for r in rows:
            changes.update(w['check'] for wave in r['waves'] for w in wave['readers'])
        for e in d['edits']:
            r=t[e['episode']]
            q=r['problem']
            board=r['waves'][-1]['board']
            f=e['trace']
            root=f['r0']['removed'][0]
            assert (e['wave'],e['reader'])==(board[root]['wave'],board[root]['reader'])
            a,b=set(f['cone']),set(f['rd']['removed'])
            assert {root}<=b<=a
            saved=a-b
            if saved:assert q in eligible
            assert (len(b)>1)==(e['correction'] is not None)
            proposals={(w['wave'],u['reader']):u for w in r['waves'] for u in w['readers']}
            for w,rid in f['rd']['inserted']:
                origin=proposals[(w,rid)]['check']
                origins[origin]+=1
                if origin=='duplicate_pair':assert q in eligible
            totals.update(roots=1,roots_with_shared_title=int(q in eligible),hard_cascades=int(len(a)>1),
                          hard_descendants=len(a)-1,rd_cascades=int(len(b)>1),rd_descendants=len(b)-1,
                          full_rescues=int(len(a)>1 and len(b)==1),partial_rescues=int(bool(saved) and len(b)>1),
                          saved_descendants=len(saved),r0_repaired=int(bool(f['r0']['inserted'])),
                          rd_repaired=int(bool(f['rd']['inserted'])),rd_insertions=len(f['rd']['inserted']),
                          rd_inserted_in_hard_cascade=int(bool(f['rd']['inserted']) and len(a)>1))
            if saved:per_question.add(q)
    assert len(seen)==128 and totals['roots']==changes['posted'] and sum(origins.values())==totals['rd_insertions']
    return dict(questions=len(seen),questions_saved=len(per_question),edits=dict(totals),checks=dict(changes),
                rd_insertions_by_source=dict(origins))

def main():
    assert sha(J/'fit48/locked.sha256')=='bde7b09f521c783ecdd450ede8f0cdde70005a5ec3511b92bd9fdf62abc46d7a'
    cap={}
    for ds in ('wiki','musique','hotpot'):
        cap[ds]={}
        for split in ('train','dev'):
            cap[ds][split],possible=ceiling(ds,split)
            if ds=='wiki' and split=='train':eligible=possible
    record=dict(script=sha(Path(__file__)),training_manifest=sha(J/'fit48/locked.sha256'),
        complete_receipt=sha(J/'fit48/verified/wiki/R0-s1.json'),
        rd_first=sha(W/'wiki/results/clean_train/RD-s1/update_1/summary.json'),
        ceilings=cap,wiki_R0_s1=tally(eligible),wiki_first_R0_RD=paired())
    dest=J/'audit49/exposure.json'
    buf=(json.dumps(record,sort_keys=True,indent=2)+'\n').encode()
    if dest.exists():assert buf==dest.read_bytes()
    else:
        with dest.open('xb') as f:f.write(buf)
    for ds,entries in cap.items():print(ds,[v['questions_with_shared_title'] for v in entries.values()])
    print(record['wiki_R0_s1'])
    print(record['wiki_first_R0_RD'])
    print('validated',sha(dest))

if __name__=='__main__':main()
