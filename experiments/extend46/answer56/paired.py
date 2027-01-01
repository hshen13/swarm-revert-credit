"""Blind paired QA. Use one common forced final readout for all estimates.
Keep native answers, actual call groups, and stopping decisions separately.
No labels, outcomes, training objectives, or scoring helpers are imported.
"""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"relay53"))
from engine53 import Grouped,digest,check,render
import live,static

RULES=("Card","EWR","Repair","R0","RD")
KEYS=("question","seed","rollout","wave","reader","draw")
END={"natural":5,"fixed":4}

def bind(api,view):
    check(type(view) is dict and set(view)=={'id','question','evidence'},'visible view only')
    uid,q,docs=(view[k] for k in ('id','question','evidence'))
    check(type(uid) is str and uid and ':' not in uid and not any(c.isspace() for c in uid),'episode identifier')
    check(type(docs) is list and docs and all(type(s) is str and s.strip() and uid not in s for s in [q,*docs]),
          'invalid documents, question or visible identifier')
    task=api.TaskInput(uid,'T1',q,tuple(docs),())
    check(not task.supporting and task.id==uid,'label in task')
    return SimpleNamespace(id=uid,policy_input=lambda:task)

def validate(plan,protocol):
    check(protocol in END and type(plan) is list and plan,'unknown readout or empty plan')
    seen=set()
    for visit in plan:
        check(type(visit) is dict and set(visit)==set(KEYS)|{'cluster'} and
              all(type(v) is int and v>=0 for v in visit.values()),'untrusted source schema')
        check(all(visit[k]==plan[0][k] for k in ('question','seed','rollout','cluster')),'multiple boards in a block')
        pos=visit['wave'],visit['reader']
        check(visit['draw']==0 and 0<pos[0]<END[protocol] and pos[1]<16 and pos not in seen,
              'unsupported draw, out-of-range or duplicate position')
        seen.add(pos)

def final(row):
    w=row['waves'][-1]
    check(row['em'] is row['f1'] is None and w['answerer'] and w['board_before']==w['board'],
          'expected blind answer on an unmodified final board')
    return w['board']

def cycle(api,runner,item,plan,protocol):
    validate(plan,protocol)
    ordinal=plan[0]['rollout']
    offsets=[]
    def part(name,fn):
        start=len(runner.groups)
        result=fn()
        groups=runner.groups[start:]
        check(groups,'branch consumed no requests')
        offsets.append(dict(branch=name,start=start,end=len(runner.groups),calls=sum(map(len,groups))))
        return result
    factual=part('factual',lambda:live.factual(api,runner,item,ordinal,protocol))
    repeat=part('repeat',lambda:live.factual(api,runner,item,ordinal,protocol))
    check(factual['episode']==repeat['episode'] and factual['problem']==repeat['problem']==item.id,'unpaired episodes')
    intact=digest(factual)
    def request(board):
        return api.answer_request(item.policy_input(),factual['episode'],END[protocol],board,True,
                                  api.VALUE_PROMPTS,prime=True)
    def probe(board,label):
        q=request(board)
        check(not q.adapter,'adapted answerer')
        reply,=part(label,lambda:runner.generate([q]))
        check(reply['input_hash']==digest(render(runner.tokenizer,q)) and not reply['adapter'],'readout identity')
        return dict(request=digest(asdict(q)),input=reply['input_hash'],request_id=reply['request_id'],
                    answer=api.check_answer(reply['text']),cut=reply['finish']=='length')
    fboard=final(factual)
    fprobe=probe(fboard,'read:factual')
    rprobe=probe(final(repeat),'read:repeat')
    records=[]
    proof=[]
    for pos in plan:
        w,j=pos['wave'],pos['reader']
        prefix=f'{w}/{j}/'
        called=[a for h in factual['waves'] if h['wave']==w for a in h['readers'] if a['reader']==j]
        emitted=[c for c in fboard if (c['wave'],c['reader'])==(w,j)]
        check(len(called)<=1 and len(emitted)==int(bool(called and called[0]['posted'])),'post inventory')
        state='posted' if emitted else 'unposted' if called else 'uncalled'
        boards={'factual':fboard,'repeat':final(repeat)}
        probes={'factual':fprobe,'repeat':rprobe}
        original={'factual':factual,'repeat':repeat}
        category='no_root'
        if state=='posted':
            pair=('sham','actual')
            if int(digest([item.id,ordinal,w,j])[:2],16)%2:pair=pair[::-1]
            for k in pair:
                start=len(runner.groups)
                r=part(prefix+k,lambda:live.resume(api,runner,item,factual,w,j,protocol,suppress=k=='actual'))
                check(r['episode']==factual['episode'] and digest(factual)==intact,'source mutated')
                check(all(int(call['action'].split(':')[1])>w for g in runner.groups[start:] for call in g),
                      'prefix was regenerated or charged twice')
                boards[k]=final(r)
                original[k]=r
            for k in pair:probes[k]=probe(boards[k],prefix+'read:'+k)
            edits=static.edits(api,item,factual,w,j)
            check(set(edits)==set(RULES) and digest(factual)==intact,'incomplete static boards')
            category=static.structure(factual,w,j,edits)
            check(category in ('exclusive','shared','timely','late','self_only','other'),'invalid structure')
            # Collapse identical static requests only. Preserve sham and repeat noise.
            unique={fprobe['request']:fprobe}
            for k in RULES:
                boards[k]=edits[k]
                key=digest(asdict(request(boards[k])))
                if key not in unique:unique[key]=probe(boards[k],prefix+'read:'+k)
                probes[k]=unique[key]
                check(probes[k]['request']==key,'unequal static request')
        records.append(dict(**{k:pos[k] for k in KEYS},protocol=protocol,status=state,structure=category,
                            boards=boards,answers={b:x['answer'] for b,x in probes.items()}))
        proof.append(dict(probes=probes,native={k:dict(sha256=digest(v),answer=v['answer'],
                     wave=v['waves'][-1]['wave'],cut=v['waves'][-1]['answerer']['finish']=='length')
                     for k,v in original.items()}))
    return records,dict(offsets=offsets,rows=proof)

def block(api,tokenizer,stops,mode,caps,view,plan,protocol,*,commitment,engine=None,saved=None,seal=None):
    """Produce or fully replay one preassigned board. Supply external seal on replay.
    Inputs and records remain inside a private execution / scoring workflow.
    """
    validate(plan,protocol)
    check(mode in ('reader','base') and static.RULES==RULES,'only frozen answerers supported')
    meta=dict(schema=1,mode=mode,protocol=protocol,caps=list(caps),stops=list(stops),
              plan=digest(plan),view=digest(view),read_wave=END[protocol])
    check(digest(meta)==commitment,'wrong source commitment')
    if saved is None:
        check(seal is None and engine is not None,'live collection requires engine')
    else:
        check(engine is None and digest(saved)==seal and saved['meta']==meta,'wrong or missing archive seal')
    runner=Grouped(tokenizer,stops,mode,engine=engine,caps=caps,saved=saved['calls'] if saved is not None else None)
    records,proof=cycle(api,runner,bind(api,view),plan,protocol)
    archive=runner.finish()
    check(sum(z['calls'] for z in proof['offsets'])==archive['stats']['calls'] and
          not archive['stats']['roles']['answerer']['adapted_calls'],'unaccounted call or adapter on answerer')
    blob=dict(meta=meta,records_sha256=digest(records),calls=archive,proof=proof)
    check(saved is None or (digest(blob)==seal and saved==blob),'replay changed')
    return records,blob
