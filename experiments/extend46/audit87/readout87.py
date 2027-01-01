"""Exact equal-input readout, no padding and no partial cards, on capped native boards.
Work at k<=8 to keep full enumeration bounded. No decoding and no answers as input.
Only the generated requests may reach the fixed answerer. Keep the proof private.
"""
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cap87 as c
from cap87 import require,digest

def pin():
    return digest([sha256(Path(__file__).read_bytes()).hexdigest(),c.source()])

def panel(view,protocol,ordinal,k,arms,mode,caps,stops,answerer):
    require(type(k) is int and 0<=k<=8,'enumeration limit')
    require(type(arms) is dict and len(arms)>=2 and all(type(x) is str and x for x in arms),'registered arms')
    require(type(answerer) is str and len(answerer)==64 and all(x in '0123456789abcdef' for x in answerer),
            'answerer commitment')
    plans={a:c.commitment(view,protocol,ordinal,k,mode,caps,stops,h) for a,h in arms.items()}
    require(len(set(plans.values()))==len(plans),'repeated policy receipt')
    return digest(dict(version=pin(),plans=plans,answerer=answerer,method='full-chat-length-then-count-earliest',wave=5))

def pack(api,tok,visible,ordinal,caps,boards,k):
    """Enumerate all chronological whole-card subsequences, including the empty view."""
    task=c.paired.bind(api,visible).policy_input()
    episode=f'I8:A1:16:{task.id}:{ordinal}'
    require(type(k) is int and 0<=k<=8 and len(boards)>=2,'bad roster or bound')
    def build(cards,idx):
        q=api.answer_request(task,episode,5,[cards[i] for i in idx],True,api.VALUE_PROMPTS,prime=True)
        role=c.engine53.check_request(q,'base',dict(zip(('reader','answerer'),caps,strict=True)))
        require(role=='answerer' and not q.adapter,'must use common frozen answerer')
        return q,c.engine53.render(tok,q)
    feasible={};base=None
    for arm,cards in boards.items():
        require(type(cards) is list and len(cards)<=k,'uncapped source')
        choices={}
        for n in range(len(cards)+1):
            for ids in combinations(range(len(cards)),n):
                q,tokens=build(cards,ids)
                if n==0:
                    if base is None:base=tokens
                    require(tokens==base,'empty view tokenizer drift')
                choices.setdefault((len(tokens),n),ids)
        feasible[arm]=choices
    common=set.intersection(*(set(x) for x in feasible.values()))
    require((len(base),0) in common,'no common empty view')
    # Prefer any feasible nonempty selection, then the longest common input and the most cards.
    target=max((pair for pair in common if pair[1]>0),default=(len(base),0))
    requests={};audit={};seed=None
    for arm,cards in boards.items():
        ids=feasible[arm][target]
        q,tokens=build(cards,ids)
        if seed is None:seed=q.seed
        require((len(tokens),len(ids))==target and q.seed==seed,'mismatched input or seed')
        requests[arm]=q
        audit[arm]=dict(available=len(cards),selected=list(ids),candidates=2**len(cards),
            combinations=len(feasible[arm]),board=digest(cards),request=digest(asdict(q)),input=digest(tokens))
    return requests,dict(prompt_tokens=target[0],cards=target[1],empty=target[1]==0,
        full_roster_empty=all(not b for b in boards.values()),some_empty=any(not b for b in boards.values()),
        common_nonempty=len(common)-1,answer_cap=caps[-1],seed=seed,per_arm=audit)

def prepare(api,check_card,tok,stops,view,protocol,ordinal,k,arms,mode,caps,answerer,
            approved,records,seals):
    """Require external seals and full per-source replay before constructing requests."""
    p=panel(view,protocol,ordinal,k,arms,mode,caps,stops,answerer)
    require(p==approved and set(arms)==set(records)==set(seals),'incomplete assignments or changed plan')
    boards={}
    for name,h in arms.items():
        plan=c.commitment(view,protocol,ordinal,k,mode,caps,stops,h)
        record=c.run(api,check_card,tok,stops,view,protocol,ordinal,k,mode,caps,h,plan,
                     record=records[name],seal=seals[name])
        boards[name]=record['row']['waves'][-1]['board']
    queries,details=pack(api,tok,view,ordinal,caps,boards,k)
    return queries,dict(plan=p,parents=dict(seals),audit=details)
