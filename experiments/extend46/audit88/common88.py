"""Fresh frozen readout of a complete sealed search panel, unscored.
Nothing in this module opens reference answers. The archive and stop states
are private. The outer runner is responsible for model and input eligibility,
persistence of failures, timing, and the independent sealing of each receipt.
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
HERE=Path(__file__).resolve()
J=HERE.parents[1]
PINS={'audit87/cap87.py':'b9eaa98e6fa82e995770773e158d0e3c3c11c14345cfbabab2bba8a9a5b3ec12',
      'audit87/readout87.py':'c5e77fccbccd84aa4cebac686347af9af57d28a1d221a843c1e800cf4288f681'}
def sources():
    for n,pin in PINS.items():
        p=J/n
        if not __debug__ or p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=pin:
            raise RuntimeError('unverified capacity dependency')
sources()
sys.path.insert(0,str(J/'audit87'))
import readout87 as ro
from cap87 import require,digest,Grouped,engine53
c=ro.c
KINDS=('full','prefix','exact','empty','repeat')

def source():
    sources()
    require(Path(ro.__file__).resolve()==J/'audit87/readout87.py' and
            Path(c.__file__).resolve()==J/'audit87/cap87.py','wrong implementation')
    return digest([sha256(HERE.read_bytes()).hexdigest(),ro.pin()])

def design(view,protocol,ordinal,k,arms,mode,caps,stops,answerer):
    """Determine order before observing any proposal, success, cost or model output."""
    panel=ro.panel(view,protocol,ordinal,k,arms,mode,caps,stops,answerer)
    order=sorted(([a,v] for a in arms for v in KINDS),
                 key=lambda t:(digest([panel,t]),t))
    return dict(source=source(),panel=panel,order=order,calls=len(order),
                cap_sum=caps[1]*len(order),readout_wave=5)

def prompts(api,tok,view,ordinal,caps,records,exact,details):
    task=c.paired.bind(api,view).policy_input()
    final={a:z['row']['waves'][-1]['board'] for a,z in records.items()}
    m=min(map(len,final.values()))
    queries={}
    for a,b in final.items():
        row=records[a]['row']
        table={'full':list(range(len(b))),'prefix':list(range(m)),
               'exact':details['audit']['per_arm'][a]['selected'],'empty':[]}
        table['repeat']=table['full']
        queries[a]={}
        for kind,indices in table.items():
            cards=[b[i] for i in indices]
            q=api.answer_request(task,row['episode'],5,cards,True,api.VALUE_PROMPTS,prime=True)
            require(engine53.check_request(q,'base',dict(zip(('reader','answerer'),caps,strict=True)))=='answerer'
                and q.action=='wave:5:answerer' and q.seed==details['audit']['seed'] and q.adapter is False,
                'unexpected readout protocol')
            if kind=='exact':require(q==exact[a],'selected card reconstruction changed')
            queries[a][kind]=q
    return queries

def charge(call):
    counts=engine53.counter()
    engine53.account(counts,call)
    return counts

def contrast(left,right):
    same=left['input']==right['input']
    return dict(same_input=same,same_request=left['request']==right['request'],
        same_length=left['tokens']==right['tokens'],
        different_generation=left['output']!=right['output'],
        parsed=int(left['answer'] is not None)+int(right['answer'] is not None),
        different_answer=left['answer']!=right['answer'])

def run(api,check_card,tok,stops,view,protocol,ordinal,k,arms,mode,caps,answerer,
        approved,records,seals,*,engine=None,attest=None,saved=None,seal=None):
    """Run or verify every readout. Repeated requests are separately generated and billed.
    In live operation attest(engine) must independently bind the loaded base and stack.
    A private scripted test supplies its own fixture identity, never a real authorization.
    """
    plan=design(view,protocol,ordinal,k,arms,mode,caps,stops,answerer)
    require(approved==digest(plan),'unapproved panel')
    capture=engine is not None
    require((capture and callable(attest) and saved is seal is None) or
            (not capture and attest is None and type(saved) is dict and digest(saved)==seal
             and saved.get('plan')==approved and saved.get('parents')==seals),'unsealed or mixed inputs')
    exact,proof=ro.prepare(api,check_card,tok,stops,view,protocol,ordinal,k,arms,mode,caps,answerer,
                           plan['panel'],records,seals)
    requests=prompts(api,tok,view,ordinal,caps,records,exact,proof)
    def verify():
        if capture:require(attest(engine)==answerer,'wrong frozen answerer')
    verify()
    runner=Grouped(tok,stops,'base',caps=caps,engine=engine,saved=None if capture else saved['tape'])
    rows={a:{} for a in arms}
    charged=Counter()
    native=Counter()
    for a in arms:
        native.update({k:records[a]['report']['usage'][k] for k in engine53.counter()})
    for group,(a,kind) in enumerate(plan['order']):
        q=requests[a][kind]
        call,=runner.generate([q])
        bill=charge(call)
        charged.update(bill)
        require(not call['adapter'] and call['group']==group and call['position']==0 and
                call['input_hash']==digest(engine53.render(tok,q)) and call['request']==digest(asdict(q)),
                'unexpected prompt or call accounting')
        rows[a][kind]=dict(group=group,request=call['request'],input=call['input_hash'],
            output=digest([call['completion_hash'],call['finish']]),tokens=call['prompt_tokens'],
            id=call['request_id'],answer=api.check_answer(call['text']),cut=call['finish']=='length',bill=bill)
    tape=runner.finish()
    verify()
    stats=tape['stats']
    require(stats['submissions']==[1]*plan['calls'] and
            not stats['roles']['reader']['calls'] and not stats['adapted_calls'] and
            stats['completion_tokens']<=plan['cap_sum'] and len({v['id'] for r in rows.values() for v in r.values()})==plan['calls']
            and all(stats[n]==stats['roles']['answerer'][n]==v for n,v in charged.items()),'readout bill')
    require(all(digest(records[a])==seals[a] for a in arms),'source changed')
    drift={}
    for a,r in rows.items():
        drift[a]=contrast(r['full'],r['repeat'])
        require(drift[a]['same_request'] and r['exact']['tokens']==proof['audit']['prompt_tokens']
            and r['exact']['input']==proof['audit']['per_arm'][a]['input'],'readout mismatch')
    pairs=[]
    for a,b in combinations(sorted(arms),2):
        tests={v:contrast(rows[a][v],rows[b][v]) for v in KINDS}
        require(tests['empty']['same_request'] and tests['exact']['same_length'],'common control drift')
        pairs.append(dict(arms=[a,b],checks=tests))
    result=dict(plan=approved,parents=dict(seals),proof=proof,rows=rows,tape=tape,
                noise=drift,pairs=pairs,native=dict(native),fresh=dict(charged))
    require(capture or digest(result)==seal,'readout replay changed')
    return result
