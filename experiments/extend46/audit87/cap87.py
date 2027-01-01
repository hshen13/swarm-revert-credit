"""A13 append-only search with a hard capacity checked before each admission.

One blind view, one draw, no labels. The outer scheduler controls the validated
runtime, loaded policy, assignment, overall call limits, archival and isolation.
This module creates no engine and returns private traces only to its caller.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

J=Path(__file__).resolve().parents[1]
PINS={
 'answer56/live.py':'55042d52cdc0dda610ba8ca728f03831ded07db1669255da8b4dd305ea70a58a',
 'answer56/paired.py':'41baff99a49d52d8aceb950f7e1ae95457a85ba3d1aa8c3452e040cc1ec2f451',
 'answer56/static.py':'70a4cb81e42e2413e7282c88050cca1900033636222f6fd50bb20890ec45a917',
 'relay53/fixed.py':'cd4a3094c569ab2773aa8bf7c16df3045a6e67b6ba1ccfae3067a1738a618042',
 'relay52/branches.py':'73279f77b94ab9f6f2c61ee934f4b2300e9ae657ac4c9962970c0fe8d1487093',
 'relay53/engine53.py':'3b2149e56a186bf2022b49fcb94bbd8460f4920fad52421f1cf598c007a448d4'}

def require(ok,reason):
    if not ok:raise ValueError(reason)

def source():
    require(__debug__,'use Python with checks')
    for n,pin in PINS.items():
        p=J/n
        require(p.resolve()==p and sha256(p.read_bytes()).hexdigest()==pin,'wrong code '+n)
    return sha256(Path(__file__).read_bytes()).hexdigest()

source()
sys.path[:0]=[str(J/'answer56'),str(J/'relay53')]
import paired,engine53
from engine53 import digest,Grouped
fixed=paired.live._fixed
for module,path in [(paired,'answer56/paired.py'),(paired.live,'answer56/live.py'),
                    (paired.static,'answer56/static.py'),(fixed,'relay53/fixed.py'),
                    (fixed.branches,'relay52/branches.py'),(engine53,'relay53/engine53.py')]:
    require(Path(module.__file__).resolve()==J/path,'wrong import')

class Limit:
    """Only validated candidates reach this gate. No eviction and no look-ahead."""
    def __init__(self,k):
        require(type(k) is int and 0<=k<=64,'invalid capacity')
        self.k=k
        self.used=0
        self.trace=[]
    def __call__(self,wave,write):
        slot=wave,write['reader']
        require(write['check']=='posted' and not write['posted'],'not a candidate')
        require(not self.trace or tuple(self.trace[-1][:2])<slot,'admission order')
        accepted=self.used<self.k
        self.trace.append([*slot,self.used,accepted])
        self.used+=int(accepted)
        return accepted

class FixedAPI:
    """Use the same reader_writes gate inside the fixed-readout schedule."""
    def __init__(self,api,limit):self.api,self.limit=api,limit
    def __getattr__(self,k):return getattr(self.api,k)
    def reader_writes(self,task,wave,slots,calls,numbered,shares,board,stop,gate,**kw):
        require(not stop and gate is None and len(board)==self.limit.used,'invalid reader state')
        return self.api.reader_writes(task,wave,slots,calls,numbered,shares,board,False,self.limit,**kw)

def audit(api,check_card,item,row,protocol,limit,tape):
    """Re-adjudicate each candidate using only previously accepted cards."""
    task=item.policy_input()
    hands=task.policy_evidence_indices(16)
    numbered=[api.sentences(task,hand) for hand in hands]
    require(row['em'] is row['f1'] is None and len(hands)==16,'unscored 16-reader QA only')
    waves=row['waves']
    require((len(waves)==4 if protocol=='fixed' else 2<=len(waves)<=5),'answer schedule')
    board=[];expected=[];actions=[];trace=[];reasons=Counter()
    for i,layer in enumerate(waves,1):
        require(layer['wave']==i and layer['board_before']==board,'history drift')
        if layer['answerer'] is not None:
            actions.append([layer['answerer']['action']])
        writes=layer['readers']
        if writes:actions.append([a['call']['action'] for a in writes])
        slots=list(range(16)) if i==1 else api.frontier(task.evidence,hands,board,i)
        if protocol=='fixed':
            require((layer['answerer'] is not None)==(i==4),'fixed readout')
            if i==4:slots=[]
        else:
            final=(i==5 or not slots)
            require(final==layer['final_answerer'] and (layer['answerer'] is not None)==(final or i>=3),'natural readout')
            stop=final or (i>=3 and layer['answerer']['text'].strip()!='MORE')
            require(stop==(i==len(waves)),'stop position')
            if stop:slots=[]
        require([a['reader'] for a in writes]==slots,'wrong frontier')
        now=[]
        for a in writes:
            r=a['reader']
            require(a['triggers']==api.reader_triggers(task.evidence,hands[r],board,r,i),'trigger mismatch')
            status,c,_,_=check_card(a['call']['text'],r,numbered[r],task.question,board,now,
                                   value_only=True,reject_duplicate_value=True)
            require(c==a['card'],'wrong candidate')
            before=len(board)+len(now)
            if status=='posted':
                allowed=before<limit.k
                expected.append([i,r,before,allowed])
                if allowed:now.append(dict(c,wave=i,share=r))
                else:status='gate_rejected'
            require(a['check']==status and a['posted'] is (status=='posted'),'wrong admission')
            reasons[status]+=1
            trace.append([i,r,before,status,len(board)+len(now)])
        board.extend(now)
        require(len(board)<=limit.k and board==layer['board'],'capacity or visible board')
    require(limit.used==len(board) and limit.trace==expected,'gate trace')
    require(waves[-1]['answerer'] and not waves[-1]['readers'],'no terminal answer')
    require(actions==[[c['action'] for c in g] for g in tape['groups']],'unaccounted calls')
    require(tape['stats']['roles']['reader']['calls']==len(trace) and
            not tape['stats']['roles']['answerer']['adapted_calls'],'call cost or answerer changed')
    return dict(limit=limit.k,proposals=len(trace),accepted=len(board),rejected=len(trace)-len(board),
                reasons=dict(reasons),overflow=reasons['gate_rejected'],replacements=0,peak=len(board),final=len(board),
                stop_wave=len(waves),parse_ok=row['parsable'],events=trace,usage=tape['stats'])

def commitment(view,protocol,ordinal,k,mode,caps,stops,profile):
    require(protocol in ('fixed','natural') and type(ordinal) is int and ordinal>=0,'schedule or draw')
    require(mode in ('reader','base'),'frozen answerer required')
    require(type(profile) is str and len(profile)==64 and all(ch in '0123456789abcdef' for ch in profile),
            'approved policy receipt required')
    return digest(dict(schema='capacity87',version=source(),profile=profile,view=digest(view),protocol=protocol,
                       draw=ordinal,limit=Limit(k).k,width=16,mode=mode,caps=list(caps),stops=list(stops)))

def run(api,check_card,tok,stops,view,protocol,ordinal,k,mode,caps,profile,approved,*,
        engine=None,record=None,seal=None):
    """Real use requires external approval and runtime/activation checks before generation.
    Replay uses the original externally pinned record digest and no model."""
    plan=commitment(view,protocol,ordinal,k,mode,caps,stops,profile)
    require(approved==plan,'commitment changed')
    require((engine is not None and record is seal is None) or
            (engine is None and type(record) is dict and seal==digest(record) and record.get('plan')==plan),
            'use new capture or sealed replay')
    item=paired.bind(api,view)
    limit=Limit(k)
    runner=Grouped(tok,stops,mode,engine=engine,saved=record['tape'] if record is not None else None,caps=caps)
    options=dict(train_answerer=False,triggered_relay=True,initial_board=(),score_outcome=False)
    if protocol=='natural':
        row,=api.run_batch(runner,[(item,ordinal,dict(options,gate=limit))],16)
    else:
        row,=fixed._batch(FixedAPI(api,limit),runner,[(item,ordinal,options)],16)
        fixed._record_idle_stages(row)
    tape=runner.finish()
    require(row['problem']==item.id and row['replicate']==ordinal and row['episode']==f'I8:A1:16:{item.id}:{ordinal}',
            'draw mismatch')
    report=audit(api,check_card,item,row,protocol,limit,tape)
    result=dict(plan=plan,tape=tape,row=row,report=report)
    require(record is None or digest(result)==seal,'replay changed')
    return result
