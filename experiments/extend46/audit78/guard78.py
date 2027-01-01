"""Authenticated effective-input review before any external emission.

No generation, score table or label access. Keep the tapes and ledger private.
The canonical packet is unchanged. Release only after a reviewer verifies the
new receipt against the intended settings and supplies its digest separately.
Caller must withhold an incomplete output if any final write or check fails.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve()
J=HERE.parents[1]
FROZEN='1088dff1b43009a51e03762a21efd00cc61e09b6a9164649f26a295030fac514'
REUSE='06e501357af720e11b3fd0419864f21dacda5118ebbf06fbe6ddac89adc73483'
def pin(p,h):
    if p.resolve()!=p or sha256(p.read_bytes()).hexdigest()!=h:raise ValueError('changed review dependency')
pin(J/'audit70/export70.py',FROZEN)
pin(HERE.parent/'reuse78.py',REUSE)
sys.path[:0]=[str(HERE.parent),str(J/'audit70')]
import export70 as e
import reuse78 as verifier
from export70 import digest,check

def source():
    check(Path(e.__file__).resolve()==J/'audit70/export70.py' and
          Path(verifier.__file__).resolve()==HERE.parent/'reuse78.py' and
          verifier.source()==REUSE,'unrecognized gate')
    pin(J/'audit70/export70.py',FROZEN)
    return digest(dict(guard=sha256(HERE.read_bytes()).hexdigest(),reuse=REUSE,stream=e.source()))

def _stable(obj):
    return json.loads(e._wire(obj))

class Monitor:
    """One block at a time. The frozen exporter loads the complete order twice.
    First pass authenticates the full inventory. Second fully replays the two
    tapes, checks the budget, and supplies the positions for the new audit.
    """
    def __init__(self,work,seals,load,emit):
        self.entries=[item for _,_,items in work for item in items]
        self.seals=deepcopy(seals)
        self.n=len(self.entries)
        check(0<self.n==len(seals) and callable(load),'missing raw reader')
        self.load,self.emit=load,emit
        self.reads=0
        self.seen=0
        self.live=None
        self.ledger=sha256()
        self.totals=Counter()
        self.by={k:Counter() for k in ('natural','fixed')}
    def __len__(self):return self.n
    def __getitem__(self,i):
        check(type(i) is int and i==self.reads%self.n and self.reads<2*self.n and self.live is None,
              'incomplete or unordered input pass')
        base,extra=self.load(i)
        key,_=self.entries[i]
        check(e.m.receipt(key,base,extra)==self.seals[i],'foreign block')
        if self.reads>=self.n:self.live=base,extra
        self.reads+=1
        return base,extra
    def accept(self,i,block):
        check(type(i) is int and i==self.seen and self.live is not None and self.reads==self.n+i+1,
              'unpaired projection')
        key,slots=self.entries[i]
        ref=self.seals[i]
        base,extra=self.live
        check(e.m.receipt(key,base,extra)==ref and block['key']==key and block['seal']==digest(ref)
              and digest(slots)==key['plan'] and digest(block['rows'])==base['block']['records_sha256'],
              'projection does not match tapes')
        tally=verifier.audit(slots,block['rows'],base['block'],extra,base_seal=ref['blob'],extra_seal=ref['extra'])
        check(all(type(v) is int and v>=0 for v in tally.values()) and tally['assigned']==len(slots) and
              tally['blocks']==1 and tally['static_calls']+tally['static_reused']==7*tally['posted'] and
              tally['independent_probes']==2+2*tally['posted'] and
              tally['native_calls']+tally['independent_probes']+tally['static_calls']==tally['calls'] and
              tally['base_calls']+tally['supplement_calls']==tally['calls'],'invalid accounting')
        self.ledger.update(bytes.fromhex(digest([i,ref,digest(block),tally])))
        self.totals.update(tally)
        self.by[key['protocol']].update(tally)
        self.seen+=1
        self.live=None
        if self.emit is not None:self.emit(i,block)
    def finish(self,report,pins,sim,code):
        h=report['header']
        check(self.live is None and self.reads==2*self.n and self.seen==report['count']==self.n
              and h['plan']==pins['plan_pin'] and h['manifest']==pins['seals_pin'] and h['review']==pins['review_pin']
              and h['schema']==('scripted67' if sim else 'replay67') and code==source()
              and self.totals==sum(self.by.values(),Counter()) and all(x['blocks'] for x in self.by.values()),
              'incomplete replay or changed source')
        return _stable(dict(schema='scripted78' if sim else 'replay78',simulation=sim,source=code,
                       effective_ledger=self.ledger.hexdigest(),canonical=report,counts=self.totals,protocols=self.by))

def _pass(args,options,seals,pins,load,ctx,emit,sim,code):
    # Keep independently compiled work private and never trust supplied positions.
    check(source()==code,'wrong software commitment')
    a,opts,refs=deepcopy((args,options,seals))
    plan,work=e.m.compile_plan(*a,**opts,simulation=sim)
    check(digest(plan)==pins['plan_pin'] and digest(refs)==pins['seals_pin'],'unbound inputs')
    t=Monitor(work,refs,load,emit)
    if sim:
        u=dict(args=a,kwargs=opts,plan=plan,seals=refs,data=t)
        report=e.scripted(u,**pins,emit=t.accept)
    else:
        report=e.export(*a,refs,**opts,**pins,load=t.__getitem__,context=ctx,emit=t.accept)
    return t.finish(report,pins,sim,code)

def _gate(args,opts,seals,pins,load,ctx,sim,code,expected,emit):
    check(all(e.b._pin(p) for p in [code,*pins.values()]),'missing external digests')
    check((expected is None and emit is None) or (e.b._pin(expected) and callable(emit)),'missing release pair')
    receipt=_pass(args,opts,seals,pins,load,ctx,None,sim,code)
    if expected is not None:
        check(digest(receipt)==expected,'unapproved input sharing or archive')
        again=_pass(args,opts,seals,pins,load,ctx,emit,sim,code)
        check(digest(again)==expected,'release changed; retain failed attempt and do not commit')
    return receipt

def live(bundle,views,roster,seals,*,arms,design_pin,split_pin,plan_pin,seals_pin,review_pin,
         load,context,source_pin,expected=None,emit=None):
    """Production. Supply load(i), context(policy), and independently pinned inputs.
    Review-only uses two complete ordered passes. Approved export uses four.
    Pass result['canonical'] to packet70.Writer.finish only on successful return.
    """
    pins=dict(plan_pin=plan_pin,seals_pin=seals_pin,review_pin=review_pin)
    opts=dict(arms=arms,design_pin=design_pin,split_pin=split_pin)
    return _gate((bundle,views,roster),opts,seals,pins,load,context,False,source_pin,expected,emit)

def scripted(u,*,plan_pin,seals_pin,review_pin,source_pin,expected=None,emit=None):
    pins=dict(plan_pin=plan_pin,seals_pin=seals_pin,review_pin=review_pin)
    check(digest(u['plan'])==plan_pin and len(u['data'])==len(u['seals']),'fixture inventory')
    return _gate(u['args'],u['kwargs'],u['seals'],pins,u['data'].__getitem__,None,True,source_pin,expected,emit)
