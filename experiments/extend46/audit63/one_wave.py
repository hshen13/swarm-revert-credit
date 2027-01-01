"""Private optional readouts for the one-hop controls. Additive to a complete answer57 block.

No access to scores, answers from the dataset, support documents or parameters.
Freeze this supplement before collecting the blind run. The caller authenticates
the roster, source hash, identities and activation receipts and seals BOTH tapes.
The original block and all of its costs remain unchanged. Do not combine request
IDs across archives. No standalone deployment or scoring is provided here.
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'audit62'))
import replay_edges as bridge
from replay_edges import b,check,digest
s=b.static
RULES=('H1','R1')

def source():
    return digest(dict(version=63,module=sha256(Path(__file__).read_bytes()).hexdigest(),
                       parent=bridge.sources()))

def upper(plan,protocol,caps):
    b.paired.validate(plan,protocol)
    check(tuple(caps) in ((32,16),(64,32)) and all(type(c) is int for c in caps),'bad caps')
    # Beyond-one-wave losses require at least two subsequent reader waves.
    n=2*sum(pos['wave']+2<b.paired.END[protocol] for pos in plan)
    return dict(calls=n,completion_tokens=n*caps[1])

def _boards(api,item,factual,root,original):
    board,_=s._inventory(factual,*root)
    task,numbered=s._inputs(api,item,factual)
    accepted={s._key(c):c for c in board}
    check(root in accepted and set(original)==set(s.RULES),'missing source')
    w=root[0]
    h1=[c for c in original['Card'] if c['wave']>w+1 or c in original['EWR']]
    r1=[]
    for layer in factual['waves']:
        t,new=layer['wave'],[]
        for proposal in layer['readers']:
            r=proposal['reader']
            key=t,r
            if key==root:continue
            enabled=t==1 or s._parents(r1,t,r,proposal['triggers'])
            if key in accepted:
                if t!=w+1 or enabled:new.append(accepted[key])
            elif key>root and enabled and proposal['check'] in s.DUPLICATE:
                status,card=s._admit(api,task,numbered,proposal,r1,new)
                if status=='posted':new.append(dict(card,share=r,wave=t))
        r1.extend(new)
    for out,ref in ((h1,original['EWR']),(r1,original['RD'])):
        check([c for c in out if c['wave']<=w+1]==[c for c in ref if c['wave']<=w+1],
              'one-wave prefix differs')
        extra=[c for c in out if c['wave']>w+1 and s._key(c) in accepted and c not in ref]
        check((out!=ref)==bool(extra) and all(c in out for c in ref if s._key(c) in accepted),
              'unexpected one-wave change')
    return dict(H1=h1,R1=r1)

def _block(api,tokenizer,view,plan,protocol,rows,base,*,engine=None,saved=None,seal=None):
    """Internal only. The real entry point requires base authentication first."""
    check((engine is None)!=(saved is None),'choose new probes or replay')
    if engine is None:check(b._pin(seal) and digest(saved)==seal,'wrong extension seal')
    else:check(seal is None,'unexpected seal')
    b.paired.validate(plan,protocol)
    meta=base['meta']
    check(meta['plan']==digest(plan) and meta['view']==digest(view) and meta['protocol']==protocol
          and meta['read_wave']==5 and meta['mode'] in ('reader','base')
          and base['records_sha256']==digest(rows),'wrong base')
    meta_pin=digest(base)
    item=b.paired.bind(api,view)
    offset=base['proof']['offsets'][0]
    check(offset['branch']=='factual' and offset['start']==0,'bad factual span')
    original=bridge._Slice(base,offset)
    factual=b.live.factual(api,original,item,plan[0]['rollout'],protocol)
    original.finish()
    fp=digest(factual)
    runner=b.Grouped(tokenizer,meta['stops'],meta['mode'],engine=engine,caps=meta['caps'],
                     saved=None if saved is None else saved['calls'])
    def request(board):
        q=api.answer_request(item.policy_input(),factual['episode'],5,board,True,api.VALUE_PROMPTS,prime=True)
        check(not q.adapter and q.action=='wave:5:answerer' and q.cap==meta['caps'][1],'wrong readout')
        return q,digest(asdict(q)),digest(b.paired.render(tokenizer,q))
    records=[]
    counts=Counter(assigned=len(rows),posted=0,unposted=0,uncalled=0,new=0,reused=0)
    for j,(pos,row,proof) in enumerate(zip(plan,rows,base['proof']['rows'],strict=True)):
        status=row['status']
        check(proof['native']['factual']['sha256']==fp and status in ('posted','unposted','uncalled')
              and all(pos[k]==row[k] for k in b.paired.KEYS),'wrong source binding')
        counts[status]+=1
        z=dict(index=j,status=status,controls={})
        records.append(z)
        if status!='posted':continue
        root=pos['wave'],pos['reader']
        edits=s.edits(api,item,factual,*root)
        check(all(edits[k]==row['boards'][k] for k in s.RULES),'static base changed')
        # Match only existing static probes of this position. Never borrow from
        # the suppression, sham or repeat, or choose a probe based on a response.
        known={}
        for key in ('factual',*s.RULES):
            _,sig,tok=request(row['boards'][key])
            ref=proof['probes'][key]
            check((ref['request'],ref['input'])==(sig,tok),'unverified prompt')
            known.setdefault(sig,('base',key,ref))
        boards=_boards(api,item,factual,root,edits)
        for rule,parent in zip(RULES,('EWR','RD'),strict=True):
            probe,sig,tok=request(boards[rule])
            differs=boards[rule]!=edits[parent]
            counts[rule+'_different']+=int(differs)
            if sig not in known:
                check(differs and pos['wave']+2<b.paired.END[protocol],'unnecessary readout')
                reply,=runner.generate([probe])
                check(reply['request']==sig and reply['input_hash']==tok and not reply['adapter'],'wrong input')
                result=dict(request=sig,input=tok,request_id=reply['request_id'],
                            answer=api.check_answer(reply['text']),cut=reply['finish']=='length')
                known[sig]=('supplement',rule,result)
                counts['new']+=1
            else:counts['reused']+=1
            tape,key,result=known[sig]
            check(result['input']==tok and result['request']==sig,'reused prompt mismatch')
            z['controls'][rule]=dict(board=digest(boards[rule]),different=differs,tape=tape,key=key,probe=result)
    calls=runner.finish()
    totals=calls['stats']
    cap=upper(plan,protocol,meta['caps'])
    check(totals['calls']==counts['new']<=cap['calls'] and totals['completion_tokens']<=cap['completion_tokens']
          and totals['adapted_calls']==totals['roles']['reader']['calls']==0
          and counts['new']+counts['reused']==2*counts['posted'],'probe budget')
    check(digest(base)==meta_pin and digest(factual)==fp and digest(rows)==base['records_sha256'],'mutation')
    out=dict(source=source(),base=meta_pin,records=records,calls=calls,counts=dict(counts),upper=cap)
    if saved is not None:check(out==saved and digest(out)==seal,'changed extension')
    return out

def supplement(tokenizer,settings,sheet,policy_pin,view,plan,p,number,*,base,base_seal,source_pin,
               engine=None,saved=None,seal=None):
    """Authenticate the complete private block; run only the supplement or replay its tape."""
    check(source_pin==source() and b._pin(base_seal),'missing source or base pin')
    rows,bill=b.replay(tokenizer,settings,sheet,policy_pin,view,plan,p,number,saved=base,seal=base_seal)
    if engine is not None:
        check(engine.tokenizer is tokenizer and b.identity54.bind(engine,**settings)==base['identity'],'wrong engine')
    out=_block(b.api_for(settings['root']),tokenizer,view,plan,p,rows,base['block'],
               engine=engine,saved=saved,seal=seal)
    if engine is not None:check(b.identity54.bind(engine,**settings)==base['identity'],'engine changed')
    check(digest(base)==base_seal and source()==source_pin,'source drift')
    return out,dict(base=base_seal,base_bill=digest(bill),supplement=digest(out),policy=policy_pin,
                    plan=digest(plan),source=source_pin)
