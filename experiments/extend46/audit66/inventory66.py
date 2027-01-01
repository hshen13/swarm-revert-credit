"""Review complete paired archives before scoring. Python CPU only, no labels.

External reviewers must authenticate the design pin, policy roster, activation
receipts and frozen archive hashes independently of this consistency check.
"""
from collections import Counter
from itertools import product
from pathlib import Path
from hashlib import sha256
import sys
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'audit63')]
import one_wave as w
import supplement_budget as cost
from one_wave import b,check,digest

PROTOCOLS=('natural','fixed')
FIELDS=('prompt_tokens','cached_prompt_tokens','uncached_prompt_tokens',
        'completion_tokens','total_tokens','uncached_tokens','cut')

def source():
    check(Path(cost.__file__).resolve()==D/'supplement_budget.py' and
          Path(w.__file__).resolve()==D.parent/'audit63/one_wave.py','incorrect import path')
    return digest(dict(version=66,one_wave=w.source(),
                       audit=sha256(Path(cost.__file__).read_bytes()).hexdigest(),
                       review=sha256(Path(__file__).read_bytes()).hexdigest()))

def compile_plan(bundle,views,roster,*,arms,design_pin,split_pin,simulation):
    """Call before generation. Pin the first output separately. Keep work private."""
    check(type(simulation) is bool and type(arms) is list and arms and all(type(a) is str and a for a in arms)
          and len(set(arms))==len(arms),'invalid arm list')
    check(b._pin(design_pin) and b._pin(split_pin),'missing external pin')
    for p in PROTOCOLS:b.design.blocks(bundle,p,commitment_sha256=design_pin)
    meta=bundle['metadata']
    seeds=meta['seeds']
    check(type(roster) is list and len(roster)==len(seeds)*len(arms)>0,'missing profiles')
    check(all(type(n) is int for n in views) and len(views)==meta['questions'],'views')
    m=meta['readers_per_wave']
    expected=list(product(sorted(views),meta['ordinals']))
    keys,policies,work=[],[],[]
    totals=Counter()
    fixed=None
    for spec,(arm,seed) in zip(roster,product(arms,seeds),strict=True):
        check(set(spec)=={'arm','seed','profile','activation'} and spec['arm']==arm
              and type(spec['seed']) is int and spec['seed']==seed,'profile order')
        profile=spec['profile']
        check(('simulation' in profile)==simulation and 'scripted' not in profile,'profile kind')
        if simulation:check(profile['simulation'] is True,'unmarked script')
        check(profile['run']==('base' if arm=='base' else f'{arm}-s{seed}'),'arm mismatch')
        fields=('model','dataset','caps','tokenizer')
        if not simulation:
            fields+=('base','repo','model_revision','runtime_sha256','model_files_sha256',
                     'tokenizer_sha256','identity_sha256')
        common=digest({k:profile[k] for k in fields})
        if fixed is None:fixed=common
        check(common==fixed,'different model, dataset, caps or tokenizer')
        sheet,index=b.sheet(profile,bundle,views,design_pin=design_pin,seed=seed,
                            activation_pin=spec['activation'],split_pin=split_pin)
        pin=digest(sheet)
        policies.append(dict(arm=arm,seed=seed,policy=pin,activation=spec['activation']))
        items=[]
        for p in PROTOCOLS:
            blocks=index[p]
            check([(z[0]['question'],z[0]['rollout']) for z in blocks]==expected,'incomplete design')
            for i,plan in enumerate(blocks):
                b.paired.validate(plan,p)
                n=b.design.WAVES[p]
                check(Counter(z['wave'] for z in plan)==Counter({j:m for j in range(1,n+1)})
                      and all(z['question']==z['cluster'] and z['seed']==seed for z in plan),'slot coverage')
                key=dict(policy=pin,plan=digest(plan),protocol=p,index=i)
                keys.append(key)
                base=b.budget.upper(p,[m]*n,profile['caps'])
                inc=w.upper(plan,p,profile['caps'])
                check(inc['calls']==(4 if p=='natural' else 2)*m,'unexpected depth cap')
                totals.update(blocks=1,assigned=len(plan),base_calls=base['calls'],new=inc['calls'],
                              calls=base['calls']+inc['calls'],completion_tokens=base['completion_tokens']+inc['completion_tokens'])
                items.append((key,plan))
        work.append((sheet,profile,items))
    check(len({z['policy'] for z in policies})==len(policies),'reused sheet')
    check(totals['assigned']==len(arms)*sum(meta['assigned_positions'].values()),'bad denominator')
    plan=dict(version=66,simulation=simulation,design=design_pin,split=split_pin,
              source=source(),policies=policies,keys=keys,upper=dict(totals))
    return plan,work

def receipt(key,base,extra):
    return dict(key=key,archive=digest(base),blob=digest(base['block']),extra=digest(extra))

def _review(plan,work,views,seals,*,plan_pin,seals_pin,load,context,simulation):
    """Audit all positions in the frozen order, including zero-call supplements."""
    check(b._pin(plan_pin) and b._pin(seals_pin) and digest(plan)==plan_pin and
          plan['source']==source() and plan['simulation'] is simulation,'unbound plan')
    check(type(seals) is list and len(seals)==len(plan['keys'])>0 and digest(seals)==seals_pin,'manifest')
    check(len(work)==len(plan['policies']),'missing policy')
    seen=set()
    for key,z in zip(plan['keys'],seals,strict=True):
        check(set(z)=={'key','archive','blob','extra'} and digest(z['key'])==digest(key)
              and all(b._pin(z[k]) for k in ('archive','blob','extra')),'bad archive key')
        for k in ('archive','blob','extra'):
            check(z[k] not in seen,'repeated archive')
            seen.add(z[k])
    at=0
    records,audits=[],[]
    sums=Counter()
    by_protocol={p:Counter() for p in PROTOCOLS}
    by_wave={p:{str(t):Counter() for t in range(1,b.design.WAVES[p]+1)} for p in PROTOCOLS}
    for policy,(sheet,profile,items) in zip(plan['policies'],work,strict=True):
        pin=policy['policy']
        check(digest(sheet)==pin and sheet['profile']==digest(profile) and
              policy['activation']==sheet['activation'] and policy['seed']==sheet['seed'],'wrong policy')
        tok,settings=context(pin)
        refs={p:[] for p in PROTOCOLS}
        start=at
        for key,positions in items:
            seal=seals[at]
            p,i=key['protocol'],key['index']
            check(digest(key)==digest(seal['key']) and digest(positions)==key['plan'] and
                  key['policy']==pin and i==len(refs[p]),'wrong order')
            view=views[positions[0]['question']]
            base,extra=load(at)
            check(receipt(key,base,extra)==seal,'archive substituted')
            blob=base['block']
            if simulation:
                check(set(base)=={'fixture','block'} and base['fixture']==pin and
                      profile.get('simulation') is True,'wrong rehearsal policy')
                api=settings
                rows,_,bill=b._block(api,tok,sheet,pin,profile,view,positions,p,i,old=blob,seal=seal['blob'])
            else:
                rows,bill=b.replay(tok,settings,sheet,pin,view,positions,p,i,saved=base,seal=seal['archive'])
                check(base['identity']['scripted'] is False and digest(b._base(base['identity']))==sheet['profile'],
                      'scripted or wrong live identity')
                api=b.api_for(settings['root'])
            w._block(api,tok,view,positions,p,rows,blob,saved=extra,seal=seal['extra'])
            inc=cost.audit(positions,rows,blob,extra,base_seal=seal['blob'],extra_seal=seal['extra'])
            counts=Counter(r['status'] for r in rows)
            check(set(counts)<={'posted','unposted','uncalled'} and sum(counts.values())==len(positions)
                  and inc['new']+inc['reused']==2*counts['posted'],'missing positions')
            for pos,row in zip(positions,rows,strict=True):
                check(all(row[k]==pos[k] for k in b.paired.KEYS),'wrong assigned position')
                by_wave[p][str(pos['wave'])].update(['assigned',row['status']])
            obs=bill['observed']
            total=Counter({k:obs[k]+inc[k] for k in FIELDS})
            total.update(blocks=1,assigned=len(rows),posted=counts['posted'],unposted=counts['unposted'],
                         uncalled=counts['uncalled'],base_calls=obs['calls'],new=inc['new'],reused=inc['reused'],
                         calls=obs['calls']+inc['new'],extra_completion=inc['completion_tokens'])
            check(receipt(key,base,extra)==seal and digest(rows)==blob['records_sha256'],'mutation')
            refs[p].append(dict(archive=seal['archive'],plan=key['plan'],policy=pin,rows=digest(rows)))
            records.append(dict(seal=digest(seal),rows=digest(rows),base_bill=digest(bill),extra_bill=digest(inc),
                                counts=dict(total)))
            sums.update(total)
            by_protocol[p].update(total)
            at+=1
        audits.append(dict(policy=pin,base=b.inventory(sheet,pin,refs),paired=digest(records[start:at])))
    check(at==len(seals) and digest(seals)==seals_pin and digest(plan)==plan_pin and source()==plan['source'],
          'incomplete or mutated review')
    check(all(sums[k]<=value for k,value in plan['upper'].items()) and
          all(sums[k]==plan['upper'][k] for k in ('assigned','blocks')),'aggregate budget')
    for t,z in by_wave['fixed'].items():
        check(z['assigned']==by_wave['natural'][t]['assigned'],'missing comparable wave')
    return dict(schema='scripted66' if simulation else 'replay66',simulation=simulation,waves=by_wave,
                plan=plan_pin,manifest=seals_pin,source=plan['source'],policies=audits,
                ledger=digest(records),totals=dict(sums),protocols={p:dict(v) for p,v in by_protocol.items()})

def review(bundle,views,roster,seals,*,arms,design_pin,split_pin,plan_pin,seals_pin,load,context):
    """Real CPU replay. The caller authenticates activation and pins externally first.
    load(i) supplies a private outer archive and the saved supplement. context(policy
    digest) supplies tokenizer and actual settings. No scoring or release of labels.
    """
    plan,work=compile_plan(bundle,views,roster,arms=arms,design_pin=design_pin,split_pin=split_pin,simulation=False)
    return _review(plan,work,views,seals,plan_pin=plan_pin,seals_pin=seals_pin,
                   load=load,context=context,simulation=False)
