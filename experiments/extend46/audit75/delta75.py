"""Reconcile MuSiQue anonymous prefixes without any private inputs.
python -B audit75/delta75.py [--baseline]
s3 is pinned here. Check extension digests against the transfer receipt.
"""
from hashlib import sha256
from math import fsum,isfinite
from pathlib import Path
import sys,json

E=Path(__file__).resolve().parents[1]/'evidence'
PINS=dict(gate='a407dc98d69481cfbf57459e8f4d2c8d597dee87b2d0b30b086af98b2409042a',
          cues='ce2116f62b9bea24f9eaf15a1914fca467cfd315042b8088e97606d7868b7c71',
          trainer='4957671625458c9ff75159d4f3b8ab5aa5a2cb7cf3ff3799e1f9cf79a9700e14',
          paths='ee3bc98561f20f5ce11b5d2e3e4ae52342955e06337d9da3292724fe1413d671')
ARMS=('F-CS','S','R0','RD')
X,Y,I=KEYS=('S_vs_FCS','RD_vs_R0','interaction')
METRICS=('observed','gate','context','no_gate')
QUESTIONS={'affected_questions','changed_questions','switch_questions','questions'}
EPS=1e-10


def need(ok,msg):
    if not ok:raise ValueError(msg)


def pairs(items):
    need(len(items)==len(dict(items)),'duplicate key')
    return dict(items)


def read(name,pin=None):
    p=E/name
    need(p.resolve()==p and E in p.parents,'path')
    b=p.read_bytes()
    h=sha256(b).hexdigest()
    need(pin is None or pin==h,'digest')
    return json.loads(b,object_pairs_hook=pairs),h


def load(k):
    docs,pins=[],{}
    for name,h in PINS.items():
        folder='audit72' if name=='paths' else 'audit74' if k==3 else 'audit75'
        d,pins[name]=read(f'{folder}/{name}-musique-through-s{k}.json',h if k==3 else None)
        docs.append(d)
    return docs,pins


def prefix(old,new):
    for a,b in zip(old,new,strict=True):
        dynamic={'runs','seeds','all','common_once','first_only'}
        need(set(a)==set(b) and all(a[k]==b[k] for k in a.keys()-dynamic),'metadata drift')
        need(a['seeds']==b['seeds'][:-1] and all(b['runs'][k]==v for k,v in a['runs'].items()),'prior drift')


def close(a,b):
    need(isfinite(a) and isfinite(b) and abs(a-b)<EPS,'mass mismatch')


def support(q,rows,cap=128):
    need(type(q) is int and max(rows)<=q<=min(sum(rows),cap),'distinct union')


def bounds(old,new,count,cap=128):
    """Possible distinct questions in the added seed, given union sizes and event count."""
    need(all(type(x) is int for x in (old,new,count)) and 0<=old<=new<=cap and count>=0,'union')
    lo,hi=max(new-old,int(count>0)),min(new,count)
    need(lo<=hi,'impossible additional support')
    return [lo,hi]


def combine(target,parts,first=None,questions=False):
    """Sum additive cells, check support by union only. Removing extra
    copies of the common first batch leaves distinct support invariant.
    """
    for key,v in target.items():
        vals=[x[key] for x in parts]
        extra=first[key] if first is not None else None
        if key in QUESTIONS:
            if questions:
                if key=='questions':
                    for j,q in v.items():support(q,[x[j] for x in vals])
                else:support(v,vals)
        elif type(v) is dict:combine(v,vals,extra,questions)
        else:close(v+3*(extra or 0),fsum(vals))


def valid(m,n):
    a,b=m['gt_1em3'],m['changed']
    need(type(a) is type(b) is int and 0<=a<=b<=n and
         m['sum_abs']+EPS>=max(abs(m['sum_signed']),a*.001),'credit counts')
    if not b:close(m['sum_abs'],0)


def ledger(g,c=None,t=None,p=None,cap=128):
    need(g['roots']>=g['hard']>=g['rd']>=0 and 0<=g['deep']<=g['hard'] and
         0<=g['hard']-g['rd']<=g['rescued']<=min(g['hard'],g['saved']),'graph support')
    for typ in METRICS:
        close(g[I][typ]['sum_signed'],g[Y][typ]['sum_signed']-g[X][typ]['sum_signed'])
    for k in KEYS:
        r=g[k]
        n=g['rd' if k==Y else 'hard']
        for typ in METRICS:
            valid(r[typ],n)
            if t is not None:
                for f in ('sum_abs','sum_signed'):close(r[typ][f],t[k][typ][f])
        close(r['observed']['sum_signed'],r['gate']['sum_signed']+r['context']['sum_signed'])
        combine(r['observed'],[r['fixed_gate'],r['changed_gate']])
        need(0<=r['switched']<=n and r['gate']['changed']<=r['switched'],'switch')
        valid(r['fixed_gate'],n-r['switched'])
        valid(r['changed_gate'],r['switched'])
        for count,q in [(r['observed']['changed'],r['affected_questions']),(r['switched'],r['switch_questions'])]:
            need(int(count>0)<=q<=min(cap,count),'affected questions')
        if k==I or c is None:continue
        cells=c[k]['span']
        s=cells['all']
        combine(s,[v for tag,v in cells.items() if tag!='all'],questions=True)
        need(c[k]['binary']['all']['n']==0 and s['n']==n and s['switch']==r['switched'] and
             s['changed_questions']==r['affected_questions'] and s['observed']==r['observed']
             and s['no_gate']==r['no_gate'],'lexical margins')
        for tag,v in cells.items():
            valid(v['observed'],v['n'])
            valid(v['no_gate'],v['n'])
            need(0<=v['switch']<=v['n'] and 0<=v['deep_changed']<=min(v['observed']['changed'],v['deep'])
                 and v['deep']<=v['n'] and int(v['observed']['changed']>0)<=v['changed_questions']
                 <=min(cap,v['observed']['changed']),'lexical cell')
            if tag in ('fixed','absent','moved'):need(v['switch']==0,'changed eligibility despite conserved cues')
        need(cells['absent']['observed']['changed']==0,'nonzero without cues')
        if k==X:need(s['deep']==g['deep'],'hard depth')
    if p is not None:
        n,q=p['counts'],p['questions']
        for left,right in [('roots','posts'),('hard','hard_roots'),('deep','hard_deep'),
                           ('saved','rescued_pairs'),('rescued','rescued_roots')]:
            need(g[left]==n[right],'path counts')
        need(n['hard_pairs']==n['rd_pairs']+n['rescued_pairs'] and
             n['hard_roots']==n['reachable_roots']-n['preserved_all'] and
             n['fallback_roots']==n['preserved_all']+n['preserved_some'] and
             n['hard_deep']==n['potential_deep']-n['prevented_deep'],'path decomposition')
        for k,stage in [(X,'hard'),(Y,'rd')]:
            key=stage+'_changed'
            z=c[k]['span']['all']
            # Y cues use hard depth, whereas the path script measures remaining RD depth.
            need(n[key]==g[k]['observed']['changed'] and q[key]==g[k]['affected_questions']
                 and n[key+'_deep']<=z['deep_changed']<=z['deep']
                 and n[stage+'_deep']<=z['deep']<=n['hard_deep'],'path depth')
            if k==X:need(n[key+'_deep']==z['deep_changed'],'hard depth mismatch')
            close(p['abs_delta'][stage],g[k]['observed']['sum_abs'])


def concentration(blocks,q,metric):
    """Bounds on max question share of absolute root mass.

    Assumes one fixed partition into eight disjoint blocks, shared by all arms.
    gate74.main verifies 128 tasks, summary IDs == each consecutive slice of
    16, and 16 distinct rollout IDs. path72.run calls index_actions on those
    slices. This local check binds the same summaries and verifies additivity
    of each arm's affected-question counts. Anonymous margins alone cannot
    establish the block identities. The leave-one envelope bounds any one
    omitted question, whereas the block range drops a whole block at a time.
    """
    need(len(blocks)==8 and all(blocks),'empty block')
    low,high,mass,signed=[],[],[],[]
    for block in blocks:
        sizes=[x['affected_questions'] for x in block]
        need(all(int(x['changed']>0)<=x['affected_questions']<=min(16,x['changed']) for x in block),'block support')
        low.append(max(sizes))
        high.append(min(16,sum(sizes)))
        mass.append(fsum(x['sum_abs'] for x in block))
        signed.append(fsum(x['sum_signed'] for x in block))
    need(sum(low)<=q<=sum(high),'disjoint block union')
    total=fsum(mass)
    close(total,metric['sum_abs'])
    close(fsum(signed),metric['sum_signed'])
    if not total:return dict(affected_questions=q,max_abs_question_share_bounds=None)
    limits=[min(h,q-sum(low)+l) for l,h in zip(low,high)]
    lower=max([total/q]+[m/n for m,n in zip(mass,limits) if n]+[x['sum_abs']/x['affected_questions']
              for block in blocks for x in block if x['affected_questions']])
    pos=max((a+b)/2 for a,b in zip(mass,signed))
    neg=max((a-b)/2 for a,b in zip(mass,signed))
    s=fsum(signed)
    return dict(affected_questions=q,max_abs_question_share_bounds=[lower/total,max(mass)/total],
                leave_one_signed_envelope=[s-pos,s+neg],leave_one_block_signed_range=[s-max(signed),s-min(signed)])


def bind(head,runs,runtime):
    g,c,t,p=runs
    receipt,pin=read(f'fit50/verified/musique/{head}.json')
    need(pin==g['receipt']==t['pin']==p['receipt']==c['receipt'] and receipt['run']==head and
         receipt['rollouts']==512 and receipt['optimizer_steps']==64 and receipt['caps']==[64,32] and
         receipt['runtime']==runtime and not receipt['review'] and receipt['backend']=='trainer_union50',
         'receipt mismatch')
    signal,_=read(f'audit62/signal-musique-{head}.json',p['signal'])
    need(signal['receipt']==pin and signal['head']==head and signal['runtime']==runtime,'signal')
    need(g['shadows']==c['shadows'] and len(g['shadows'])==len(signal['steps'])==8,'shadows')
    shadows=[]
    for j,h in enumerate(g['shadows'],1):
        z,_=read(f'audit50/shadow-musique-{head}-{j}.json',h)
        step=signal['steps'][j-1]
        need(z['step']==j and z['runtime']==runtime and z['head']==head and
             step['shadow']==h and step['union_sha256']==z['union_sha256'] and
             step['summary']==z['source']==receipt['files'][f'results/clean_train/{head}/update_{j}/summary.json'],
             'shadow binding')
        shadows.append(z)
    a=g['summary']
    need(a['hard']==t['cascades'],'cascades')
    ledger(a,c['summary'],t['summary'],p)
    for k in KEYS:
        combine(a[k]['observed'],[z['contrasts'][k] for z in shadows])
        need(a[k]['affected_questions']==sum(z['contrasts'][k]['affected_questions'] for z in shadows),
             'question order')
    return shadows,signal


def verify(docs,k,pooled=None):
    g,c,t,p=docs
    heads={f'{a}-s{i}' for i in range(1,k+1) for a in ARMS}
    for d in docs:
        need(d['dataset']=='musique' and d['training_only'] is True and set(d['runs'])==heads and
             len(d['seeds'])==k and d['runtime']==g['runtime'],'scope')
    need(g['binary_questions']==c['binary_questions']==0 and g['script']==c['parent'],'dataset')
    bound={h:bind(h,[d['runs'][h] for d in docs],g['runtime']) for h in sorted(heads)}
    seed_stats=[]
    merged={key:[[] for _ in range(8)] for key in KEYS}
    for i in range(k):
        group=[f'{a}-s{i+1}' for a in ARMS]
        a,b=g['seeds'][i],c['seeds'][i]
        f,o=a['first'],a['once']
        ledger(f,b['first'],cap=16)
        ledger(o,b['once'],t['seeds'][i])
        for source,d in [(g,a),(c,b)]:
            parts=[source['runs'][h]['summary'] for h in group]
            combine(d['once'],parts,d['first'],questions=True)
        plast=p['seeds'][i]
        combine(plast,[p['runs'][h] for h in group],questions=True)
        for key,j in [(X,'hard_changed'),(Y,'rd_changed')]:
            need(o[key]['affected_questions']==plast['questions'][j],'support per seed')
        rows=[bound[h][0] for h in group]
        need(all(row[0]['contrasts']==rows[0][0]['contrasts'] and
                 row[0]['union_sha256']==rows[0][0]['union_sha256'] for row in rows),'first-step matching')
        ss={}
        for key in KEYS:
            combine(f[key]['observed'],[rows[0][0]['contrasts'][key]])
            blocks=[[row[j]['contrasts'][key] for row in (rows if j else rows[:1])] for j in range(8)]
            for cell,items in zip(merged[key],blocks,strict=True):cell.extend(items)
            ss[key]=concentration(blocks,o[key]['affected_questions'],o[key]['observed'])
        seed_stats.append(ss)
    combine(p['all'],p['seeds'],questions=True)
    combine(p['common_once'],[p['all']],p['first_only'],questions=True)
    for label in ('common_once','all'):
        summary=g[label]
        a=summary['all']
        need(summary['span']==a and summary['binary']['roots']==0,'binary partition')
        ledger(a,c[label],t[label],p[label])
        for d,z in [(g,a),(c,c[label])]:
            parts=[x['once'] for x in d['seeds']] if label=='common_once' else [x['summary'] for x in d['runs'].values()]
            combine(z,parts,questions=True)
        for tag,source in [('deep','deep'),('rescued','any_rescue')]:
            r=summary[tag]
            ledger(r)
            need(r['roots']==r[tag]==a[tag],'condition size')
            if label=='all':
                cells=[s['strata'][source] for _,s in bound.values()]
                for key in KEYS:
                    combine(r[key]['observed'],[x['contrasts'][key] for x in cells])
                    support(r[key]['affected_questions'],[x['contrasts'][key]['affected_questions'] for x in cells])
            for key in KEYS:
                need(r[key]['affected_questions']==g['all'][tag][key]['affected_questions'],'dedup affected')
        for key in (X,Y):
            z=c[label][key]['span']['all']
            need(z['deep_changed']==summary['deep'][key]['observed']['changed'],'depth changes')
        close(p[label]['abs_delta']['hard_deep'],summary['deep'][X]['observed']['sum_abs'])
    for key in KEYS:
        z=g['common_once']['all'][key]
        for field in ('affected_questions','switch_questions'):
            need(z[field]==g['all']['all'][key][field],'dedup support')
        if key!=I:
            for tag,cell in c['common_once'][key]['span'].items():
                need(cell['changed_questions']==c['all'][key]['span'][tag]['changed_questions'],'dedup lexical')
        if pooled is not None:
            pooled[key]=concentration(merged[key],z['affected_questions'],z['observed'])
    return seed_stats


def check_historical(stats,pooled=None):
    ref,_=read('audit73/mass-musique-through-s3.json','0bf1a524d280e05fa4863761166388d946437f1c9d211586652a41f2f8f7602f')
    rows=list(zip(ref['seeds'],stats[:3],strict=True))
    if pooled is not None:rows.append((ref,pooled))
    for seed,row in rows:
        for k,r in row.items():
            known=seed['common_once']['contrasts'][k]
            need(r['affected_questions']==known['affected_questions'],'known coverage')
            lo,hi=r['max_abs_question_share_bounds']
            need(lo-EPS<=known['question']['max_share']<=hi+EPS,'maximum question share')
            lo,hi=r['leave_one_signed_envelope']
            need(lo-EPS<=min(known['leave_one'])<=max(known['leave_one'])<=hi+EPS,'leave-one range')


def difference(now,old):
    """Numerics only. Do not take differences of distinct-question counts."""
    need(set(now)==set(old),'different fields')
    result={}
    for k,v in now.items():
        if k in QUESTIONS:continue
        if type(v) is dict:result[k]=difference(v,old[k])
        else:
            n=v-old[k]
            need(isfinite(n) and (n>=-EPS or k=='sum_signed'),'non-monotone cumulative')
            result[k]=n
    return result


def check_questions(old,now,seed,count):
    lo,hi=bounds(old,now,count)
    need(lo<=seed<=hi,'unsupported addition')
    return dict(seed=seed,union=now,new_to_union=now-old,also_seen_before=seed-(now-old))


def addition(prev,now):
    prefix(prev,now)
    before,clues,_,tree=prev
    g,c,t,p=now
    a,b=g['seeds'][-1]['once'],c['seeds'][-1]['once']
    r=difference(p['common_once'],tree['common_once'])
    # Path summaries under 'seeds' count four copies of the common first batch.
    # Their distinct questions equal those of the de-duplicated seed.
    new_first=difference(p['first_only'],tree['first_only'])
    combine(r,[p['seeds'][-1]],new_first)
    ledger(a,b,t['seeds'][-1],dict(r,questions=p['seeds'][-1]['questions']))
    for j,n in r['counts'].items():
        q=p['seeds'][-1]['questions'][j]
        check_questions(tree['common_once']['questions'][j],p['common_once']['questions'][j],q,n)
    old=before['common_once']
    current=g['common_once']
    combine(current['all'],[old['all'],a],questions=True)
    combine(c['common_once'],[clues['common_once'],b],questions=True)
    out={}
    for k in KEYS:
        z=a[k]
        x,y=old['all'][k],current['all'][k]
        row=dict(signed={f:z[f]['sum_signed'] for f in METRICS},
                 changed=z['observed']['changed'],switched=z['switched'],changed_unchanged_gate=z['fixed_gate']['changed'],
                 support=check_questions(x['affected_questions'],y['affected_questions'],
                                         z['affected_questions'],z['observed']['changed']))
        check_questions(x['switch_questions'],y['switch_questions'],z['switch_questions'],z['switched'])
        if k!=I:
            fixed=b[k]['span']['fixed']
            left=clues['common_once'][k]['span']['fixed']['changed_questions']
            right=c['common_once'][k]['span']['fixed']['changed_questions']
            row['fixed']=dict(total=fixed['n'],changed=fixed['observed']['changed'],
                              signed=fixed['observed']['sum_signed'],
                              support=check_questions(left,right,fixed['changed_questions'],fixed['observed']['changed']))
        out[k]=row
    strata={}
    # The deep and rescued sets may intersect. Do not sum these strata.
    for tag,source in [('deep','deep'),('rescued','any_rescue')]:
        z=difference(current[tag],old[tag])
        need(z['roots']==a[tag],'stratum size')
        if tag=='deep':close(z[X]['observed']['sum_abs'],r['abs_delta']['hard_deep'])
        cells=[read(f'audit62/signal-musique-{h}.json',p['runs'][h]['signal'])[0]['strata'][source]
               for h in sorted(set(p['runs'])-set(tree['runs']))]
        st={}
        for k in KEYS:
            m=z[k]['observed']
            valid(m,z['roots'])
            close(m['sum_signed'],z[k]['gate']['sum_signed']+z[k]['context']['sum_signed'])
            if k!=I and tag=='deep':
                need(m['changed']==b[k]['span']['all']['deep_changed'],'deep changed margin')
            lo,hi=bounds(old[tag][k]['affected_questions'],current[tag][k]['affected_questions'],m['changed'])
            qs=[u['contrasts'][k]['affected_questions'] for u in cells]
            lo=max(lo,max(qs))
            hi=min(hi,sum(qs),a[k]['affected_questions'],p['seeds'][-1]['questions']['hard_deep' if tag=='deep' else 'rescued_roots'])
            need(lo<=hi,'conditional union')
            st[k]=dict(changed=m['changed'],signed=m['sum_signed'],affected_question_bounds=[lo,hi])
        strata[tag]=st
    return dict(path_counts=r['counts'],contrasts=out,conditional=strata)


def main(baseline=False):
    prev,pins=load(3)
    pooled={}
    old_stats=verify(prev,3,pooled)
    check_historical(old_stats,pooled)
    k=3 if baseline else 4
    if baseline:
        stats=old_stats
    else:
        now,pins=load(k)
        prefix(prev,now)
        stats=verify(now,k,pooled)
        need(stats[:-1]==old_stats,'prior bounds changed')
    report=dict(status='checked',scope='Training only. Aggregated credit differences, no new inference. '
                'Bounds assume fixed disjoint 16-question blocks shared across arms and seeds. '
                'No reconstruction of private question identities.',through=k,pins=pins,
                runs=4*k,batches=32*k,batches_common_once=29*k,concentration=stats[-1],pooled_concentration=pooled)
    if not baseline:report['added']=addition(prev,now)
    need(load(k)[1]==pins,'inputs changed')
    return report


if __name__=='__main__':
    need(sys.argv[1:] in ([],['--baseline']),'unknown option')
    try:print(json.dumps(main(bool(sys.argv[1:])),sort_keys=True,allow_nan=False))
    except FileNotFoundError:
        print(json.dumps(dict(status='incomplete')))
        raise SystemExit(2)
