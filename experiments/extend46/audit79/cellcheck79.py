"""Check crossed eligibility and substitution strata against both margins."""
from math import fsum,isclose,isfinite
from pathlib import Path
from hashlib import sha256

PARTS=('unaffected','cascade_only','same_slots','different_slots','rescue')
MASKS=('fixed_all','readmission_only','depth_only','both')
FIELDS=('n','changed','above','signed','absolute','mean','abs_mean','gate','gate_abs')

def need(z,why):
    if not z:raise ValueError(why)

def close(a,b):
    need(isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),'crossed margin disagreement')

def tally(rows,n=1):
    return {k:fsum(x[k] for x in rows)/(n if k in ('mean','abs_mean','gate','gate_abs') else 1) for k in FIELDS}

def validate_cells(cells):
    out=[]
    for k,v in cells.items():
        part,mode=k.split('|')
        need(part in PARTS and mode in MASKS and set(v)==set(FIELDS),'invalid class')
        need(all(type(x) in (int,float) and isfinite(x) for x in v.values()),'nonfinite')
        need(all(type(v[x]) is int for x in FIELDS[:3]),'not counts')
        need(v['n']>0 and 0<=v['above']<=v['changed']<=v['n'],'counts')
        for key,absolute in [('signed','absolute'),('mean','abs_mean'),('gate','gate_abs')]:
            need(abs(v[key])<=v[absolute]+1e-14,'triangle')
        if mode in MASKS[:2]:need(v['gate_abs']==0,'unswitched gate term')
        if part in PARTS[:2]:need(v['changed']==0,'no interaction expected')
        if not v['changed']:need(v['absolute']==v['abs_mean']==0,'zero support')
        out.append((part,mode,v))
    return out

def verify(cells,row,ref=None):
    decoded=validate_cells(cells)
    def match(seq,t):
        v=tally(seq)
        a=t['obs']
        for k,val in zip(FIELDS,[t['roots'],t['changed'],t['above'],a['sum_signed'],a['sum_abs'],a['mean'],a['abs_mean'],t['gate']['mean'],t['gate']['abs_mean']],strict=True):
            close(v[k],val)
    match(list(cells.values()),row['total'])
    for p in PARTS:match([v for part,_,v in decoded if p==part],row['parts'][p])
    for m in MASKS:match([v for part,mode,v in decoded if part=='same_slots' and mode==m],row['same_mask'][m])
    if ref is not None:
        gates=ref['interaction']
        for z,key in [(True,'changed_gate'),(False,'fixed_gate')]:
            group=tally([v for _,m,v in decoded if (m in MASKS[2:])==z])
            if z:close(group['n'],gates['switched'])
            for k,t in [('changed','changed'),('above','gt_1em3'),('signed','sum_signed'),('absolute','sum_abs')]:
                close(group[k],gates[key][t])
    return {k:dict(v) for k,v in cells.items() if k.split('|')[1] in MASKS[2:] and v['changed']}

def addition(panel,subs):
    need(set(panel)==set().union(*(set(x) for x in subs)),'missing cell')
    for name,item in panel.items():
        v=tally([x[name] for x in subs if name in x],len(subs))
        for k in v:close(item[k],v[k])

def check(data,base,gates,pin):
    d=Path(__file__).resolve().parent
    need(data['additive']==pin and data['script']==base['script'] and data['runtime']==base['runtime']
         and data['dataset']=='musique' and data['training_only'] is True and
         data['source']==sha256((d/'cells79.py').read_bytes()).hexdigest(),'source binding')
    need(set(data['runs'])==set(base['runs'])==set(gates['runs']) and set(data['seeds'])==set('12345'),'incomplete')
    by_arm={h:verify(t,base['runs'][h]['stats'],gates['runs'][h]['summary']) for h,t in data['runs'].items()}
    for seed,t in data['seeds'].items():
        verify(t,base['seeds'][seed])
        part=[x for h,x in data['runs'].items() if h.endswith('-s'+seed)]
        need(len(part)==4,'arm count')
        addition(t,part)
    addition(data['pooled'],list(data['seeds'].values()))
    changed=verify(data['pooled'],base['pooled'],gates['all']['all'])
    return dict(changed=changed,by_arm=by_arm,
                scope='Nonzero interaction with a depth-dependent eligibility mask, by substitution pattern. Training only.')
