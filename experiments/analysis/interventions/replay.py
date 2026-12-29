"""Statistical replay from scored observations and aggregate receipts. No model calls."""
from pathlib import Path
from hashlib import sha256
import os,sys,json,numpy as np,math
from collections import Counter
H=Path(__file__).resolve().parent
D=H/'derived'
F=H.parent/'followup'
sys.path[:0]=[str(F),str(H/'residual')]
from summarize import ci
from estimate import audit
if not __debug__:
    raise RuntimeError('Do not disable assertions')
def read(p): return json.loads(p.read_bytes())
def sha(p): return sha256(p.read_bytes()).hexdigest()
def eq(a,b,key='root'):
    if isinstance(b,dict):
        assert set(a)==set(b),key
        for k in a: eq(a[k],b[k],key+'.'+k)
    elif isinstance(b,list):
        for x,y in zip(a,b,strict=True): eq(x,y,key)
    elif isinstance(b,float):
        assert math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),(key,a,b)
    else:
        assert a==b,(key,a,b)
o=read(F/'observations.json')
clusters=o['clusters']
assert len(clusters)==300 and len(set(clusters))==164
seeds=(1,2,3)
modes=('direct-512','default-1024','default-8192','thinking-8192')
n=300
def inputs(k): return (read(D/f'{k}_observations.json'),read(D/f'{k}_summary.json'))
def interval(x,c):
    assert len(x)==n
    return dict(pp=100*float(np.mean(x)),ci_pp=[100*y for y in ci(x)],cluster_pp=[100*y for y in ci(x,c)],
                wins=int(np.sum(x>0)),losses=int(np.sum(x<0)))
def summarize(data):
    assert len(data) in (1,3) and all(len(run)==n for run in data)
    cols=['em','f1','cut','parsable','prompt_tokens','completion_tokens']
    if 'calls' in data[0][0]: cols.extend(['calls','cached_prompt_tokens','wall_seconds_per_item'])
    ans={k:float(np.mean([row[k] for run in data for row in run])) for k in cols}
    ans['correct_counts']=[sum(row['em'] for row in run) for run in data]
    if 'exact_first_wave' in data[0][0]:
        wave=np.array([[r['exact_first_wave'] for r in run] for run in data])
        ans.update(first=float(np.mean(wave==1)),ever=float(np.mean(wave>0)))
    return ans
def vec(data):
    return np.mean([[q['em'] for q in run] for run in data],axis=0)

def team(k):
    aligned,ref=inputs(k)
    out={}
    oldruns=o['runs']
    by={a:[oldruns[a+'-s'+str(i)] for i in seeds] for a in ('S','F-CS','F-GS')}
    by['base']=[oldruns['base']]
    if k=='gate':
        out['receipt']=read(D/'closure-check-02.json')['seal']
        by['F-GP']=[aligned[f'F-GP-s{i}'] for i in seeds]
        comparisons=[('F-GP','F-GS'),('F-CS','F-GP'),('S','F-GP'),('S','F-CS')]
        assert len(aligned)==3
    else:
        assert k=='solo' and len(aligned)==12
        out['receipt']=read(D/'closure-check-03.json')['seal']
        comparisons=[]
        for mode in modes:
            tag='solo-'+mode
            by[tag]=[aligned[f'RLOO-s{i}-{mode}'] for i in seeds]
            by[mode]=[oldruns[mode]]
            comparisons.extend([(tag,mode)]+[(a,tag) for a in ('S','F-CS','F-GS')])
    assert all(len(rows)==300 for rows in aligned.values())
    out['means']={a:summarize(b) for a,b in by.items()}
    out['contrasts']={a+' - '+b:interval(vec(by[a])-vec(by[b]),clusters) for a,b in comparisons}
    eq(out,ref)
    print(k,len(aligned)*n,'rows,',len(comparisons),'paired contrasts checked')
    for name,c in out['contrasts'].items():
        print(f"  {name} {c['pp']:+.2f} pp [{c['ci_pp'][0]:.2f}, {c['ci_pp'][1]:.2f}]")

def relay():
    m,ref=inputs('relay')
    out={'receipt':read(D/'closure-check-01.json')['relay']['receipt']}
    assert m['total']==17400 and len(m['runs'])==58 and all(len(v)==n for v in m['runs'].values())
    cells=m['runs']
    out['means']={};out['contrasts']={}
    for a in ['base','F-GS','F-CS','S']:
        heads=[a] if a=='base' else [a+'-s'+str(i) for i in seeds]
        use={v:[cells[f'{h}__{h}__{v}'] for h in heads] for v in ('first','full','no_quotes','empty')}
        if a!='base':
            use.update(base_writer=[cells[f'base__{h}__full'] for h in heads],
                       base_answerer=[cells[f'{h}__base__full'] for h in heads])
        out['means'][a]={v:summarize(y) for v,y in use.items()}
        x={v:vec(y) for v,y in use.items()}
        dlt={'full - '+v:interval(x['full']-z,clusters) for v,z in x.items() if v!='full'}
        if a!='base':
            for v in ('base_writer','base_answerer'): dlt[v+' - base']=interval(x[v]-base_em,clusters)
            dlt['interaction']=interval(np.rint(3*(x['full']-x['base_writer']-x['base_answerer']+base_em))/3,clusters)
        else: base_em=x['full']
        out['contrasts'][a]=dlt

    eq(out,ref)
    print('relay:',m['total'],'rows, all 58 cells and paired contrasts checked')

def residual():
    rows,ref=inputs('residual')
    col=lambda k:np.array([r[k] for r in rows])
    assert len(rows)==600 and np.array_equal(col('index'),np.arange(600))
    out={'receipt':read(D/'closure-check-01.json')['residual']['receipt'],
         'any_reinsertion':int(np.sum(col('reinsertions')>0)),
         'cut':col('cut').sum(0).tolist(),'unparsable':col('unparsable').sum(0).tolist()}
    for name,label in [('question','question'),('support','cluster')]:
        out[name]=audit(col(label),col('dup')==1,col('edit_credit'),col('rerun_credits'),col('repair_credit'))
    eq(out,ref)
    print('residual: 600 cards, 2400 reruns, both clusterings and sampling errors checked')
    # Added after scoring. The first offset reuses the factual sampling seed.
    changed=col('edit_em')!=col('repair_em')
    assert changed.sum()==17 and (col('wave')==1).sum()==539
    assert (col('removed')>1).sum()==30 and np.all(col('removed')[changed]==1)
    assert np.all(col('wave')[changed]==1) and col('repair_em')[changed].sum()==16
    y=col('rerun_em')[:,1:].mean(1)
    x=(col('edit_em')-y)**2
    z=(col('repair_em')-y)**2
    eq([x.mean(),z.mean()],[0.038148148148148146,0.020925925925925924])
    print('Post hoc check omitting offset zero, MSE:',float(x.mean()),'->',float(z.mean()))
    for name in ('question','cluster'):
        _,ids=np.unique(col(name),return_inverse=True)
        count=np.bincount(ids)
        total=np.bincount(ids,weights=z-x)
        order=np.random.default_rng(20261224).integers(len(count),size=(10000,len(count)))
        ci=np.quantile(total[order].sum(1)/count[order].sum(1),[.025,.975])
        print(name,'paired change',float((z-x).mean()),ci)

def worlds():
    obs,ref=inputs('mechanism')
    assert ref['block_scores_sha256']==sha(D/'mechanism_observations.json')
    assert obs['seal_sha256']==ref['seal_sha256']==read(D/'closure-check-01.json')['mechanism']['receipt']
    FITTED=('S','F-GS','F-CS')
    by_arm=obs['by_arm']
    assert len(by_arm)==10 and len(set(obs['block_ids']))==64
    assert all(len(rows)==64 for rows in by_arm.values())
    SEED=20261224
    names = list(by_arm["base"][0])
    data = {a: {m: np.array([b[m] for b in rows], dtype=float) for m in names}
            for a, rows in by_arm.items()}
    for arm in FITTED:
        data[arm] = {m: sum(data[f"{arm}-s{i}"][m] for i in range(1, 4)) / 3 for m in names}
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(64, size=(10000, 64), dtype=np.int64)

    def contrast(d):
        lo, hi = np.quantile(d[idx].mean(axis=1), [.025, .975], method="linear")
        return [float(100 * d.mean()), float(100 * lo), float(100 * hi)]

    differences = {}
    for arm in ("base", *FITTED):
        for control in ("blind", "rotated", "oracle", "full", "swapped_sender"):
            differences[f"{arm} relay - {control}"] = contrast(data[arm]["relay.em"] -
                                                                 data[arm][control + ".em"])
    for a, b in [("S", "F-CS"), ("S", "F-GS"), ("F-CS", "F-GS"), ("S", "base")]:
        for metric in ("relay.em", "sender.correct", "oracle.em", "full.em",
                       "relay.target_pair_both_correct", "relay.nuisance_pair_both_correct"):
            differences[f"{a} - {b} {metric}"] = contrast(data[a][metric] - data[b][metric])

    eq({arm:{m:float(x.mean()) for m,x in vals.items()} for arm,vals in data.items()},ref['means'])
    eq(differences,ref['paired_pp'])
    banks=ref['physical_bank_costs']
    assert set(banks)==set(by_arm)
    for bank in banks.values():
        assert {k:b['calls'] for k,b in bank.items()}=={'sender':512,'receiver':320,'full':512}
    print('worlds: 640 model-block records,',len(differences),'paired contrasts checked')

def leases():
    rows=[]
    for name,c in read(D/'closure-check-01.json').items():
        assert c['seal_s']<c['scores_s']
        for start,stop,duration in c['leases']:
            rows.append((start,stop,duration,name,0))
    for x in ('02','03'):
        z=read(D/f'closure-check-{x}.json')
        assert all(r['generation_s']<z['seal_s']<r['scoring_s'] for r in z['arms'].values())
        for kind,tag,start,stop,duration,*extra in z['leases']:
            rc=extra[0] if extra else 0
            assert rc in (0,124,137)
            rows.append((start,stop,duration,('gate' if x=='02' else 'solo')+' '+kind,rc))
    rows.sort()
    assert all(t>0 and a+t==b for a,b,t,k,rc in rows)
    assert all(earlier[1]<=later[0] for earlier,later in zip(rows,rows[1:]))
    total=Counter()
    for a,b,t,k,rc in rows: total[k]+=t
    print('Reservation seconds, including partial leases:',dict(total))
    print(len(rows),'nonoverlapping holds,',sum(total.values()),'seconds,',sum(r[-1]!=0 for r in rows),'interrupted leases')

if __name__=='__main__':
    for module in ('gate','solo'):
        team(module)
    relay()
    residual()
    worlds()
    leases()
