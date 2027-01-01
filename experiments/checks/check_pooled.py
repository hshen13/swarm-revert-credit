"""Offline paired tests. Usage: python check_pooled.py EWR-software.zip [NEW.json]."""
from pathlib import Path
import json,hashlib,sys,zipfile,math
from fractions import Fraction
if not __debug__ or len(sys.argv) not in (2, 3):
    raise SystemExit("Run python -B check_pooled.py EWR-software.zip [NEW.json] with assertions enabled.")
f = Path(sys.argv[1])
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha(f.read_bytes())=='ce3f8e364654c017b610dfccc314118ab53af889506c8019f5a7f59f1d7290cf'
with zipfile.ZipFile(f) as z:
    m,h,t=[json.loads(z.read(n)) for n in ('matched/out/summary.json','cross/qa/out/summary.json','cross/qa/qa36/summary.json')]
M={'musique':m,**h['datasets'],**{k+'_target':v for k,v in t['datasets'].items()}}
def holm(rows,original=True):
    result={};peak=Fraction(0)
    for i,r in enumerate(sorted(rows,key=lambda x:Fraction(x['exact_p']))):
        p=Fraction(r['exact_p'])
        assert abs(float(p)-r['p_two_sided'])<1e-12
        peak=max(peak,min(Fraction(1),p*(len(rows)-i)))
        if original:assert abs(float(peak)-r['p_holm'])<1e-12
        result[id(r)]=float(peak)
    return result
def sign_test(r,nc):
    # Integer coefficients count the ways of signing each tied cluster sum.
    hist={int(k):v for k,v in r['absolute_cluster_counts'].items()}
    assert sum(hist.values())==nc
    a=[1]
    for shift,n in hist.items():
        if not shift: continue
        for j in range(n):
            b=a+[0]*shift
            for i,c in enumerate(a):b[i+shift]+=c
            a=b
    mass=sum(a);assert mass==2**(nc-hist.get(0,0))
    cut=abs(r['em_numerator'])
    assert cut<len(a) and (len(a)-1-cut)%2==0
    p=Fraction(sum(v for i,v in enumerate(a) if abs(2*i-len(a)+1)>=cut),mass)
    assert p==Fraction(r['exact_p'])
for phase in (['musique'],['hotpot','wiki'],['hotpot_target','wiki_target']):
    for key in ['grid','primary']:
        test=[r for d in phase for r in M[d][key]]
        assert len(test)==(48*len(phase) if key=='grid' else 6*len(phase)**2)
        holm(test)
        for d in phase:
            if d!='musique':
                for r in M[d][key]:sign_test(r,M[d]['n_clusters'])
all_grid=[r for v in M.values() for r in v['grid']]
all_agg=[r for v in M.values() for r in v['primary']]
assert len(all_grid)==240 and len(all_agg)==54
sens=holm(all_grid,False)
frozen=holm([r for d in ('musique','hotpot','wiki') for r in M[d]['primary']],False)
assert len(frozen) == 30
out={}
for d,v in M.items():
    g=[r for r in v['grid'] if (r['left'],r['right'])==('S','F-CS')]
    assert len(g)==16 and set((r['rule'],r['k']) for r in g)=={(rule,k) for rule in ('first','recent','random','bm25') for k in (1,2,4,8)}
    g0,=[r for r in g if r['rule']=='first' and r['k']==8]
    g1,=[r for r in v['primary'] if (r['left'],r['right'],r['rule'])==('S','F-CS','average')]
    assert sum(r['em_numerator'] for r in g)==g1['em_numerator']
    assert all(sum(r['em_numerator_per_seed'][i] for r in g)==n for i,n in enumerate(g1['em_numerator_per_seed']))
    a={'settings_won':sum(r['em_numerator']>0 for r in g)}
    for key,r in [('first8',g0),('mean16',g1)]:
        levels={u['arm']:u for u in v['means']+v['pooled_means'] if u['rule']==r['rule'] and u['k']==r['k']}
        assert len(levels)==3 and len(set(u['cards_total'] for u in levels.values()))==1
        assert levels['S']['correct']-levels['F-CS']['correct']==r['em_numerator']==sum(r['em_numerator_per_seed'])
        assert all(u['n']==r['em_denominator']==(900 if key=='first8' else 14400) for u in levels.values())
        a[key]=dict(correct={k:u['correct'] for k,u in levels.items()},denominator=r['em_denominator'],cards=levels['S']['cards_mean'],seed_net=r['em_numerator_per_seed'],pp=r['em_pp'],p_holm=r['p_holm'],p_raw=r['p_two_sided'],p_grid240=sens.get(id(r)),p_frozen30=frozen.get(id(r)))
    out[d]=a
    print(d,a['settings_won'],a['first8']['seed_net'],a['first8']['p_grid240'],a['mean16']['seed_net'],a['mean16']['p_frozen30'])
for d in ('hotpot','wiki'):
    assert out[d]['first8']['p_grid240']<.05 and all(i>0 for i in out[d]['first8']['seed_net'])
common=[(a['rule'],a['k']) for a in M['hotpot']['grid'] if (a['left'],a['right'])==('S','F-CS') and a['em_numerator']>0 and sens[id(a)]<.05 and any((b['rule'],b['k'],b['left'],b['right'])==(a['rule'],a['k'],'S','F-CS') and b['em_numerator']>0 and sens[id(b)]<.05 for b in M['wiki']['grid'])]
print('common settings',common)
out['scope']='Exploratory. Family sizes 48, 96 and 96 by regime for grid cells. A separate sensitivity analysis uses all 240. No individual raw texts, no new training. Seeds reused.'
s=json.dumps(out,indent=2,sort_keys=True)+'\n'
if len(sys.argv) == 3:
    with Path(sys.argv[2]).open("x", encoding="utf8", newline="\n") as fp:
        fp.write(s)
print("PASS. Checked the individual (240) and frozen aggregate (30) test families.")
