"""Check sensitivity of paired EM to output truncation. Exploratory, no new grading."""
from pathlib import Path
import json,hashlib
J=Path.cwd()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
expected='3060aab64af5d6e057cf544d729a26ca7638895ee7d40b3efe55e6564236dfe3'
assert __debug__ and sha(J/'finished.sha256')==expected
files={p:h for h,p in [line.split('  ') for line in (J/'finished.sha256').read_text().splitlines()]}
assert all(sha(J/n)==h for n,h in files.items())
grid={'first','recent','bm25','random'}
methods=['S','F-CS','Posted','F-GS']
result={'source':expected,'definition':'Counterfactual range treats every cut slot as unknown, keeping non-cut outputs fixed. Loose, non-probabilistic. Common complete-case subsets are selected on outcomes. Never substitute for the main results.'}
for key in ['replay','extra']:
    data=read(J/key/'out/metrics.json')
    rows={}
    for r in data['rows']:
        if r['rule'] not in grid|{'full','empty'}:continue
        k=r['rule'],r['k'],r['item'],r['seed']
        assert r['arm'] not in rows.setdefault(k,{}) and r['em'] in (0,1)
        rows[k][r['arm']]=r
    assert len(rows)==16200 and all(set(v)==set(methods) for v in rows.values())
    assert all(len({r['cards'] for r in v.values()})==1 for k,v in rows.items() if k[0] in grid)
    assert all(len({(r['em'],r['cut'],r['parsable']) for r in v.values()})==1 for k,v in rows.items() if k[0]=='empty')
    out=result[key]={}
    for name in ['full','matched','k1','k2','k4','k8']:
        pairs=[x for (rule,k,_,_),x in rows.items() if (rule in grid and name in ('matched','k'+str(k))) or (name==rule=='full')]
        n=len(pairs)
        assert n=={'full':900,'matched':14400}.get(name,3600)
        def counts(group):
            return dict(n=len(group),correct={a:sum(int(x[a]['em']) for x in group) for a in methods})
        def always(x,a):return int(x[a]['em'] and not x[a]['cut'])
        def possible(x,a):return int(x[a]['em'] or x[a]['cut'])
        record=out[name]=dict(all=counts(pairs),both_not_cut=counts([x for x in pairs if not (x['S']['cut'] or x['F-CS']['cut'])]),
            all_not_cut=counts([x for x in pairs if not any(r['cut'] for r in x.values())]),
            both_parse=counts([x for x in pairs if x['S']['parsable'] and x['F-CS']['parsable']]),
            lower=sum(always(x,'S')-possible(x,'F-CS') for x in pairs),upper=sum(possible(x,'S')-always(x,'F-CS') for x in pairs),
            cut={a:sum(int(x[a]['cut']) for x in pairs) for a in methods},
            cut_hits={a:sum(int(x[a]['cut'] and x[a]['em']) for x in pairs) for a in methods})
        print(key,name,n,record['lower'],record['upper'],record['both_not_cut'])
dest=J/'checks/limits47.json'
if dest.exists():assert read(dest)==result
else:
    with dest.open('x') as f: json.dump(result,f,indent=2,sort_keys=True)
print('verified',sha(dest))
