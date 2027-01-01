"""Post hoc diagnostic computed after scoring. Run in the study root."""
from pathlib import Path
from compare_restart import read
import json
out={}
for seed in (1,2,3):
    for arm in ('S','F-CS'):
        run=f'{arm}-s{seed}'
        series=[]
        for update in range(1,9):
            base=Path('results/clean_train')/run/f'update_{update}'
            rows=read(base/'rollout.json')['rows']
            assert len(rows)==64
            counts=dict(edits=0, recursive=0, affected_boards=0, extra=0)
            for row in rows:
                cards=row['waves'][-1]['board']
                triggers={(w['wave'],r['reader']):set(r['triggers']) for w in row['waves'] for r in w['readers']}
                parents=[]
                for j,c in enumerate(cards):
                    links=triggers[c['wave'],c['reader']]
                    parents.append({i for i,p in enumerate(cards[:j]) if p['wave']+1==c['wave'] and p['reader']!=c['reader'] and p['value'] in links})
                any_extra=False
                for i in range(len(cards)):
                    gone={i}
                    for j in range(i+1,len(cards)):
                        if parents[j] and parents[j].issubset(gone):gone.add(j)
                    counts['edits']+=1
                    counts['recursive']+=len(gone)>1
                    counts['extra']+=len(gone)-1
                    any_extra |= len(gone)>1
                counts['affected_boards']+=any_extra
            series.append(counts)
        out[run]={k:sum(x[k] for x in series) for k in counts}
        out[run]['initial']=series[0]
    assert out[f'S-s{seed}']['initial']==out[f'F-CS-s{seed}']['initial']
for arm in ('S','F-CS'):
    out[arm]={k:sum(out[f'{arm}-s{seed}'][k] for seed in (1,2,3)) for k in counts}
print(json.dumps(out))
