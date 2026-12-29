"""Read only sealed action tables. Supplement the original, unchanged analysis."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"game"))
import analyze as a

def repeats(task, items):
    train=task.generate("train")
    roles={"A":None,"B":0,"C":0,"D":(),"solo":None}
    masks={}
    for role,ctx in roles.items():
        display=lambda x:task.prompt(x,role,ctx)
        seen=set(map(display,train[::4]))
        masks[role]=np.array([display(x) in seen for x in items[::4]])
    unpack=lambda x:tuple(tuple(x[k]) for k in ("dispatch","records","docks"))
    triples=set(map(unpack,train))
    assert not any(unpack(x) in triples for x in items) and not masks["solo"].any()
    return masks,~np.logical_or.reduce(list(masks.values()))

def row(task,x,base,trained):
    idx=task.route(x)
    truth=task.facts(x,idx)
    y=task.target(x)
    b0,c0=map(lambda r:base[r+str(idx)],'BC')
    b,c=map(lambda r:trained[r+str(idx)],'BC')
    def correct(u,v):
        return a.board(truth[u//2],truth[v//2])
    def comp(u,v): return int(u//2!=v//2)
    rr,oo,ro,orr=(comp(*p) for p in [(b,c),(b0,c0),(b,c0),(b0,c)])
    def decoded(d,u,v): return int(d[correct(u,v)]==y)
    return dict(fields=rr,fields_00=oo,fields_R0=ro,fields_0R=orr,
                interaction=rr+oo-ro-orr, north_true=int(b in truth),south_true=int(c in truth),
                north_L=int(b<2),south_L=int(c<2),
                base_D_RR=decoded(base,b,c),base_D_00=decoded(base,b0,c0),
                current_D_RR=decoded(trained,b,c),current_D_00=decoded(trained,b0,c0),
                fixed_fields=comp(*(trained["fixed"+k+str(idx)] for k in "BC")),
                coverage=int({b,c}==set(truth)))

def run(root):
    digest,raw=a.read_sealed(root)
    import task
    items=task.generate('test')
    main=a.summarize(task,items,raw,digest)
    views,clean=repeats(task,items)
    assert clean.any()
    runs={r:a.index_rows(raw[f"results/{r}.json"]) for group in a.RUNS.values() for r in group}
    results={}
    for arm in a.ARMS:
        data=[[row(task,x,base["out"],t["out"])
               for x,base,t in zip(items,runs["base"],runs[r],strict=True)] for r in a.RUNS[arm]]
        vals={k:np.array([[u[k] for u in seed] for seed in data]).reshape(len(data),64,4).mean(axis=2)
              for k in data[0][0]}
        results[arm]=vals
        for key,ref in [('fields','oracle_complement'),('north_true','oracle_b_true'),
                        ('south_true','oracle_c_true'),('coverage','coverage')]:
            assert vals[key].mean(axis=0).tolist()==main['scores'][arm][ref]['by_block']
    r,c=results['repair'],results['card']
    ref=main['scores']['base']
    y=np.array([[int(t['out'][a.board(*(t['out'][k+str(t['out']['dispatch'])] for k in 'BC'))]==task.target(x))
                 for x,t in zip(items,runs[run],strict=True)] for run in a.RUNS['repair']]).reshape(3,64,4).mean(axis=2)
    assert y.mean(axis=0).tolist()==main['scores']['repair']['em']['by_block']
    contrasts=dict(fields_gain=r['fields']-r['fields_00'],fields_interaction=r['interaction'],
                   gain_corrected_bits_base_receiver=r['base_D_RR']-r['base_D_00'],
                   fields_vs_card=r['fields']-c['fields'],
                   vs_base_direct=y-ref['solo_direct']['by_block'],
                   vs_base_off=y-ref['long_off_em']['by_block'],
                   vs_base_on=y-ref['long_on_em']['by_block'],
                   vs_base_team_fixed=y-ref['fixed']['by_block'])
    rng=np.random.Generator(np.random.PCG64(a.BOOT_SEED))
    draws=rng.integers(64,size=(a.N_RESAMPLES,64))
    tests={k:a.comparison(v,draws,True) for k,v in contrasts.items()}
    assert len(tests)==8
    a.holm(tests)
    filters={'no_display_overlap':clean}
    for name,shape in [('both_full',(2,2)),('partial_B',(1,2)),('partial_C',(2,1))]:
        filters[name]=np.array([(len(x['fields_B']),len(x['fields_C']))==shape for x in items[::4]])
    def subset(mask):
        def estimates(d):
            return {k:float(np.asarray(v['by_block'])[mask].mean()) for k,v in d.items()}
        return dict(n=int(mask.sum()),original=estimates(main['tests']),additional=estimates(tests),
                    behavior={arm:{k:float(v[:,mask].mean()) for k,v in vals.items()}
                        for arm,vals in results.items()})
    return dict(analysis="Exploratory, secondary family of eight. Corrected values are diagnostics only.",
                seal=digest,plan=a.sha(Path(__file__).with_name("PLAN.md").read_bytes()),
                original_tests=main['tests'],tests=tests,original_rule=main['decision'],
                overlap={k:np.flatnonzero(m).tolist() for k,m in views.items()},
                sensitivity={k:subset(v) for k,v in filters.items()},
                behavior={arm:{k:a.description(v) for k,v in vals.items()} for arm,vals in results.items()})

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    report=run(root)
    path=root/"division.json"
    payload=a.pack(report)
    if path.exists(): assert path.read_bytes()==payload
    else:
        with path.open('xb') as f: f.write(payload)
    print("Supplementary diagnostic family",a.sha(payload))
    for k,v in report['tests'].items(): print(k,v['estimate'],v['ci95'],v['p_holm'])
