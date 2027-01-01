"""Separate development score consumer. No policy, engine or generation imports."""
from pathlib import Path
from collections import defaultdict,Counter
from tempfile import TemporaryDirectory
import sys,hashlib,json,zlib
import paired_events as pe
import project as p
D=Path(__file__).resolve().parent
J=D.parent
sys.path[:0]=[str(J/'relay53'),str(J/'relay52')]
import score53 as s
check=p.check
N=864
B=24

def assignment(keys):
    groups={}
    table={}
    variants=Counter()
    data=[]
    codes=set()
    for key in keys:
        s.old.validate_key(key)
        codes.add(tuple(key['x']+key['y']+key['z']))
        tab=tuple(key['p']+key['q'])
        tid=table.setdefault(tab,len(table))
        spec=tid,key['i']
        q=groups.setdefault(spec,len(groups))
        k=key['kind']
        variant=variants[q,k]
        variants[q,k]+=1
        data.append(dict(question=q,table=tid,codebook=0,kind=k,variant=variant,**{x:key[x] for x in pe.ROLES}))
    check(len(groups)==27 and len(table)==9 and len(codes)==1 and len(data)==N,'wrong development frame')
    check(all(variants[q,k]==(4 if k in ('exclusive','unrelated') else 8)
        for q in range(27) for k in pe.KINDS),'imbalanced frame')
    return data

def merge(frame,protocol,key,rows,static):
    check(set(static)=={'id','edits'} and static['id']==key['id'] and set(static['edits'])==set(pe.SINGLE),
          'incomplete prediction')
    roles={'mediator':(2,key['mediator'],key['mid']),'terminal':(3,key['terminal'],key['answer'])}
    observed={}
    factual=rows['factual']
    posted=[x['reader'] for x in factual['waves'][0]['board']]
    for branch,row in rows.items():
        index={(w['wave'],a['reader']):a for w in row['waves'] for a in w['readers']}
        flags={r:s.old.classify(index.get((n,slot)),gold) for r,(n,slot,gold) in roles.items()}
        observed[branch]=dict(suppressed=row['audit52']['suppressed'],early_stop=len(row['waves'])<=3,**flags)
    orig={(x['wave'],x['reader']):x['value'] for x in factual['waves'][-1]['board']}
    predictions={}
    for tag,edit in static['edits'].items():
        mask=observed[tag]['suppressed']
        check(mask==edit['mask'] and edit['present'] is bool(set(posted)&set(mask)),'altered mask')
        out=predictions[tag]={}
        for m,board in edit['predictions'].items():
            reduced={(n,t):v for n,t,v in board}
            check(len(reduced)==len(board) and all(n in (2,3) and 0<=t<16 and type(v)==str for n,t,v in board),
                 'invalid post')
            events=out[m]={}
            for r,(wave,slot,gold) in roles.items():
                value=reduced.get((wave,slot))
                original=orig.get((wave,slot))
                events[r]=dict(correct=value is not None and s.norm(value)==s.norm(gold),
                               retained=original is not None and original==value)
    return dict(frame,seed=0,protocol=protocol,posted=[key[r] in posted for r in ('primary','backup')],
                actual=observed,static=predictions)

def load(root,anchor):
    meta=p.read(root/'seal.json',anchor)
    parts=meta['parts']
    names=[f'{n:04}-{proto}.json.z' for n in range(0,N,B) for proto in p.SCHEDULES]
    check([f for f,_ in parts]==names and {f.name for f in root.iterdir()}=={'seal.json',*names},'inventory')
    check(meta['scope']=='scripted development only','no real evaluations')
    for name,h in parts:
        path=root/name
        check(path.is_file() and not path.is_symlink() and p.pin(path.read_bytes())==h,'verification before keys')
    return meta

def grade(root,anchor):
    meta=load(root,anchor)
    # The earlier development fixture uses one codebook. No inference or new evaluation labels.
    from prepare import prepare
    with TemporaryDirectory() as t:
        base=Path(t)
        commitment=prepare(base/'views',base/'keys')['commitment']
        smoke=json.loads((J/'relay52/SMOKE.json').read_bytes())
        check(commitment==smoke['commitment'] and commitment['input_sha256']==meta['input'],'wrong input')
        kb=(base/'keys/keys.json').read_bytes()
        check(p.pin(kb)==commitment['keys_sha256'],'wrong keys')
        keys=json.loads(kb)
    frame=assignment(keys)
    plans={proto:dict(protocol=proto,seeds=[0],assignments=frame) for proto in p.SCHEDULES}
    plan_pins={k:pe.digest(v) for k,v in plans.items()}
    stats=defaultdict(list)
    counts=defaultdict(Counter)
    for j,(file,h) in enumerate(meta['parts']):
        proto=p.SCHEDULES[j%2]
        n=(j//2)*B
        blob=(root/file).read_bytes()
        check(p.pin(blob)==h,'changed score input')
        data=json.loads(zlib.decompress(blob))
        rows=data['rows']
        sub=keys[n:n+B]
        result=s.score(rows,sub,protocol=proto)
        check(len(data['static'])==B,'prediction count')
        for tag,part in result['groups']['all']['branches'].items():
            check(part['actual_calls']==data['cost'][tag]['calls'],'charge mismatch')
            counts[proto].update(calls=part['actual_calls'],em=part['counts']['em'])
        for i,current in enumerate(sub):
            stats[proto].append(merge(frame[n+i],proto,current,{tag:rr[i] for tag,rr in rows.items()},data['static'][i]))
    check(load(root,anchor)==meta,'score input changed')
    report=dict(scope='Scripted development. Same codebook across all questions. No model results or intervals.',
                feed=anchor,reference=meta['receipt'],predictions=meta['predictions'],counts=counts,
                program=p.pin(Path(__file__).read_bytes()),frames=plan_pins,results={})
    ref=J/'audit58/events.json'
    check(p.pin(ref.read_bytes())=='46db34ac3eecbfefbb344a5405ea108f678ad0f7324c18a16491a2525a0f66f1','wrong audit')
    prev=json.loads(ref.read_bytes())['results']
    for proto in p.SCHEDULES:
        pin=pe.digest(stats[proto])
        full=pe.summarize(plans[proto],stats[proto],plan_pin=plan_pins[proto],rows_pin=pin,draws=2000,rng_seed=20261231)
        part=report['results'][proto]=dict(events=pin,aggregate=pe.digest(full),kinds={})
        for kind,record in full['by_kind'].items():
            z=record['pooled']
            check(z==record['by_seed']['0'] and z['clusters']==1 and z['questions']==27 and
                  all(c is None for c in z['ci95'].values()),'invalid independence claim')
            reduced=part['kinds'][kind]=dict(assigned=z['assigned'],questions=z['questions'],families=z['clusters'],
                                          events={},repeats={})
            for role in pe.EVENTS:
                reduced['repeats'][role]=[z['counts'][f'{role}.repeat.{label}.disagreement'] for label in ('rerun','sham','same_mask')]
                for tag in pe.SINGLE:
                    prefix=f'{role}.{tag}.'
                    d={k[len(prefix):]:v for k,v in z['counts'].items() if k.startswith(prefix)}
                    old=prev[kind][tag][role]
                    check(d['correct']==old['observed'] and z['assigned']==old['n'],'rule tracking mismatch')
                    for m in pe.METHODS:
                        for metric in ('wrong','false_keep','false_loss'):
                            check(d[f'{m}.{metric}']==old[f'{m}_{metric}'],'static rule mismatch')
                    for left,right in pe.PAIRS:
                        k=f'{left}_vs_{right}'
                        check(d[k+'.gain']==old[k+'_gain'] and d[k+'.disagreement']==old[k+'_disagreement'],'pair mismatch')
                    reduced['events'][role+'.'+tag]=d
        print(proto,pin,counts[proto],flush=True)
    dest=D/'scripted.json'
    if dest.exists():check(p.read(dest,p.digest(report))==report,'preserve previous output')
    else:p.save(dest,report)
    print('checked',p.digest(report))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    grade(Path(sys.argv[1]),sys.argv[2])
