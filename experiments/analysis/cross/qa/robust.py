"""Pre-outcome overlap filters and post-seal sensitivity to repeated evidence and parser choice."""
from pathlib import Path
import json,sys,re,hashlib,gzip
from collections import Counter
import numpy as np
from analyze import resampling,estimate,exact,holm
D=Path(__file__).resolve().parent
SRC=D.parent.parent
sys.path.insert(0,str(SRC/'rounds/clean_qa_20261221/split'))
from clusters import normalize,groups
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    b=(json.dumps(x,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    if p.is_file():assert p.read_bytes()==b
    else:p.write_bytes(b)
def overlap(ds):
    items=read(D/'inputs'/ds/'items.json')
    support=read(D/'inputs'/ds/'clusters.json')
    flags=read(D/'inputs'/ds/'sensitivity.json')
    clean=[not (u or v) for u,v in zip(flags['8'],flags['titles'],strict=True)]
    allg=groups([{normalize(z.split('\n',1)[1]) for z in item['evidence']} for item in items])
    def summary(g):
        count=Counter(g)
        return dict(n=len(count),max=max(count.values()))
    out=dict(total=len(items),kept=sum(clean),support=summary(support),all_evidence=summary(allg),script=sha(Path(__file__)))
    print(ds,out)
    save(D/(ds+'-robust-plan.json'),out)
    return support,allg,clean
def summary(ds,pre):
    from verify_runs import parse,normalized
    import pyarrow.parquet as pq
    out=D/'out'
    assert (out/'sealed.json').exists() and (out/'receipt.json').exists()
    metric=out/(ds+'.json')
    assert sha(metric)==read(out/'receipt.json')['metrics'][ds]
    m=read(metric)
    support,allg,clean=pre
    assert m['clusters']==support
    scored=m['rows']+m['baselines']
    keys=[(a,k) for a in ('S','F-CS','F-GS') for k in ('live','full','head','own','firstwave','matched')]+[('base','live'),('Solo','long')]
    ns=lambda a:1 if a=='base' else 3
    def matrix(a,k,metric):
        rows=[x for x in scored if x['arm']==a and (x['k']>0 if k=='matched' else x['rule']==k)]
        assert len(rows)==ns(a)*300*(16 if k=='matched' else 1)
        bank=np.zeros((ns(a),300),dtype=np.int64)
        for x in rows:bank[max(0,x['seed']-1),x['item']]+=x[metric]
        return bank
    result={}
    z={key:matrix(*key,'em') for key in keys}
    for mode,g,mask in [('strict_support',support,clean),('all_evidence',allg,[True]*300),('support',support,[True]*300)]:
        labels=np.unique(np.array(g)[mask],return_inverse=True)[1]
        boot=resampling(labels)
        avg={}
        for (a,k),mat in z.items():
            v=mat[:,mask]
            avg[a+'_'+k]=dict(n=int(v.size)*(16 if k=='matched' else 1),correct=int(v.sum()))
        gaps=[]
        for a,b in [('S','F-GS'),('F-CS','F-GS'),('S','F-CS'),('S','Solo'),('F-CS','Solo')]:
            for k in (('live',) if b=='Solo' else ('live','full','matched','transfer','attenuation')):
                def target(a):
                    if a=='Solo':return z[a,'long']
                    if k=='transfer':return z[a,'full']-z[a,'head']
                    if k=='attenuation':return 16*z[a,'full']-z[a,'matched']
                    return z[a,k]
                delta=(target(a)-target(b))[:,mask]
                v,s=estimate(delta[None],labels,boot,100/(16 if k in ('matched','attenuation') else 1))
                gaps.append(dict(left=a,right=b,condition=k,**v))
        result[mode]=dict(scores=avg,n_clusters=len(set(labels)),gaps=gaps)
    # Same extraction applied to recorded live outputs from both architectures.
    path=(Path(__import__('os').environ['EWR_HUB'])/'datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet') if ds=='hotpot' else SRC/'data/raw/2wiki/dev.parquet'
    assert sha(path)==read(D/'inputs'/ds/'receipt.json')['source']
    col='id' if ds=='hotpot' else '_id'
    labels={ds+':'+x[col]:normalized(x['answer']) for x in pq.read_table(path,columns=[col,'answer']).to_pylist()}
    with gzip.open(out/(ds+'.pred.gz')) as f:preds=json.load(f)
    assert len(preds)==60900
    alt={}
    for a in ('S','F-CS','F-GS','base','Solo'):
        common=[(c['problem'],parse(c['text'])) for v,c in preds if v['arm']==a and v['rule'] in ('live','long')]
        assert len(common)==300*ns(a)
        alt[a]=dict(n=len(common),parsed=sum(x is not None for _,x in common),correct=sum(x is not None and normalized(x)==labels[i] for i,x in common))
    result['common_parser']=alt
    return result

if __name__=='__main__':
    mode=sys.argv[1]
    pre={ds:overlap(ds) for ds in ('hotpot','wiki')}
    if mode=='score':
        assert (D/'out/summary.json').exists()
        save(D/'out/robust.json',{k:summary(k,v) for k,v in pre.items()})
    else:assert mode=='plan'
