"""Descriptive card volume and fixed-answerer contrasts. No model calls."""
import json
import numpy as np
from check_first import inputs, sample_counts, contrast
_,(live,relay,_,_)=inputs()
W=sample_counts(np.arange(300))
def arm(name):
    keys=[f'{name}-s{i}' for i in (1,2,3)]
    def arr(field,base=False):
        return np.array([[int(r[field]) for r in (relay['runs'][k+'__base__full'] if base
            else live['runs'][k])] for k in keys])
    return {k:arr(k) for k in ('em','accepted_cards','reader_calls','completion_tokens','prompt_tokens','cut')} | {'base':arr('em',True)}
arms={n:arm(n) for n in ['S','F-GS','F-CS']}
def describe(v):
    count=v['accepted_cards']
    assert count.shape==(3,300) and (count<=v['reader_calls']).all()
    return dict(total={k:int(x.sum()) for k,x in v.items()},
                mean=float(count.mean()),median=float(np.median(count)),
                per100calls=float(100*count.sum()/v['reader_calls'].sum()),
                per100tokens=float(100*count.sum()/v['completion_tokens'].sum()))
def paired(x,y):
    d=x['accepted_cards']-y['accepted_cards']
    def summary(mask):
        out=dict(n=int(mask.sum()),questions=int(mask.any(axis=0).sum()))
        for k in ('em','base'):
            p,q=x[k],y[k]
            out[k]=dict(left=int(p[mask].sum()),right=int(q[mask].sum()),net=int((p-q)[mask].sum()),
                        paired_pp=contrast(p-q,W,mask),by_seed=((p-q)*mask).sum(axis=1).tolist())
        return out
    result={'delta_cards':(np.array(contrast(d,W))/100).round(6).tolist()}
    for label,mask in [('more',d>0),('equal',d==0),('fewer',d<0),('at_most',d<=0),('all',d==d)]:
        result[label]=summary(mask)
    for k in ('em','base'):
        assert sum(result[m][k]['net'] for m in ('more','equal','fewer'))==result['all'][k]['net']
    return result
print(json.dumps({'totals':{k:describe(v) for k,v in arms.items()},
  'vs_group':{k:paired(arms[k],arms['F-GS']) for k in ['S','F-CS']}},indent=2))
