"""Rebuild the paired estimates used for the whiteboard diagnostic table."""
from check_first import inputs, sample_counts, contrast
import numpy as np
import json
_,(live,relay,_,_)=inputs()
def metrics(arm):
    names=[f'{arm}-s{i}' for i in (1,2,3)]
    def x(k):
        return np.array([[int(r[k]) for r in live['runs'][name]] for name in names])
    def em(a=True,b=True,view='full'):
        return np.array([[int(r['em']) for r in relay['runs']['__'.join([n if a else 'base',n if b else 'base',view])]] for n in names])
    board=em(b=False)
    answerer=em(a=False)
    f=em(view='first')
    full=em()
    return dict(live=x('em'),cut=x('cut'),board=board,answerer=answerer,transfer=board-answerer,
                first=f,full=full,later=full-f,quote=full-em(view='no_quotes'),
                more=x('reader_calls')>16,exact=x('exact_first_wave'),hop=x('hop_first_wave'))
w=sample_counts(np.arange(300))
def rows(a,b):
    x=metrics(a);y=metrics(b)
    def gap(u,v,mask=None):
        m=mask if mask is not None else np.ones((3,300),dtype=bool)
        return [int(m.sum()),int(u[m].sum()),int(v[m].sum()),*contrast(u.astype(int)-v.astype(int),w,m)]
    result={k:gap(x[k],y[k]) for k in ('board','answerer','transfer','first','full','later','quote')}
    unc=(x['cut']+y['cut']==0)
    for k in ('live','board','first','transfer','later'):
        result[k+'_uncut']=gap(x[k],y[k],unc)
    for k in ('exact','hop'):
        left=x[k];right=y[k]
        m=(left!=1)&(right!=1)&x['more']&y['more']
        result[k+'_first']=gap(left==1,right==1)
        result[k+'_later']=gap(left>1,right>1)
        result[k+'_fill']=gap(left>1,right>1,m)
        result[k+'_change']=gap(x['later'],y['later'],m)
        result[k+'_new_correct']=gap((left>1)&(x['later']==1),(right>1)&(y['later']==1),m)
        result[k+'_reversal']=gap((left>1)&(x['later']==-1),(right>1)&(y['later']==-1),m)
        result[k+'_with_fill']=gap((left>1)*x['later'],(right>1)*y['later'],m)
        result[k+'_no_fill']=gap((left==0)*x['later'],(right==0)*y['later'],m)
    return result
print(json.dumps({a:rows(a,'F-GS') for a in ['S','F-CS']},indent=2))
