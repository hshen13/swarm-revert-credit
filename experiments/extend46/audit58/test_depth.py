"""Exhaustive synthetic DAG regression. No model or data."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib,json,sys
from shallow import old,one_wave
from paths import dependents,sha
D=Path(__file__).resolve().parent

def run():
    assert __debug__
    _,v=old.pinned()
    def make(same_id,collision,patterns):
        cards=[]
        waves=[]
        edges={}
        for t in (1,2,3):
            who=[2*(t-1)+k if not same_id else (t-1+k)%3 for k in [0,1]]
            wave=dict(wave=t,readers=[])
            for k,reader in enumerate(who):
                parents=[] if t==1 else [z['value'] for j,z in enumerate(cards[2*t-4:2*t-2])
                             if patterns[2*t-4+k]&(1<<j) and z['reader']!=reader]
                values=list(dict.fromkeys(parents))
                wave['readers'].append(dict(reader=reader,triggers=values))
                edges[t,reader]=values
                cards.append(dict(wave=t,reader=reader,value=str(t*10+(0 if collision else k))))
            waves.append(wave)
        wave['board']=cards
        return dict(waves=waves),cards,edges

    counts=Counter()
    for same,collision,pat in product((True,False),(True,False),product(range(4),repeat=4)):
        row,b,edges=make(same,collision,pat)
        cuts=dependents(b,row['waves'])
        assert one_wave(row,None)==b
        for i,x in enumerate(b):
            hard,_=v.edit(b,edges,i,True)
            assert hard==[y for j,y in enumerate(b) if j!=i and j not in cuts[i]]
            shallow=one_wave(row,i)
            assert shallow==[y for y in b if y in hard or y['wave']>x['wave']+1]
            counts.update(roots=1,deep=hard!=shallow,shallow_removed=len(shallow)<len(b)-1)
        counts['cases']+=1
    assert counts['cases']==1024 and counts['roots']==6144 and 0<counts['deep']<counts['shallow_removed']
    return counts

if __name__=='__main__':
    r=run()
    print('synthetic DAG unit checks',dict(r))
