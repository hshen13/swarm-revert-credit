"""Private offline per-position supplement. No generation, labels or extra readout."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
J=D.parent
sys.path[:0]=[str(D),str(J/'answer57')]
import bound as b
import edges
from bound import digest,check

def sources():
    check(Path(b.__file__).resolve()==J/'answer57/bound.py' and Path(edges.__file__).resolve()==D/'edges.py',
          'wrong supplement modules')
    return digest(dict(base=b.source_hash(),bridge=sha256(Path(__file__).read_bytes()).hexdigest(),
                       edges=sha256((D/'edges.py').read_bytes()).hexdigest()))

class _Slice:
    """One isolated branch of an already verified saved archive."""
    def __init__(self,block,offset):
        self.mode=block['meta']['mode']
        self.at=offset['start']
        self.end=offset['end']
        self.calls=offset['calls']
        self.groups=block['calls']['groups']
        check(0<=self.at<self.end<=len(self.groups),'bad span')
    def generate(self,requests):
        check(self.at<self.end,'extra request group')
        group=self.groups[self.at]
        check(group and len(requests)==len(group),'group size')
        for j,(req,rec) in enumerate(zip(requests,group,strict=True)):
            check(digest(asdict(req))==rec['request'] and rec['group']==self.at
                  and rec['position']==j and rec['episode']==req.episode and rec['action']==req.action
                  and rec['seed']==req.seed,'wrong branch request')
        self.at+=1
        self.calls-=len(group)
        return deepcopy(group)
    def finish(self):
        check(self.at==self.end and self.calls==0,'unconsumed continuation')

def _events(api,view,plan,protocol,rows,block):
    """Internal reconstruction after authenticated replay only."""
    b.paired.validate(plan,protocol)
    check(digest(rows)==block['records_sha256'] and block['meta']['plan']==digest(plan)
          and block['meta']['view']==digest(view) and block['meta']['protocol']==protocol,'mismatched block')
    item=b.paired.bind(api,view)
    offsets=block['proof']['offsets']
    parts={x['branch']:x for x in offsets}
    check(len(parts)==len(offsets) and len(plan)==len(rows)==len(block['proof']['rows']),'partial archive')
    def draw(key,op):
        tape=_Slice(block,parts.pop(key))
        out=op(tape)
        tape.finish()
        return out
    factual=draw('factual',lambda tape:b.live.factual(api,tape,item,plan[0]['rollout'],protocol))
    repeat=draw('repeat',lambda tape:b.live.factual(api,tape,item,plan[0]['rollout'],protocol))
    parents={'factual':factual,'repeat':repeat}
    initial={name:digest(x) for name,x in parents.items()}
    stats=[]
    for j,(pos,row,proof) in enumerate(zip(plan,rows,block['proof']['rows'],strict=True)):
        check(all(row[k]==pos[k] for k in b.paired.KEYS),'changed position')
        w,s=pos['wave'],pos['reader']
        native=proof['native']
        slot=dict(index=j,status=row['status'],counts={})
        branches=parents.copy()
        if row['status']=='posted':
            for name in ('sham','actual'):
                branches[name]=draw(f'{w}/{s}/{name}',lambda tape:b.live.resume(
                    api,tape,item,factual,w,s,protocol,suppress=name=='actual'))
            check(digest(factual)==initial['factual'],'changed factual trajectory')
            edited=b.static.edits(api,item,factual,w,s)
            check(set(edited)==set(b.paired.RULES) and all(x==row['boards'][k] for k,x in edited.items()),
                  'changed static board')
            slot['counts']=edges.audit(factual,branches['sham'],branches['actual'],wave=w,slot=s,rd=edited['RD'])
        else:
            check(row['status'] in ('uncalled','unposted'),'invalid denominator')
        check(set(native)==set(branches),'native branch omissions')
        for key,x in branches.items():
            check(native[key]['sha256']==(initial[key] if key in initial else digest(x)) and
                  b.paired.final(x)==row['boards'][key],'resumed trajectory changed')
        stats.append(slot)
    check(all(k.startswith('read:') or '/read:' in k for k in parts),'unmatched continuation')
    check(digest(factual)==initial['factual'] and digest(repeat)==initial['repeat'],'mutated parents')
    return stats

def replay(tokenizer,settings,sheet,policy_pin,view,plan,p,number,*,saved,seal,source_pin):
    """Real archive path. Store only on the private side until all blocks pass."""
    check(__debug__ and source_pin==sources(),'pin the supplement before replay')
    rows,bill=b.replay(tokenizer,settings,sheet,policy_pin,view,plan,p,number,saved=saved,seal=seal)
    records=_events(b.api_for(settings['root']),view,plan,p,rows,saved['block'])
    check(digest(saved)==seal and source_pin==sources(),'inputs changed during inspection')
    return dict(schema=1,source=source_pin,policy=policy_pin,archive=seal,protocol=p,
                plan=digest(plan),rows=digest(rows),bill=digest(bill),positions=records)
