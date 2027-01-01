"""Secondary event errors for preassigned relay readers. Local scoring side only.
Development fixtures use rule responses. Never infer event accuracy from board size.
"""
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import os,json,sys,hashlib,zlib,subprocess
from shallow import one_wave,old,J,D,sha
from score import norm
METHODS=('card','one','hard','R0','RD')
PAIRS=(('one','hard'),('hard','RD'),('R0','RD'))
BRANCH=('drop_primary','drop_backup','drop_first_accepted')

def event(board,wave,reader,gold):
    found=[x for x in board if x['reader']==reader and x['wave']==wave]
    if len(found)>1 or not norm(gold):raise ValueError('wrong event input')
    return bool(found and norm(found[0]['value'])==norm(gold))

def count(boards,actual,key,role):
    if set(boards)!=set(METHODS):raise ValueError('incomplete rules')
    wave,target={'mediator':(2,'mid'),'terminal':(3,'answer')}[role]
    args=wave,key[role],key[target]
    y=event(actual,*args)
    guesses={name:event(b,*args) for name,b in boards.items()}
    c=Counter(n=1,observed=int(y))
    for name,h in guesses.items():
        c[name+'_false_keep']+=int(h and not y)
        c[name+'_false_loss']+=int(y and not h)
        c[name+'_wrong']+=int(h!=y)
    for a,b in PAIRS:
        delta=c[a+'_wrong']-c[b+'_wrong']
        if abs(delta)!=int(guesses[a]!=guesses[b]):raise ValueError('binary comparison drift')
        c[a+'_vs_'+b+'_gain']+=delta
        c[a+'_vs_'+b+'_disagreement']+=abs(delta)
    return c

def predict(pub,results,seal,path):
    # Development archives package all branches together. Only factual fields enter the predictors.
    ns,v=old.pinned()
    api=old.frozen(old.ROOT)
    index=old.read_bytes(results/'seal.json',seal)['index']
    spec=json.loads((pub/'input.json').read_bytes())
    views=old.read_bytes(pub/'views.json',spec['views'])
    pairs=old.read_bytes(pub/'routing.json',spec['routing'])
    with path.open('xb') as f:
        for batch in index:
            n=batch['start']
            raw=zlib.decompress((results/f'{n:04}.z').read_bytes())
            assert hashlib.sha256(raw).hexdigest()==batch['sha256']
            facts=json.loads(raw)['factual']
            for i,r in enumerate(facts,n):
                obj=old.bind(api.TaskInput,views[i],pairs[i])
                assert r['problem']==obj.id
                board=r['waves'][-1]['board']
                roots={x['reader']:j for j,x in enumerate(board) if x['wave']==1}
                pair=pairs[i]["pair"]
                assert len(pair)==2 and len(set(pair))==2
                first=next((x for x in roots if x in pair),None)
                static={}
                for name,slot in zip(BRANCH,[*pair,first],strict=True):
                    k=roots.get(slot)
                    methods=old.compare(ns,v,obj,r,k)
                    methods['one']=one_wave(r,k)
                    static[name]={'masks':[] if slot is None else [slot],'boards':methods}
                f.write((json.dumps([i,obj.id,static],sort_keys=True,separators=(',',':'))+'\n').encode())
    return sha(path)

def grade(private,results,seal,path,pin):
    assert sha(path)==pin
    keys=json.loads((private/'keys.json').read_bytes())
    index=old.read_bytes(results/'seal.json',seal)['index']
    out=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    seen=0
    with path.open('rb') as f:
        for batch in index:
            n=batch['start']
            raw=zlib.decompress((results/f'{n:04}.z').read_bytes())
            assert n==seen and hashlib.sha256(raw).hexdigest()==batch['sha256']
            rows=json.loads(raw)
            for k,r in enumerate(rows['factual']):
                i,q,record=json.loads(f.readline())
                a=keys[i]
                assert i==seen and q==a['id']==r['problem']
                seen+=1
                for name in BRANCH:
                    x=rows[name][k]
                    assert x['problem']==q and record[name]['masks']==x['audit52']['suppressed']
                    for role in ('terminal','mediator'):
                        out[a['kind']][name][role].update(count(record[name]['boards'],x['waves'][-1]['board'],a,role))
        assert seen==len(keys)==864 and not f.read(1) and sha(path)==pin
    return out

def main():
    assert __debug__
    with TemporaryDirectory() as t:
        pub,priv,results,path=(Path(t)/k for k in ('inputs','keys','output','predictions'))
        commit=old.prepare(pub,priv)['commitment']
        seal=subprocess.check_output([sys.executable,'-B',str(J/'relay52/scripted.py'),str(pub),str(results),
                                     commit['input_sha256']],text=True,cwd=pub).strip()
        ref=old.read_bytes(J/'relay52/SMOKE.json','d772d29bcd2d0a7d4daaca5c925dccf1b829b5a565b75153e188c4da712f69da')
        assert seal==ref['seal']
        pin=predict(pub,results,seal,path)
        assert old.grade(results,seal,priv,commit)==ref['counts']
        data=grade(priv,results,seal,path,pin)
    for k in sorted(data):
        print(k,[(r,[data[k]['drop_primary'][r][a+'_wrong'] for a in METHODS]) for r in ('mediator','terminal')])
    out=dict(scope='Secondary events in scripted development, no language-model calls or test labels.',
        results=data,seal=seal,prediction_hash=pin,script=sha(Path(__file__)),plan=sha(D/'DEPTH_PLAN_zh.md'))
    raw=(json.dumps(out,sort_keys=True,indent=2)+'\n').encode()
    dest=D/'events.json'
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as f:f.write(raw)
    print(sha(dest))
if __name__=='__main__':main()
