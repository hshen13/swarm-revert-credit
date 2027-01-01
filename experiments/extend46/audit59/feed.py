"""Replay the full scripted execution again after the static predictions are frozen.
No score imports. Hand off branch files only after both schedules verify in full.
"""
import sys,zlib
from pathlib import Path
from dev_run import x,N,B,setup,p

def release(root,ref,results):
    info=p.read(root/'receipt.json',ref)
    p.check(info['development_only'] and info['n']==N and info['batch']==B and info['input']==x.INPUT,'development only')
    facts=p.inventory(root/'facts',info['factual'],info['run'],x.INPUT,N,B)
    preds=p.inventory(root/'pred',results,info['factual'],x.INPUT,N,B)
    args,common,items,pairs=setup()
    handoff=root/'grade'
    handoff.mkdir()
    inventory=[]
    for (fname,fh),(pname,ph),(n,protocol,rows,cost) in zip(facts['parts'],preds['parts'],
                   x.replay(*args,root/'calls',info['run'],**common),strict=True):
        p.check(fname==pname==f'{n:04}-{protocol}.json','wrong order')
        actual=p.read(root/'facts'/fname,fh)
        p.check([p.factual(r,pairs[n+j]) for j,r in enumerate(rows['factual'])]==actual,'projection drift')
        predicted=p.read(root/'pred'/pname,ph)
        buf=zlib.compress(p.raw(dict(rows=rows,static=predicted,cost=cost)),1)
        name=pname+'.z'
        with (handoff/name).open('xb') as dest:dest.write(buf)
        inventory.append([name,p.pin(buf)])
    meta=dict(scope='scripted development only',input=x.INPUT,receipt=ref,predictions=results,parts=inventory)
    print('score input',p.save(handoff/'seal.json',meta))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    release(Path(sys.argv[1]),*sys.argv[2:])
