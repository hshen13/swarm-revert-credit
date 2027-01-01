"""Run a synthetic development-only replay. No keys, test inputs or model.
Usage: python -B audit59/dev_run.py run|static <unique scratch directory>.
"""
import json,sys
from pathlib import Path
import project as p
D=Path(__file__).resolve().parent
J=D.parent
sys.path[:0]=[str(J/name) for name in ('relay53','relay51','audit50')]
import execute53 as x
from test_fixture import frozen,ROOT
from check_native53 import Simulated
import test_engine53 as stub
from routing import pinned
import predict59
N,B=864,24
class Toy(stub.Tokenizer):
    def encode(self,s,add_special_tokens=False):
        if add_special_tokens:raise ValueError('unsupported')
        return list(map(ord,s))
def setup():
    api=frozen(ROOT)
    tok=Toy()
    items,pairs=x.assignments(api)
    return (api,tok,stub.STOPS,'base',(32,16)),dict(stack=dict(scripted=True,tokenizer="offline-toy"),n=N,batch=B),items,pairs

def generate(root):
    args,common,items,pairs=setup()
    root.mkdir()
    out=root/'calls'
    seal=x.run(*args,Simulated(args[1],args[2],args[3]),out,**common)
    print('simulated sealed',seal,flush=True)
    stream=x.replay(*args,out,seal,**common)
    fact=p.commit(root/'facts',stream,items,pairs,run_seal=seal,view_pin=x.INPUT,batch=B)
    anchor=dict(development_only=True,n=N,batch=B,run=seal,input=x.INPUT,factual=fact,
                projector=p.pin(Path(p.__file__).read_bytes()),runner=p.pin(Path(__file__).read_bytes()))
    print('replayed and projected',p.save(root/'receipt.json',anchor),fact,flush=True)

def static(root,ref):
    meta=p.read(root/'receipt.json',ref)
    p.check(meta['development_only'] and meta['input']==x.INPUT and meta['n']==N and meta['batch']==B
      and meta['runner']==p.pin(Path(__file__).read_bytes()) and meta['projector']==p.pin(Path(p.__file__).read_bytes()),
      'script or input changed')
    _,_,items,pairs=setup()
    ns,v=pinned()
    seal=predict59.run(ns,v,items,pairs,root/'facts',meta['factual'],meta['run'],x.INPUT,B,root/'pred')
    print('prediction seal',seal,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    act,folder,*rest=sys.argv[1:]
    dest=Path(folder).resolve()
    if act=='run':generate(dest)
    elif act=='static':static(dest,*rest)
    else:raise ValueError('unknown phase')
