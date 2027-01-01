"""Extract only synthetic no-label policy inputs and their scripted reader."""
from pathlib import Path
from hashlib import sha256
import inspect,sys,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'audit87'))
from test_cap87 import Scripted,items,view
g=Scripted.predict.__globals__
data=[view(i) for i in range(len(items))]
assert len(data)==13 and all(set(row)=={'id','question','evidence'} and row['id']==f'opaque{i}' for i,row in enumerate(data))
b=('import re\nCODE='+repr(g['CODE'])+'\n'+inspect.getsource(g['dispatch'])+'\n'+inspect.getsource(g['routes'])+'\n'+inspect.getsource(Scripted)+'\nVIEWS='+repr(data)+'\n').encode('utf8')
if __name__=='__main__':
    p=D/'scripted88.py'
    if sys.argv[1:]==['--create']:
        with p.open('xb') as f:f.write(b)
    assert p.read_bytes()==b
    print(sha256(b).hexdigest())
