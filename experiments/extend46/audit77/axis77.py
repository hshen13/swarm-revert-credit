"""Cross-check interaction accounting by changing the order of the two differences.
Only the mathematical allocation between gate and context changes. Never mutate
a worker module, file or score table. The loaded script is a fresh CPU copy.
"""
from pathlib import Path
from hashlib import sha256
import os,sys,json,importlib.util
from math import fsum,isclose
PIN='46fd2b683ddb6050006245fab527d8d2fd01fc6c4a24ee2dd6f53580442261b9'

def module():
    p=Path(__file__).resolve().parent/'additive77.py'
    assert p.resolve()==p and sha256(p.read_bytes()).hexdigest()==PIN
    spec=importlib.util.spec_from_file_location('alternate77',p)
    alt=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alt)
    original=alt.evaluate
    def flipped(factual,views):
        vals,rows=original(factual,views)
        d,h,r0,rd=views
        # s(H)-s(RD) minus s(D)-s(R0).
        left=alt.component(h,rd)
        right=alt.component(d,r0)
        obs,_,_,raw,switched=rows[2]
        gate,ctx,raw2=(x-y for x,y in zip(left,right,strict=True))
        alt.near(raw,raw2)
        alt.near(gate+ctx,obs)
        if h[0]==rd[0] and d[0]==r0[0]:assert not gate
        return vals,(*rows[:2],(obs,gate,ctx,raw,switched))
    alt.evaluate=flipped
    return alt

if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(sys.argv)==2
    m=module()
    result=m.main('musique',int(sys.argv[1]))
    result.update(axis=m.SHA(Path(__file__).resolve()),order='Readmission differences at each depth, full minus root.')
    print(json.dumps(result,sort_keys=True,allow_nan=False))
