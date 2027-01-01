"""Cross-classify each trigger change by substitution pattern and score eligibility.
CPU only. Emit aggregate contributions and counts, no examples or raw values.
"""
from pathlib import Path
from hashlib import sha256
from math import fsum
from collections import defaultdict
import sys,json,os
D=Path(__file__).resolve().parent
P=D.parent/'audit77/additive77.py'
BASE='46fd2b683ddb6050006245fab527d8d2fd01fc6c4a24ee2dd6f53580442261b9'
def cross(rows,size):
    groups=defaultdict(list)
    for x in rows:
        groups[(x['part'],x['mask'])].append(x)
    def reduce(seq):
        return dict(n=len(seq),changed=sum(x['obs']!=0 for x in seq),above=sum(abs(x['obs'])>.001 for x in seq),
            signed=fsum(x['obs'] for x in seq),absolute=fsum(abs(x['obs']) for x in seq),
            mean=fsum(x['obs']/x['n'] for x in seq)/size,abs_mean=fsum(abs(x['obs'])/x['n'] for x in seq)/size,
            gate=fsum(x['gate']/x['n'] for x in seq)/size,gate_abs=fsum(abs(x['gate'])/x['n'] for x in seq)/size)
    return {p+'|'+m:reduce(v) for (p,m),v in groups.items()}

def main():
    assert __debug__ and not sys.argv[1:] and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert P.resolve()==P and sha256(P.read_bytes()).hexdigest()==BASE
    sys.path.insert(0,str(P.parent))
    import additive77 as m
    assert Path(m.__file__).resolve()==P
    original=m.group
    def group(rows,size):
        a=original(rows,size)
        a['cross']=cross(rows,size)
        return a
    m.group=group
    a=m.main('musique',5)
    panels={h:z['stats'].pop('cross') for h,z in a['runs'].items()}
    seeds={k:z.pop('cross') for k,z in a['seeds'].items()}
    pooled=a['pooled'].pop('cross')
    b=(json.dumps(a,sort_keys=True,allow_nan=False)+'\n').encode()
    h=sha256(b).hexdigest()
    assert h=='4f14e59b55f16621d75b26cd3d29066d447e3bd45875b51c3bf19ca05677a480'
    result=dict(source=m.SHA(Path(__file__).resolve()),training_only=True,additive=h,script=BASE,
                scope='Cross-tabulation of existing credit signals. No new answers.',
                runs=panels,seeds=seeds,pooled=pooled,dataset=a['dataset'],runtime=a['runtime'])
    print(json.dumps(result,sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
