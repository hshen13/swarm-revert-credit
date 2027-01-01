"""Separate process so the two frozen modules called check cannot collide."""
from pathlib import Path
import sys

D=Path(__file__).resolve().parents[1]/'audit55'
sys.path.insert(0,str(D))
import check
if not __debug__ or Path(check.__file__).resolve()!=D/'check.py' or len(sys.argv)!=2:
    raise RuntimeError('unexpected settings')
seed=int(sys.argv[1])
assert 1<=seed<=5
for label in ('direct','readmit'):
    check.check_record(check.E/f'audit55/surface-musique-s{seed}-{label}.json')
