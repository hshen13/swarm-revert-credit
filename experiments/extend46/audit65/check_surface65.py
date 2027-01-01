"""Only the two seed-1 MuSiQue training pair summaries. No other datasets."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'audit55'
sys.path.insert(0,str(D))
import check
if not __debug__ or Path(check.__file__)!=D/'check.py':
    raise RuntimeError('unexpected import or disabled check')
for pair in ['direct','readmit']:
    check.check_record(check.E/f'audit55/surface-musique-s1-{pair}.json')
