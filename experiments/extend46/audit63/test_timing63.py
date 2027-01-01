"""Pure synthetic coverage and compatibility with the prior 2Wiki counts."""
from collections import Counter
from pathlib import Path
from itertools import product
import unittest,json
from timing63 import reason,verify

def card(w,r,value='cue'):
    return dict(wave=w,reader=r,value=value)

class Cases(unittest.TestCase):
    def test_retained_through_original_parent(self):
        c=card(3,2,'answer')
        for extra in (card(1,1,'trigger'),card(2,2),card(1,3),card(3,3)):
            self.assertEqual(reason(c,['cue'],[extra],[extra,card(2,1),c]),('indirect',0))
    def test_by_time(self):
        c=card(3,2,'answer')
        for z,y in [([card(1,0)],('too_early',0)),([card(3,1)],('too_late',1)),
                    ([card(2,2)],('self',0)),([card(4,0),card(1,2)],('mixed_time',0)),
                    ([card(2,0,'Cue')],('no_match',0)),([card(4,1)],('too_late',2))]:
            self.assertEqual(reason(c,['cue'],z,z),y)
        x=card(2,0)
        self.assertEqual(reason(c,['cue'],[x],[x,c]),('direct',0))
        with self.assertRaises(AssertionError):reason(c,['cue'],[x],[x])
    def test_partition(self):
        for rr,wave,val,saved in product(range(4),range(1,5),('cue','other'),(False,True)):
            c=card(3,2,'answer')
            x=card(wave,rr,val)
            direct=val=='cue' and rr!=2 and wave==2
            board=[x]+([card(2,1)] if saved else [])+([c] if direct or saved else [])
            k,_=reason(c,['cue'],[x],board)
            self.assertEqual(k=='direct',direct)
            self.assertEqual(k=='indirect',saved and not direct)
    def test_history(self):
        root=Path(__file__).resolve().parents[1]/'evidence/audit53'
        for i in (1,2,3):
            a=json.loads((root/f'availability-wiki-s{i}.json').read_bytes())
            t=json.loads((root/f'timing-wiki-s{i}.json').read_bytes())
            for key,row in t['heads'].items():verify(Counter(row),a['runs'][key]['totals'])
if __name__=='__main__':unittest.main()
