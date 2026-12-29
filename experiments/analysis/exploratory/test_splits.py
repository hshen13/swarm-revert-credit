import hashlib
import json
from pathlib import Path
from unittest import TestCase

from split_audit import blind_input, historical_deal, label_blind_indices

class AllocationTest(TestCase):
    def test_empty_initial_state(self):
        paragraphs=["A","B","C","D"]
        outputs=blind_input("toy","Question?",paragraphs)
        self.assertEqual(len(outputs),16)
        self.assertTrue(all(q=="Question?" and board==() for q,board,_ in outputs))
        self.assertEqual(sorted(p for _,_,h in outputs for p in h),paragraphs)

    def test_first_deal_and_reshuffle(self):
        for n in (0,1,5,10,16,20,27):
            for i in range(64):
                key="toy:"+str(i)
                blind=label_blind_indices(key,n)
                self.assertEqual(blind,historical_deal(key,n,[])[0])
                self.assertEqual(sorted(j for v in blind for j in v),list(range(n)))
                if n>16:
                    # Manufacture the precise case that made allocation label-sensitive.
                    support=blind[0][:2]
                    guided,count=historical_deal(key,n,support)
                    self.assertGreater(count,1)
                    self.assertNotEqual(guided,blind)
                    self.assertEqual(label_blind_indices(key,n),blind)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            label_blind_indices("toy",12,0)
        with self.assertRaises(ValueError):
            historical_deal("toy",5,[0,10])
        self.assertEqual(historical_deal("toy",5,[1,2],1)[1],1)

    def test_masks(self):
        folder=Path(__file__).resolve().parent
        data=json.loads((folder/"keep.json").read_bytes())
        expected=json.loads((folder/"split_checks.json").read_bytes())
        self.assertEqual(expected["reshuffled"],[2,1,3])
        self.assertEqual(expected["mask_digest"],hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest())
        self.assertEqual({k:sum(v) for k,v in data.items()},expected["kept"])
        self.assertEqual(sum(data["without_pilot_deal_shared"]),152)
        self.assertEqual(sum(data["without_any_flags"]),111)
