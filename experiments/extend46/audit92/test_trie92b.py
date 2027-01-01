"""No model loads. Exhaustive prefix cases with a small exact probability tree."""
from itertools import product,permutations
from pathlib import Path
import sys,math,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trie92b import disjoint
from collections import Counter

def query(s):
    return dict(prompt_ids=[8],completion_ids=s,temperature=1)

class TestTrie(unittest.TestCase):
    def test_full(self):
        ids=[(1,),(1,2),(1,2,3),(1,3),(2,)]
        probs={(1,):.5,(1,2):.2,(1,2,3):.1,(1,3):.1,(2,):.3}
        # Leaves, with zero denoting other outcomes.
        leaves={(1,0):.2,(1,2,3):.1,(1,2,0):.1,(1,3):.1,(2,):.3,(0,):.2}
        for seq in permutations(ids):
            logs=[[math.log(probs[x]) for x in seq]]
            queries=[[query(x) for x in seq]]
            for mask in product([False,True],repeat=len(ids)):
                ok=[s for s,present in zip(seq,mask) if present]
                goal=sum(p for x,p in leaves.items() if any(x[:len(s)]==s for s in ok))
                a,b=disjoint(logs,(0,mask),queries)
                self.assertAlmostEqual(a,.8)
                self.assertAlmostEqual(b,goal)

    def test_binary(self):
        self.assertEqual(disjoint([[0.]],(0,[False]),[[query([1])]]),(1,0))
        self.assertEqual(disjoint([[0.]],(0,[True]),[[query([1])]]),(1,1))

    def test_distinct_prompts_and_collisions(self):
        for pair in [[query([1]),query([1])],[query([1]),dict(query([2]),prompt_ids=[7])]]:
            with self.assertRaises(ValueError):disjoint([[-1.,-1.]],(0,[True,False]),[pair])

    def test_bad(self):
        for x in [math.inf,math.nan,-math.inf,.001]:
            with self.assertRaises(ValueError):disjoint([[x]],(0,[False]),[[query([1])]])
        for ids in [[],[False],[-1],[3.1]]:
            with self.assertRaises(ValueError):disjoint([[0.]],(0,[False]),[[query(ids)]])
        for option in [dict(temperature=0),dict(terminal_token_ids=[1]),dict(prompt_ids=[])]:
            with self.assertRaises(ValueError):disjoint([[0.]],(0,[True]),[[dict(query([1]),**option)]])
        with self.assertRaises(ValueError):disjoint([[0.,0.]],(0,[True,False]),[[query([1]),query([2])]])

    def test_diagnostics(self):
        logs=[[-.1,-.1]]
        q=[[query([1]),query([2])]]
        count=Counter()
        ungated,gated=disjoint(logs,(0,[False,True]),q,diagnostics=count)
        self.assertGreater(ungated,1)
        self.assertLess(gated,1)
        self.assertEqual(ungated,count['all_peak'])
        self.assertEqual(count['all_over'],1)
        self.assertEqual(count['all_excess_gt_1e_minus_6'],1)
        self.assertEqual(count['gated_over'],0)
        self.assertEqual(count['all_active_mask'],0)
        count=Counter()
        both=disjoint(logs,(0,[True,True]),q,diagnostics=count)
        self.assertEqual(both,(ungated,ungated))
        self.assertEqual(count['all_active_mask'],1)
        self.assertEqual(count['gated_over'],1)
        with self.assertRaises(ValueError):disjoint(logs,(0,[False,True]),q)

    def test_lengths(self):
        for selection in [(-1,[False]),(0,[]),(0,[1]),(0,[False,True]),(1,[False])]:
            with self.assertRaises(ValueError):disjoint([[0.]],selection,[[query([1])]])
        with self.assertRaises(ValueError):disjoint([[]],(0,[]),[[]])
if __name__=='__main__':unittest.main()
