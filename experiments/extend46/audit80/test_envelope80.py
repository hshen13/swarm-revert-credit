"""Run python -B -I -S audit80/test_envelope80.py. Fixtures are anonymous aggregates or synthetic."""
import importlib.util
from itertools import product
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('envelope80', Path(__file__).with_name('envelope80.py'))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def boards():
    """Each tuple represents a board with n posts of which m match.
    Changing any chosen subset of eligible roots is allowed, without
    requiring a change for an eligible post or restricting repeated hits.
    D-off may be rescued by readmission. Other gate switches may occur.
    """
    for n in range(4):
        for m in range(n+1):
            disabled = n if not m else int(m == 1)
            for hits, others in product(range((m if m >= 2 else 0)+1),
                                        range((n-m if m else 0)+1)):
                for rescued in range(disabled+1):
                    for extra in {0, n-disabled}:
                        yield (hits+others, int(hits+others>0), int(m>0), n if m else 0,
                               disabled-rescued, 0 if m else n, rescued+extra, m, others)


class Envelope(unittest.TestCase):
    def test_board_enumeration(self):
        for a,b in product(boards(), repeat=2):
            x,l,c,p,off,u,r,m,others = [v+w for v,w in zip(a,b)]
            for match in (None,m):
                q = e.bounds(x,l,min(l,x-l),c,p,off,u,r,match)
                self.assertLessEqual(q['nonmatch_min'],others)
                self.assertGreaterEqual(q['nonmatch_max'],others)
                self.assertLessEqual(q['matches_min'],m)
                mult = int(a[-2]>=2)+int(b[-2]>=2)
                self.assertLessEqual(q['multi_min'],mult)
                self.assertGreaterEqual(q['multi_max'],mult)

    def test_effect_intersection(self):
        # Two episodes with two posts each. Same-sign nonzero values
        # can coincide or differ, including when I is nonzero.
        for v in product((0,1,2), repeat=8):
            a,b = v[:4],v[4:]
            def totals(z):
                return sum(map(bool,z)), int(any(z[:2]))+int(any(z[2:]))
            x,l = totals(a)
            y,r = totals(b)
            i = sum(j!=k for j,k in zip(a,b))
            both = sum(bool(j) and bool(k) for j,k in zip(a,b))
            lo,hi = e.intersection(x,y,i,4,l,r)
            self.assertLessEqual(lo,both)
            self.assertGreaterEqual(hi,both)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            e.intersection(1,0,0,1,1,0)
        with self.assertRaises(ValueError):
            e.bounds(1,1,0,1,2,0,0,0,1)  # D never off, M must exceed B
        with self.assertRaises(ValueError):
            e.bounds(1,1,0,1,2,1,0,0,True)
        with self.assertRaises(ValueError):
            e.load({'audit79/ledger.json':'0'*64},'audit79/ledger.json')
        with self.assertRaises(ValueError):
            e.report({'runs':{}})

    def test_archive(self):
        r = e.report()
        self.assertFalse(r['exact_checked'])
        self.assertEqual(len(r['runs']),20)
        t = r['total']
        self.assertEqual((t['posts'],t['x'],t['y'],t['i']), (105498,2837,2819,222))
        self.assertEqual((t['both_min'],t['both_max']), (2813,2813))
        self.assertEqual((t['multi_min'],t['multi_max']), (158,1905))
        self.assertEqual((t['nonmatch_min'],t['nonmatch_max']), (270,2837))
        self.assertEqual(t['both_nonmatch_min'],250)
        # Synthetic endpoints to exercise the comparison path only.
        fake = {h:dict(matching_posts=row['matches_min'],changed_hits=0,
                       changed_others=row['x']) for h,row in r['runs'].items()}
        self.assertTrue(e.report({'runs':fake})['exact_checked'])
        one = fake['F-CS-s1']
        one.update(changed_hits=one['changed_others'],changed_others=0)
        with self.assertRaises(ValueError):
            e.report({'runs':fake})


if __name__ == '__main__':
    unittest.main()
