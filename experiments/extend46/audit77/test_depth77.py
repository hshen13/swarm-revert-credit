"""Synthetic counterexamples, exhaustive matched binary EM checks, sealed census."""
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import unittest

import depth77 as d


class Draw(unittest.TestCase):
    def test_against_independent_metric_on_all_128_binary_cells(self):
        src = d.ROOT/"audit67/metrics67.py"
        self.assertEqual(sha256(src.read_bytes()).hexdigest(),
                         "0614312dbc0a8be03241b575651f55f0b5b39029d81f3c8bcc99b4eac44bcc20")
        spec = spec_from_file_location("pinned_metrics67", src)
        old = module_from_spec(spec)
        spec.loader.exec_module(old)
        flips = 0
        for f, a, sham, *z in product((0, 1), repeat=7):
            obs = d.binary_draw(f, a, sham, z, range(4))
            branches = dict(factual=f, actual=a, sham=sham, H1=z[0], EWR=z[1], R1=z[2], RD=z[3])
            direct = old._metrics([branches.get(k, 0) for k in old.BRANCHES])
            for anchor in ("factual", "sham"):
                truth = tuple(direct[f"{anchor}_minus_actual.{pair}.mae"]
                              for pair in ("EWR_minus_H1", "RD_minus_R1", "depth_interaction"))
                self.assertEqual(obs[anchor], truth)
            flips += obs["anchor_multiplier_flips"]
            sign = -1 if obs["anchor_multiplier_flips"] else 1
            self.assertEqual(obs["sham"], tuple(sign*x for x in obs["factual"]))
        self.assertEqual(flips, 32)  # cardinality of the truth table, not an empirical rate

    def test_board_change_without_score_change(self):
        obs = d.binary_draw(1, 0, 1, [0, 0, 0, 0], range(4))
        self.assertEqual(obs["credit"], (0, 0, 0))
        self.assertEqual(obs["factual"], (0, 0, 0))

    def test_same_static_credit_opposite_loss_and_anchor_reversal(self):
        v = [0, 1, 1, 0]
        hit = d.binary_draw(1, 1, 0, v, range(4))
        miss = d.binary_draw(1, 0, 0, v, range(4))
        self.assertEqual(hit["credit"], miss["credit"])
        self.assertEqual(hit["factual"], (-1, 1, 2))
        self.assertEqual(miss["factual"], (1, -1, -2))
        self.assertEqual(miss["sham"], hit["factual"])
        self.assertEqual(hit["sham"], hit["factual"])

    def test_identical_admission_inputs_cancel_even_with_a_depth_win(self):
        obs = d.binary_draw(1, 1, 1, [0, 1, 0, 1], [0, 1, 0, 1])
        self.assertEqual(obs["factual"], (-1, -1, 0))
        with self.assertRaisesRegex(ValueError, "identical"):
            d.binary_draw(1, 1, 1, [0, 1, 1, 1], [0, 1, 0, 1])

    def test_hard_only_support(self):
        for f, a, sham, h1, h, z in product((0, 1), repeat=6):
            obs = d.binary_draw(f, a, sham, [h1, h, z, z], [0, 1, 2, 2])
            for k in ("factual", "sham"):
                self.assertEqual(obs[k][1], 0)
                self.assertEqual(obs[k][2], -obs[k][0])

    def test_fractional_means_do_not_use_binary_identity(self):
        # Two paired draws. EWR predicts actual EM perfectly on each draw.
        # H1 always misses but has the same mean as actual and EWR.
        ds = [d.binary_draw(1, a, 1, [1-a, a, 0, 0], range(4)) for a in (0, 1)]
        self.assertEqual(sum(t["factual"][0] for t in ds)/2, -1)
        self.assertEqual(abs(.5-.5)-abs(.5-.5), 0)
        with self.assertRaisesRegex(ValueError, "binary"):
            d.binary_draw(1, .5, 1, [.5, .5, 0, 0], range(4))

    def test_fractional_lipschitz_envelope(self):
        for t, z in product((Q(i, 2) for i in range(-2, 5)), product((0, Q(1, 2), 1), repeat=4)):
            one, full, r1, rd = z
            lh1, lh, lr1, lr = (abs(t-v) for v in z)
            value = abs((lr-lr1)-(lh-lh1))
            self.assertLessEqual(value, min(abs(one-full)+abs(r1-rd),
                                            abs(one-r1)+abs(full-rd)))


class Census(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = d.load()

    def test_report(self):
        x = d.report(*self.data)
        self.assertEqual((x["episodes"], x["empty"], x["posted_roots"]), (8192, 20, 84061))
        self.assertEqual([s["candidate_roots"] for s in x["by_seed"]], [3, 3, 0, 3])
        self.assertEqual([s["candidate_questions"] for s in x["by_seed"]], [1, 2, 0, 1])
        self.assertEqual(x["candidate_question_union_outer_bounds"], [2, 4])
        self.assertEqual(x["candidate_roots"], 9)
        self.assertAlmostEqual(x["interaction_abs_cap"], 0.000275034231558, places=14)
        self.assertEqual(x["by_seed"][2]["interaction_abs_cap"], 0)
        self.assertLess(x["interaction_abs_cap"], (x["hard_abs_cap"] + x["rd_abs_cap"])/3)

    def test_subset_envelope_without_independence(self):
        # Enumerate different board sizes and arbitrary overlapping opportunity
        # assignments. Code 0 is hard only, 1 is both depths with I=0 forced,
        # 2 is both depths allowing |I|<=2.
        for lengths in product((3, 11, 64), repeat=3):
            w = [Q(1, n) for n in lengths]
            for codes in product(range(3), repeat=3):
                R = sum(v for v, c in zip(w, codes) if c)
                exact = sum(v*(1, 0, 2)[c] for v, c in zip(w, codes))
                upper = d.bound(3, 3-codes.count(0), codes.count(2), sum(w), R)
                self.assertLessEqual(exact, upper)
        with self.assertRaisesRegex(ValueError, "mass"):
            d.bound(1, 1, 1, Q(1, 65), Q(1, 65))

    def test_equal_marginals_do_not_suffice(self):
        w, c, depth = deepcopy(self.data)
        depth[1]["runs"]["R0-s2"]["summary"]["rd"]["deep"]["counts"]["changed_insertions"] = 1
        with self.assertRaisesRegex(ValueError, "insertion sets"):
            d.report(w, c, depth)

    def test_receipts_and_scope(self):
        w, c, depth = deepcopy(self.data)
        c["runs"]["S-s2"]["receipt"] = c["runs"]["S-s3"]["receipt"]
        with self.assertRaisesRegex(ValueError, "receipt"):
            d.report(w, c, depth)
        del w["runs"]["RD-s1"]
        with self.assertRaisesRegex(ValueError, "four arms"):
            d.report(w, c, depth)

    def test_no_guess_when_question_overlap_unknown(self):
        w, c, depth = deepcopy(self.data)
        c["seeds"][0]["counts"]["interaction_unresolved"] = 2
        with self.assertRaisesRegex(ValueError, "no longer identified"):
            d.report(w, c, depth)

    def test_digest_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "changed file"):
            d.checked(Path(__file__), "0"*64)


if __name__ == "__main__":
    unittest.main()
