"""In-memory checks only. Run python -B -I -S audit81/test_paircheck81.py -q."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paircheck81 as p


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins, cost = p.archive()
        c = cost.load_control()

        def read(name, pin=None):
            return c.decode(p.raw(name, cls.pins[name] if pin is None else pin))

        cls.pair = read("evidence/audit81/paired-SHUFFLE-s1.json", p.PAIR81)
        cls.old = read("evidence/audit80/paired-MATCH-s1.json")
        cls.first = read("audit80/pair.json")["first"]
        cls.mask = read("evidence/audit65/mask-musique-s1.json")
        result = cost.audit(81, p.SCAN81, "SHUFFLE-s1", p.COST81)
        cls.pin = result["receipt"]
        cls.proof = read("evidence/fit50/verified/musique/SHUFFLE-s1.json", cls.pin)
        cls.t = result["totals"]
        cls.runtime = cls.proof["runtime"]

    def test_full_accounting(self):
        out = p.audit(p.PAIR81, p.COST81)
        self.assertEqual(out["matched_updates"], [1])
        self.assertEqual(out["missing_for_groups8"], ["F-GS", "F-GP"])
        self.assertFalse(out["groups8_verified"] or out["heldout_checked"])
        self.assertEqual(set(out["runs"]), {"S", "MATCH", "SHUFFLE"})
        first = out["shared_first"]
        self.assertEqual((first["rollouts"], first["posts"], first["policy_calls"]), (64, 321, 1276))
        self.assertEqual(first["rules_on_these_calls"]["S"], first["rules_on_these_calls"]["SHUFFLE"])
        self.assertEqual(first["rules_on_these_calls"]["MATCH"]["active_readers"], 17)
        self.assertEqual(first["rules_on_these_calls"]["S"]["active_readers"], 80)
        self.assertEqual(first["match_ewr_same_support_rollouts"], 51)
        self.assertTrue(out["reference_support"]["same_nonzero_reader_positions_on_S"])
        self.assertEqual(first["shuffle_changed_weights"], 80)
        for arm, expected in (("S", (235, 2567, 2159828)), ("MATCH", (240, 277, 642264)),
                              ("SHUFFLE", (230, 2302, 2150988))):
            d = out["runs"][arm]
            total, later = d["all_updates"], d["updates_2_to_8"]
            self.assertEqual(later["rollouts"], 448)
            actual = total["rules_on_these_calls"][arm]
            self.assertEqual((total["train_em"], actual["active_readers"], actual["optimizer_tokens"]), expected)
            for key in ("policy_calls", "posts", "train_em", "shuffle_changed_weights"):
                self.assertEqual(total[key], first[key]+later[key])
            self.assertEqual(d["measured_cost"]["optimizer_tokens"], actual["optimizer_tokens"])
        sh = out["runs"]["SHUFFLE"]
        self.assertEqual(sh["measured_cost"]["policy_tokens"], 5695064)
        self.assertEqual(sh["measured_cost"]["zero_gradient_steps"], 4)
        self.assertEqual(sh["updates_2_to_8"]["shuffle_changed_weights"], 2216)
        self.assertEqual(sh["updates_2_to_8"]["shuffle_changed_rollouts"], 150)

    def test_pins(self):
        for pins in ((p.PAIR81, "0"*64), (p.COST81, p.PAIR81), (p.PAIR81[:63], p.COST81)):
            with self.assertRaises(ValueError):
                p.audit(*pins)
        with self.assertRaises(ValueError):
            p.raw("audit80/evidence.sha256", p.SCAN81)

    def test_metadata(self):
        for key, val in (("control", "MATCH"), ("seed", True), ("matched_first", 1),
                         ("training_only", False), ("cost", p.SCAN81), ("groups", "other"),
                         ("script", p.PAIR81), ("runtime", p.SCAN81), ("records", {"S":{}})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.metadata(dict(self.pair, **{key:val}), "SHUFFLE", self.pins, self.runtime)

    def test_exactly_one_shared_update(self):
        for arm, i in (("S", 7), ("SHUFFLE", 0)):
            bad = deepcopy(self.pair)
            bad["records"][arm]["steps"][i]["calls"] += 1
            with self.assertRaises(ValueError):
                p.join(self.old, bad, self.first)
        records = p.join(self.old, self.pair, self.first)
        self.assertNotEqual(records["S"]["steps"][1]["counts"], records["SHUFFLE"]["steps"][1]["counts"])

    def test_update_and_cost_bindings(self):
        original = self.pair["records"]["SHUFFLE"]
        def link(row, totals):
            return p.link("SHUFFLE", row, self.proof, self.pin, totals, self.proof["union_sha256"])
        for where, key, val in (("entry", "receipt", p.PAIR81), ("entry", "union", p.COST81),
                                ("entry", "steps", original["steps"][:-1]), ("step", "em", True),
                                ("step", "summary", original["steps"][0]["summary"]),
                                ("step", "calls", 1500), ("counts", "shifted", 2295)):
            bad = deepcopy(original)
            obj = {"entry":bad, "step":bad["steps"][1], "counts":bad["counts"]}[where]
            obj[key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                link(bad, self.t)
        for key in ("policy_calls", "train_em", "old_policy_prompt_tokens",
                    "optimizer_completion_tokens", "old_policy_completion_tokens", "optimizer_tokens"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                link(original, dict(self.t, **{key:self.t[key]+1}))

    def test_counts(self):
        z = self.first["counts"]
        for k, bad in dict(same_support=64, posts=320, active_answers=True, other_positive_tokens=1,
                           shift=0, shifted=25, changed_by_shuffle=58, match_active_readers=16,
                           ewr_nonhit_active=62, shuffle_active_readers=79, same_signed_total=63,
                           match_hit_active=16, ewr_reader_completion=938, shuffle_reader_completion=5120,
                           hit_positive_tokens=0, moved=65, answer_completion=417).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                p.check_counts(dict(z, **{k:bad}), 64)

    def test_equal_token_totals_do_not_certify_support(self):
        # Three equally long posted actions with weights (+1,-1,0) rotated to
        # (-1,0,+1). The active set changes while the token totals agree.
        z = dict(rollouts=1, posts=3, empty=0, moved=1, shifted=3, changed_by_shuffle=1,
                 same_signed_total=1, same_support=0, answerers=1, active_answers=1,
                 answer_prompt=4, answer_completion=1, hit_positive=1, hit_positive_tokens=2,
                 other_negative=1, other_negative_tokens=2, other_zero=1, other_zero_tokens=2)
        for label in ("match", "ewr", "shuffle"):
            a = 1 if label == "match" else 2
            z.update({label+"_active_readers":a, label+"_reader_prompt":3*a, label+"_reader_completion":2*a,
                      label+"_hit_active":1, label+"_nonhit_active":a-1})
        p.check_counts(z, 1)
        self.assertEqual(p.tokens(z, "ewr"), p.tokens(z, "shuffle"))
        # A two-position swap of (+1,-1) changes both scores but keeps support.
        z.update(posts=2, shifted=2)
        del z["other_zero"], z["other_zero_tokens"]
        p.check_counts(z, 1)
        self.assertEqual(p.tokens(z, "ewr"), p.tokens(z, "shuffle"))

    def test_independent_reference_mask(self):
        bad = deepcopy(self.mask)
        g = bad["runs"]["S"]["groups"]
        g["alias_present"]["nonzero_readers"] -= 1
        g["no_alias"]["nonzero_readers"] += 1
        with self.assertRaises(ValueError):
            p.reference_mask(bad, self.pins, self.runtime, self.pair["records"]["S"])


if __name__ == "__main__":
    unittest.main()
