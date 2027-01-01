"""Run python -B -I -S audit80/test_cost80.py. All mutations stay in memory."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost80 as m


class CostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = m.load_control()
        cls.pins = m.archive(cls.c)
        cls.script = cls.pins["audit62/run_cost.py"]
        cls.scan = cls.load("evidence/audit80/files80.json", m.SCAN80)
        cls.digest = cls.scan["runs"]["musique/MATCH-s1"]["receipt"]

    @classmethod
    def load(cls, name, pin=None):
        return cls.c.decode(cls.c.s.raw(m.ROOT / name, pin or cls.pins[name]))

    def setUp(self):
        self.pair = self.load("evidence/audit50/paired-musique-s1.json")
        self.receipt = self.load("evidence/fit50/verified/musique/MATCH-s1.json", self.digest)
        self.doc = self.load("evidence/audit62/cost-musique-MATCH-s1.json", m.MATCH80)
        self.row = self.doc["runs"]["MATCH-s1"]

    def check(self):
        return m.validate(self.pair, "MATCH-s1", self.doc, self.receipt, self.digest, self.script)

    def test_real_snapshot(self):
        out = m.audit(80, m.SCAN80, "MATCH-s1", m.MATCH80)
        self.assertEqual(out["status"], "checked")
        self.assertEqual(out["accepted_receipts"], 39)
        self.assertEqual(out["reference"], "S-s1")
        self.assertEqual(out["receipt"], "33669863c52e954b64c49e0686efdddfa0bd22f373da9eaeceea487e3a4fe435")
        self.assertEqual(out["missing_for_groups8"], ["SHUFFLE", "F-GS", "F-GP"])
        self.assertTrue(out["first_union_matches"] and out["same_scheduled_exposure"])
        for k in ("ready_for_groups8", "groups8_verified", "sampled_action_pair_checked",
                  "credit_assignment_checked", "measured_counts_match", "heldout_checked"):
            self.assertIs(out[k], False)
        self.assertEqual(out["totals"]["policy_tokens"], 5278515)
        self.assertEqual(out["totals"]["zero_gradient_steps"], 0)
        self.assertEqual(out["control_minus_reference"]["policy_tokens"], 232330)
        self.assertEqual(out["control_minus_reference"]["teacher_padded_positions"], 1079543)
        self.assertEqual(out["control_minus_reference"]["optimizer_tokens"], -1517564)
        self.assertEqual(out["control_minus_reference"]["nonzero_gradient_steps"], 2)

    def test_pending_does_not_open_or_pass_cost(self):
        result = m.audit(80, m.SCAN80, "SHUFFLE-s1", m.MATCH80)
        self.assertEqual(result["status"], "pending")
        self.assertFalse(result["cost_checked"])
        self.assertNotIn("totals", result)

    def test_invalid_revision_head_or_pin(self):
        for head in ("S-s1", "MATCH-s0", "F-GP-s6", "MATCH-s1/../S-s1", "SHUFFLE-s1\n"):
            with self.subTest(head=head), self.assertRaises(ValueError):
                m.audit(80, m.SCAN80, head, m.MATCH80)
        for rev, pin, cost in ((79, m.SCAN80, m.MATCH80), (80, "0"*64, m.MATCH80),
                               (80, m.SCAN80, m.SCAN80), (80, m.SCAN80, m.MATCH80[:-1])):
            with self.subTest(rev=rev, pin=pin), self.assertRaises(ValueError):
                m.audit(rev, pin, "MATCH-s1", cost)

    def test_archived_s_costs(self):
        for seed, zero in enumerate((2, 2, 2, 4, 2), 1):
            head = f"S-s{seed}"
            proof = f"evidence/fit50/verified/musique/{head}.json"
            pair = self.load(f"evidence/audit50/paired-musique-s{seed}.json")
            doc = self.load(f"evidence/audit62/cost-musique-{head}.json")
            row = m.validate(pair, head, doc, self.load(proof), self.pins[proof], self.script)
            self.assertEqual(row["zero_gradient_steps"], zero)

    def test_metadata(self):
        for obj, k, bad in ((self.pair, "seed_index", 2), (self.pair, "step", True),
                            (self.pair, "same_union", 1),
                            (self.pair, "violations", ["mismatch"]), (self.doc, "scope", "test"),
                            (self.doc, "runtime", m.CONTROL), (self.doc, "script", m.SCAN80),
                            (self.row, "receipt", m.MATCH80), (self.row, "first_union", "f"*64),
                            (self.receipt, "run", "S-s1"), (self.receipt, "union_sha256", "0"*64)):
            value, obj[k] = obj[k], bad
            with self.subTest(key=k), self.assertRaises(ValueError):
                self.check()
            obj[k] = value
        self.doc["runs"]["SHUFFLE-s1"] = self.row
        with self.assertRaises(ValueError):
            self.check()

    def test_counter_mutations(self):
        t = self.row["totals"]
        for k, bad in dict(train_em=True, empty=512, final_cut=24, steps=7, questions=127,
                           reader_calls=-1, policy_calls=11643, policy_cached_input=5200041,
                           policy_output=11642, policy_trajectories=511, posts=0,
                           edits=5820, scored_boards=512, logical_alias_sequences=6332,
                           all_plans_alias_sequences=24772, union_plan_corrections=0,
                           teacher_padding=0, microbatches=1000, optimizer_steps=63,
                           optimizer_prompt_tokens=633371, old_policy_completion_tokens=999999,
                           credit_seconds=float("nan"), rollout_seconds=2600, elapsed_this_attempt=2496,
                           zero_gradient_steps=1, no_action_steps=1).items():
            value, t[k] = t[k], bad
            with self.subTest(key=k), self.assertRaises(ValueError):
                self.check()
            t[k] = value
        t["unknown"] = 1
        with self.assertRaises(ValueError):
            self.check()

    def test_projection_fixtures(self):
        # Synthetic H and G projections exercise branches only. No new receipt.
        for arm in ("SHUFFLE", "F-GP", "F-GS"):
            row = deepcopy(self.row)
            t = row["totals"]
            if arm != "SHUFFLE":
                with self.assertRaises(ValueError):
                    m.charge(arm, row, self.receipt, self.pair["cost"])
                t.update(edits=0, scored_boards=512, logical_alias_sequences=668,
                         logical_teacher_input=456000, logical_teacher_target=5100)
            m.charge(arm, row, self.receipt, self.pair["cost"])
            t["scored_boards"] += 1
            with self.assertRaises(ValueError):
                m.charge(arm, row, self.receipt, self.pair["cost"])

    def test_zero_positions_and_replay(self):
        row = self.load("evidence/audit62/cost-musique-S-s1.json")["runs"]["S-s1"]
        t, events = row["totals"], row["zero_steps"]
        for key, val in dict(epoch=1, update=9, batch=0, binary_rollouts=1, samples=True,
                             actions=140, proposed=250, em_count=18, zero_factual=17, cut=367).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.optimizer(t, [events[0], dict(events[1], **{key:val})], False)
        single = dict(t, zero_gradient_steps=1, no_action_steps=1)
        with self.assertRaises(ValueError):
            m.optimizer(single, events[:1], False)
        # A batch with actions may have zero norm in just one epoch.
        m.optimizer(dict(single, no_action_steps=0), [dict(events[0], actions=1)], False)


if __name__ == "__main__":
    unittest.main()
