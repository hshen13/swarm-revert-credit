"""CPU-only tests. No network, model, data downloads or file outputs."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import unittest

import binding_worlds as bw


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.b = next(bw.generate("dev"))
        self.c = self.b.cases[0]

    def test_frozen_full_inventory(self):
        summary = bw.verify()
        self.assertEqual({k: v["cases"] for k, v in summary["splits"].items()},
                         {"train": 256, "dev": 64, "test": 512})
        self.assertEqual(summary["distinct_codes"], 1040)
        self.assertEqual(summary["splits"]["test"]["sha256"],
                         "620c04cae7cf2ba5ec19bf927802dd80e61a991e1b20cffba80d5629cdcf5e5a")

    def test_arms_change_one_upstream_fact_only(self):
        for arm in ("binding", "nuisance"):
            for a, b in self.b.pairs(arm):
                self.assertEqual(a.reader("receiver"), b.reader("receiver"))
                self.assertEqual(a.reader("receiver"), a.receiver_prompt(None))
                self.assertEqual(a.receiver_prompt(a.binding), b.receiver_prompt(a.binding))
                self.assertEqual(a.question, b.question)
                self.assertEqual(a.gold == b.gold, arm == "nuisance")
                left, right = a.reader("sender").splitlines(), b.reader("sender").splitlines()
                key = a.target if arm == "binding" else a.other
                changed = [x for x, y in zip(left, right, strict=True) if x != y]
                self.assertEqual(len(changed), 1)
                self.assertIn("Parcel " + key + " uses route ", changed[0])

    def test_entire_blind_response_class(self):
        # A randomized blind response mixes these four answers and invalid strings.
        for block in bw.generate("test"):
            lookup = block.cases[0].mapping
            self.assertEqual(len({x.reader("receiver") for x in block.cases}), 1)
            for _, value in lookup:
                scores = bw.evaluate_block(block, {x.id: value for x in block.cases})
                self.assertEqual(scores["em"], .25)
                self.assertEqual(scores["target_pair_both_correct"], 0.)
                self.assertEqual(scores["nuisance_stable_valid"], 1.)
            for j in range(2):
                self.assertEqual(len(set(x.gold for x in block.cases if x.nuisance == j)), 4)
            self.assertEqual(set(Counter(x.gold for x in block.cases).values()), {2})

    def test_neutral_message_and_single_answer(self):
        c = self.c
        for bad in ["", c.binding + " " + c.foil, c.gold, "Relay: " + c.binding,
                    c.binding + "\n" + c.reader("sender"), None, c.binding.lower(), 1]:
            self.assertEqual(c.receiver_prompt(bad), c.reader("receiver"))
            self.assertEqual(bw.deliver(c.reader("receiver"), bad), c.reader("receiver"))
        with self.assertRaises(ValueError):
            bw.deliver(c.reader("sender"), c.binding)
        with self.assertRaises(ValueError):
            bw.deliver(c.receiver_prompt(c.foil), c.binding)
        self.assertEqual(c.score(c.gold + "\n"), 1)
        for bad in [c.gold + " " + c.gold, c.binding, None, "", "Answer: " + c.gold, c.gold.lower()]:
            self.assertEqual(c.score(bad), 0)
        self.assertEqual(c.receiver_prompt(" " + c.binding), c.receiver_prompt(c.binding))
        self.assertEqual(c.relay(c.foil), c.foil)
        self.assertEqual(set(c.public()), {"sender", "receiver"})
        self.assertNotIn(c.id, str(c.public()))
        self.assertNotIn(c.block_id, str(c.public()))

    def test_foil_is_another_world_and_preserves_length(self):
        for c in self.b.cases:
            twin = next(x for x in self.b.cases
                        if x.binding == c.foil and x.nuisance == c.nuisance)
            changed = c.receiver_prompt(c.foil)
            self.assertEqual(changed, twin.receiver_prompt(twin.binding))
            self.assertEqual(len(changed), len(c.receiver_prompt(c.binding)))
            pred = bw.symbolic_receiver(changed)
            self.assertEqual(pred, twin.gold)
            self.assertEqual(c.score(pred), 0)

    def test_source_leak_breaks_blind_bound(self):
        # Counterexample if a final answerer sees both raw prompts.
        combined = {}
        for c in self.b.cases:
            entry = c.public()
            message = bw.symbolic_sender(entry["sender"])
            full = entry["receiver"].replace("Relay: NONE", "Relay: " + message)
            combined[c.id] = bw.symbolic_receiver(full)
        self.assertEqual(bw.evaluate_block(self.b, combined)["em"], 1.)

    def test_scorer_denominators(self):
        scores = bw.evaluate_block(self.b, {})
        self.assertEqual(set(scores.values()), {0.})
        with self.assertRaises(ValueError):
            bw.evaluate_block(self.b, {"unseen": "bad"})
        with self.assertRaises(ValueError):
            list(self.b.pairs("other"))
        with self.assertRaises(ValueError):
            list(bw.generate("validation"))
        with self.assertRaises(ValueError):
            self.c.reader("all")
        # Two worlds may intentionally have the same visible routes.
        self.assertEqual(self.c.reader("receiver"), replace(self.c, world=(self.c.world+1)%4).reader("receiver"))


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hop_audit
        cls.data = hop_audit.compute()

    def test_manifest_and_hop_counts(self):
        self.assertEqual(self.data, json.loads(Path(__file__).with_name("hop_summary.json").read_bytes()))
        strata = self.data["held_out_by_hops"]
        self.assertEqual([strata[key]["n"] for key in ("2", "3", "4")], [156, 94, 50])
        self.assertEqual(strata["all"]["S_minus_card_pp"]["em"], [-.888889, -3., 1.111111])
        self.assertEqual(strata["4"]["S_minus_card_pp"]["em"][0], -2.)
        self.assertEqual(strata["4"]["represented_support_components"], 12)

    def test_first_occurrences_and_depth(self):
        strata = self.data["held_out_by_hops"]
        for arm in ("S", "F-CS", "F-GS"):
            for name in ("reader_depth_1_to_4", "exact_absent_then_w1_to_w4",
                         "last_hop_absent_then_w1_to_w4", "correct_by_first_later_absent"):
                totals = strata["all"]["arms"][arm][name]
                vectors = [strata[k]["arms"][arm][name] for k in ("2", "3", "4")]
                self.assertEqual(totals, list(map(sum, zip(*vectors, strict=True))))
        s = strata["all"]["arms"]["S"]
        self.assertEqual(s["reader_depth_1_to_4"], [73, 784, 37, 6])
        self.assertEqual(s["exact_absent_then_w1_to_w4"], [364, 456, 80, 0, 0])
        self.assertEqual(s["correct_by_first_later_absent"], [338, 48, 31])
        self.assertEqual(strata["4"]["arms"]["S"]["correct_by_first_later_absent"], [71, 3, 4])


if __name__ == "__main__":
    unittest.main()
