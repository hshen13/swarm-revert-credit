"""Deterministic CPU counterexample, no generated answers or data on disk."""
from types import SimpleNamespace
import unittest

import relaycheck71 as rc


class Contrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = rc.exercise()["cells"]

    def test_board_and_trigger_independence(self):
        policy = rc.FirstRow()
        for wave, doc, expected in [
            (2, "Depot Pebble uses carrier Marble.\nDepot Granite uses carrier Quartz.", "VALUE: Marble"),
            (3, "Carrier Marble delivers to harbor Island.\nCarrier Quartz delivers to harbor Garden.", "VALUE: Island")
        ]:
            for word in ("Marble", "Quartz", "Granite"):
                req = SimpleNamespace(action=f"wave:{wave}:reader:1",
                                      text=f"Board: {word}\nYour evidence:\n{doc}\n\nMatching trigger: {word}.")
                self.assertEqual(policy.predict(req), expected)

    def test_equal_conditions_across_schedules(self):
        self.assertEqual(set(self.cells), {"natural", "fixed_readout_w4"})
        self.assertEqual(self.cells["natural"], self.cells["fixed_readout_w4"])
        for kind, policies in self.cells["natural"].items():
            self.assertEqual(set(policies), {"first_row", "lookup"})
            for stats in policies.values():
                self.assertEqual((stats["cases"], stats["dispatch_triplets"]), (54, 18))
                self.assertEqual(stats["terminal_uncalled_after_cut"], 54 if kind == "exclusive" else 0)

    def test_false_attribution(self):
        for protocol in self.cells.values():
            for kind, policies in protocol.items():
                blind = policies["first_row"]
                for role in ("mediator", "terminal"):
                    self.assertEqual((blind[role+"_constant"], blind[role+"_all_distinct"]), (18, 0))
                self.assertEqual(blind["terminal_correct"], 18)
                self.assertEqual(blind["factual_em"], 18)
                self.assertEqual(blind["linked_without_early_exposure"], 6)
                self.assertEqual(blind["hard_gain_over_one"], 18 if kind == "exclusive" else -18)
                self.assertEqual(blind["rd_gain_over_hard"], 0 if kind == "exclusive" else 18)

    def test_content_lookup_tracks_every_rotation(self):
        for protocol in self.cells.values():
            for kind, policies in protocol.items():
                lookup = policies["lookup"]
                for role in ("mediator", "terminal"):
                    self.assertEqual((lookup[role+"_constant"], lookup[role+"_all_distinct"]), (0, 18))
                self.assertEqual(lookup["terminal_correct"], 54)
                self.assertEqual(lookup["factual_em"], 54)
                self.assertEqual(lookup["linked_without_early_exposure"], 54)
                self.assertEqual(lookup["hard_gain_over_one"], 54 if kind == "exclusive" else -54)
                self.assertEqual(lookup["rd_gain_over_hard"], 0 if kind == "exclusive" else 54)


if __name__ == "__main__":
    unittest.main()
