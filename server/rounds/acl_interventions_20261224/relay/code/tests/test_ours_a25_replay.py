"""CPU checks for the seeded continuation of compact S evaluation rows."""

import unittest

from swarm import ours_a25_replay as e3
from swarm.ours_a25_cpu import audit_rollout


class RecordedCalls:
    def __init__(self, row):
        self.saved = {call["action"]: call for call in e3.all_calls(row)}
        self.requests = []

    def generate(self, requests):
        self.requests.extend(requests)
        return [self.saved[query.action] for query in requests]


class Amendment25ReplayTests(unittest.TestCase):
    def test_keep_reconstructs_saved_board_and_regenerates_only_later_calls(self):
        replayed_waves = set()
        for item in e3.problems():
            row = e3.read(e3.row_file(e3.SAVED, item))
            for card in audit_rollout(item, row):
                if card["wave"] in replayed_waves:
                    continue
                engine = RecordedCalls(row)
                result = e3.run_branches(engine, {0: e3.replay(item, row, card, keep=True)})[0]
                self.assertEqual(result["board"], row["waves"][-1]["board"])
                self.assertEqual(result["answer"], row["answer"])
                self.assertEqual([query.action for query in engine.requests],
                                 [call["action"] for call in e3.all_calls(row)
                                  if int(call["action"].split(":")[1]) > card["wave"]])
                for query in engine.requests:
                    self.assertEqual(query.seed, engine.saved[query.action]["seed"])
                replayed_waves.add(card["wave"])
        self.assertEqual(replayed_waves, {1, 2, 3})

    def test_credit_metrics_use_only_reproduced_rows(self):
        cards = [{"reproduced": True, "rescore_credit": .25, "rerun_credit": .50},
                 {"reproduced": True, "rescore_credit": -.25, "rerun_credit": 0.}, {"reproduced": False}]
        result = e3.measures(cards)
        self.assertEqual(result["nonzero_rerun"], 1)
        self.assertEqual(result["sign_agreement"], 1.)
        self.assertAlmostEqual(result["spearman"], 1.)
        self.assertEqual(result["mean_absolute_difference"], .25)
        self.assertEqual(result["reproduction_rate"], 2 / 3)
        self.assertIsNone(e3.measures(cards[:1], report_credit=False)["mean_absolute_difference"])
