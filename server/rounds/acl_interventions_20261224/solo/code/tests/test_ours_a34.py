"""Registered Amendment 34 CPU checks and edge cases in the new paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from swarm import ours_a13_relay as relay, ours_a21_response as response, ours_a25_replay as e3, ours_a34 as a34
from swarm.ours_v4 import VALUE_PROMPTS
from swarm.tasks import Problem

from test_ours_a13 import ReplayEngine
from test_ours_a25_replay import RecordedCalls


class Amendment34Tests(unittest.TestCase):
    def test_one_wave_training_never_routes_and_asks_once(self):
        item = Problem("a34", "T1", "train", "Where is Ada's employer based?", ("Berlin",),
                       ("Ada\nHer employer is Central.", "Central\nIts office is in Berlin."), (0, 1))
        owners = {p: reader for reader, hand in enumerate(item.policy_input().policy_evidence_indices(2)) for p in hand}
        outputs = ["NONE", "NONE"]
        outputs[owners[0]] = "VALUE: Central"
        engine = ReplayEngine([outputs, ["ANSWER: Berlin"]])
        with patch.object(relay, "frontier", side_effect=AssertionError("one-wave routing")):
            row = relay.run_item(engine, item, 2, wave1_only=True, replay=True,
                                 train_answerer=True, triggered_relay=True, answerer_samples=1)
        first, final = row["waves"]
        self.assertEqual([len(batch) for batch in engine.batches], [2, 1])
        self.assertTrue(any(write["posted"] for write in first["readers"]))
        self.assertEqual(final["readers"], [])
        self.assertTrue(final["final_answerer"])
        self.assertEqual(len(final["answerer_samples"]), 1)
        self.assertTrue(engine.batches[1][0].text.endswith(VALUE_PROMPTS["final"]))
        self.assertEqual(row["em"], 1)

    def test_card_only_query_keeps_woken_card_and_no_wake_matches_cone(self):
        board = [{"wave": 1, "reader": 0, "value": "A"}, {"wave": 2, "reader": 1, "value": "B"}]
        waves = [{"wave": 1, "readers": [{**board[0], "posted": True, "triggers": []}]},
                 {"wave": 2, "readers": [{**board[1], "posted": True, "triggers": ["A"]}]},
                 {"wave": 3, "readers": [], "board": board}]
        row = {"episode": "ep", "problem": "item", "waves": waves}
        with patch.object(response, "final_board_request"), patch.object(
                response, "sync_query", side_effect=lambda _, __, ___, cards, index: (cards, index)):
            args = (None, [row], {"item": SimpleNamespace()})
            cone, *_ = response.board_queries(*args)
            card_only, *_ = response.board_queries(*args, card_only=True)
        self.assertEqual(cone, [board, [], board[:1]])
        self.assertEqual(card_only, [board, board[1:], board[:1]])

    def test_audit_membership_preserves_overlapping_draws(self):
        events = [{"problem": "p", "wave": 1, "reader": i,
                   **{field: i < 10 for field in a34.AUDIT_FIELDS}} for i in range(305)]
        result = a34.select_cards(events)
        self.assertEqual(result["drawn"], {"uniform": 300, **dict.fromkeys(a34.AUDIT_FIELDS, 10)})
        self.assertEqual(len({card["reader"] for card in result["cards"]}), len(result["cards"]))
        self.assertEqual(sum("uniform" in card["samples"] for card in result["cards"]), 300)

    def test_rerun_seed_offsets_apply_to_every_regenerated_call(self):
        item = e3.problems()[0]
        factual = e3.read(e3.row_file(e3.SAVED, item))
        card = next(e3.audit_rollout(item, factual))
        for offset in range(4):
            with self.subTest(offset=offset):
                engine = RecordedCalls(factual)
                e3.run_branches(engine, {0: e3.replay(item, factual, card, keep=True, seed_offset=offset)})
                self.assertTrue(engine.requests)
                for query in engine.requests:
                    self.assertEqual(query.seed, engine.saved[query.action]["seed"] + offset)


if __name__ == "__main__":
    unittest.main()
