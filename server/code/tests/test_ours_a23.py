from collections import Counter
import unittest

from swarm import ours_a23 as measurement
from swarm.ours_v4_stage_a import annotations, hop_fact


class Amendment23Tests(unittest.TestCase):
    def test_masks_partition_saved_e5(self):
        _, observations, e5, holders = measurement.credit_inputs()
        parts = measurement.partition_credit(e5, holders)
        counts = Counter()
        for amount, holder, first, second in zip(e5, holders, parts["K1"], parts["K2"], strict=True):
            self.assertEqual((first, second), (amount, 0.) if holder else (0., amount))
            self.assertEqual(first + second, amount)
            counts["K1"] += bool(first)
            counts["K2"] += bool(second)
        self.assertEqual(len(observations), 1202)
        self.assertEqual(sum(counts.values()), sum(map(bool, e5)))
        self.assertGreater(min(counts.values()), 0)

    def test_rebuilds_preserve_card_order_on_all_registered_boards(self):
        gold = dict(annotations({item.id for item in measurement.law.stage_d.problems()}))
        counts = []
        for _, _, _, boards, _ in measurement.development_boards():
            counts.append(len(boards))
            for item, row, variants in boards:
                board = row["waves"][-1]["board"]
                hops = gold[item.id]
                self.assertTrue(any(hop_fact(card, hops[-1]) for card in board))
                full, removed_full = variants["full"]
                kept, removed_all = variants["gold_only"]
                half, removed_half = variants["half_removed"]
                expected_kept = [card for card in board if any(hop_fact(card, hop) for hop in hops)]
                self.assertEqual(full, board)
                self.assertEqual(removed_full, [])
                self.assertEqual(kept, expected_kept)
                self.assertEqual([board[i] for i in removed_all], [c for c in board if c not in expected_kept])
                self.assertEqual(len(removed_half), len(removed_all) // 2)
                self.assertTrue(set(removed_half) <= set(removed_all))
                self.assertEqual(half, [card for i, card in enumerate(board) if i not in removed_half])
                self.assertEqual(variants, measurement.rebuilds(item.id, board, hops))
        self.assertEqual(counts, [11, 25, 31, 16])
