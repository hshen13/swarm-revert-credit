import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from swarm.matharena_score import Comparison
from swarm.ours_a31 import (
    AGENTS, ROUNDS, SW, Item, TokenLimits, calibrated_caps, majority_answer, split_completion, swarm,
    validation_blocks,
)
from swarm.ours_a31_run import estimated_seconds
from swarm.runtime import write_json
from swarm.ours_a32 import equivalent_forms, retained
from swarm.tasks import TaskInput


class Logits(list):
    def fill_(self, value):
        self[:] = [value] * len(self)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert text == "</think>"
        return [5]

    def decode(self, ids, skip_special_tokens=False):
        return "".join({1: "private", 2: "visible", 3: r"\boxed{4}"}[token] for token in ids)


class FakeEngine:
    tokenizer = FakeTokenizer()
    stops = [7]

    def __init__(self):
        self.requests = []

    def generate(self, requests):
        stage = len(self.requests)
        self.requests.append(requests)
        token = 3 if stage == ROUNDS else 2
        return [{"thinking": request.thinking, "completion_ids": [1, 5, token, 7],
                 "finish": "stop", "completion_tokens": 4, "prompt_tokens": 20,
                 "cached_prompt_tokens": 10, "sequence_start": stage * 2, "sequence_end": stage * 2 + 1}
                for request in requests]


class Amendment31Tests(unittest.TestCase):
    def test_short_swarm_history_keeps_full_episode_reserve(self):
        with TemporaryDirectory() as directory, patch("swarm.ours_a31_run.RESULTS", Path(directory)):
            metrics = Path(directory) / "H1" / SW / "first" / "metrics.json"
            write_json(metrics, {"wall_seconds": 1041, "checker_seconds": 1})
            self.assertEqual(estimated_seconds("H1", SW, [None]), 2200)
            write_json(metrics, {"wall_seconds": 2500, "checker_seconds": 5})
            self.assertAlmostEqual(estimated_seconds("H1", SW, [None]), 3006)

    def test_limits_apply_after_natural_and_forced_transitions(self):
        controller = TokenLimits(5, 6, 7, thinking=3, visible=2)
        for tokens, allowed in (([1, 1], set(range(8))), ([1, 1, 1], {5}),
                                ([1, 1, 1, 5, 2], {0, 1, 2, 3, 4, 7}),
                                ([1, 1, 1, 5, 2, 2], {7})):
            filtered = controller(tokens, Logits([0] * 8))
            self.assertEqual({i for i, value in enumerate(filtered) if value == 0}, allowed)
        early = TokenLimits(5, 6, 7, thinking=30, visible=2)
        self.assertEqual(early([1, 5, 2, 2], Logits([0] * 8)).index(0), 7)
        self.assertEqual(split_completion([1, 1, 7], 5, [7]), ([1, 1], []))
        self.assertEqual(split_completion([1, 5, 2, 2, 7], 5, [7]), ([1], [2, 2]))

    def test_calibration_and_rolling_order(self):
        caps = calibrated_caps(50, 140)
        self.assertEqual(caps["c"], 18432)
        self.assertEqual(caps["L"], 245760)
        self.assertEqual(calibrated_caps(50, 86)["L"], 154624)
        with self.assertRaises(ValueError):
            calibrated_caps(0, 0)
        blocks = validation_blocks(list(range(23)))
        self.assertEqual([len(block) for block in blocks], [10, 10, 3])
        self.assertEqual(blocks, validation_blocks(list(range(23))))
        self.assertEqual(sorted(i for block in blocks for i in block), list(range(23)))

    def test_matharena_vote_ignores_unparsable_and_preserves_sample_order(self):
        def compare(pairs):
            normalized = {"0.5": 1, r"\frac{1}{2}": 1, "2": 2}
            return [Comparison(a in normalized, a in normalized and normalized[a] == normalized.get(b))
                    for a, b in pairs]

        answer, stats = majority_answer([None, "???", "2", "0.5", r"\frac{1}{2}"], compare)
        self.assertEqual(answer, "0.5")
        self.assertEqual(stats["class_sizes"], [1, 2])
        self.assertEqual(majority_answer(["2", "0.5"], compare)[0], "2")
        self.assertIsNone(majority_answer([None, "???"], compare)[0])

    @patch("swarm.ours_a31.compare_batch", return_value=[Comparison(parsed=True, equal=True)])
    def test_blackboard_batches_keep_private_tokens_out_and_account_for_depth(self, _checker):
        engine = FakeEngine()
        item = Item(TaskInput("fixture", "T2", "Question?", (), ()), "4", False, "train")
        result = swarm(engine, item, {"c": 3}, 8)
        self.assertEqual([len(reqs) for reqs in engine.requests], [AGENTS] * ROUNDS + [1])
        self.assertEqual(len({r.seed for reqs in engine.requests for r in reqs}), AGENTS * ROUNDS + 1)
        self.assertTrue(all("private" not in r.text for reqs in engine.requests for r in reqs))
        self.assertTrue(all("visible" in r.text for reqs in engine.requests[1:] for r in reqs))
        self.assertTrue(all(r.thinking_token_limit == 3 and r.visible_token_limit == 1024
                            for reqs in engine.requests[:-1] for r in reqs))
        self.assertEqual(result["completion_tokens"], 4 * (AGENTS * ROUNDS + 1))
        self.assertEqual(result["depth"], 4 * (ROUNDS + 1))
        self.assertEqual(result["thinking_tokens"], AGENTS * ROUNDS + 1)
        self.assertEqual(result["wall_seconds"], 9)
        self.assertEqual(result["arm"], SW)
        self.assertTrue(result["correct"])


class Amendment32Tests(unittest.TestCase):
    def test_nested_fraction_rewrite_and_independent_equivalent_forms(self):
        self.assertEqual(equivalent_forms(r"a \cdot b + \frac{\frac{1}{c}}{d} + \frac1e"), {
            "juxtaposition": r"ab + \frac{\frac{1}{c}}{d} + \frac1e",
            "slash_fractions": r"a \cdot b + ((1)/(c))/(d) + (1)/(e)",
            "no_spaces": r"a\cdotb+\frac{\frac{1}{c}}{d}+\frac1e",
        })

    def test_duplicate_clusters_keep_lowest_id_and_cannot_overlap(self):
        first, second = "oai_math:001:01", "oai_math:001:02"
        accepted = {first: {}, second: {}}
        cluster = {"items": [second, first]}
        self.assertEqual(retained(accepted, [cluster])[second]["kept_id"], first)
        with self.assertRaises(AssertionError):
            retained(accepted, [cluster, cluster])
