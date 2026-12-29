"""CPU coverage of the Amendment 17 evaluator."""

import math
import unittest
from unittest.mock import patch

from swarm import ours_a17 as evaluator
from swarm.ours_a16 import replay_group
from swarm.ours_a13_relay import run_item
from swarm.tasks import Problem

from test_ours_a16 import BranchEngine


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


class ScoringEngine(BranchEngine):
    tokenizer = Tokenizer()
    stack = {**BranchEngine.stack, "max_num_batched_tokens": 16384, "max_num_seqs": 64}

    def input_ids(self, request):
        return [1000, 1001]

    def generate(self, requests):
        if not requests:
            return []
        result = super().generate(requests)
        for request, row in zip(requests, result, strict=True):
            if request.prompt_score_tokens:
                suffix = request.input_ids[-request.prompt_score_tokens:]
                row["prompt_suffix_log_likelihood"] = sum(math.log(token / 256) for token in suffix)
        return result


class Amendment17Tests(unittest.TestCase):
    def setUp(self):
        self.item = Problem("evaluator-test", "T1", "dev", "Where does Ada work?", ("Berlin", "Rome"),
                            ("Ada\nAda works at Central.", "Central\nCentral is based in Berlin.",
                             "Third\nA third evidence share.", "Fourth\nAnother evidence share."), (0, 1))
        self.owners = {p: i for i, hand in enumerate(self.item.policy_input().policy_evidence_indices(4))
                       for p in hand}

    def factual(self, post):
        first = ["NONE"] * 4
        if post:
            first[self.owners[0]] = "VALUE: Central"
        replies = [first, ["VALUE: Berlin"], ["ANSWER: Berlin"]] if post else [first, ["ANSWER: Berlin"]]
        return run_item(ScoringEngine(replies), self.item, 4, replay=False,
                        train_answerer=True, triggered_relay=True)

    def test_greedy_continuation_and_teacher_forced_maximum(self):
        factual = self.factual(True)
        engine = ScoringEngine([["VALUE: Berlin"], ["ANSWER: Berlin"], ["ignored", "ignored"]])
        results, _ = evaluator.evaluate_boards(engine, {0: (self.item, factual, 1)})
        self.assertEqual([len(batch) for batch in engine.batches], [1, 1, 2])
        reader, answerer, aliases = engine.batches
        self.assertEqual(reader[0].seed, factual["waves"][1]["readers"][0]["call"]["seed"])
        self.assertEqual(answerer[0].seed, factual["waves"][2]["answerer"]["seed"])
        self.assertTrue(all(request.temperature == 0.0 and request.adapter
                            for batch in engine.batches for request in batch))
        for alias, request in zip(self.item.answers, aliases, strict=True):
            tokens = list(f"ANSWER: {alias}".encode())
            self.assertEqual(request.input_ids, [1000, 1001, *tokens])
            self.assertEqual(request.prompt_score_tokens, len(tokens))
            self.assertEqual(request.text, answerer[0].text)
        expected = max(math.prod(token / 256 for token in f"ANSWER: {alias}".encode())
                       for alias in self.item.answers)
        self.assertAlmostEqual(results[0]["return"], expected, delta=expected * 1e-12)

    def test_factual_eval_is_shared_within_wave(self):
        row = self.factual(True)
        edits = {0: (self.item, row, 1, 0, None), 1: (self.item, row, 1, 1, None)}
        events = [{}, {}]

        def evaluate(engine, cases):
            self.assertEqual(len(cases), 3)
            self.assertEqual(cases[row["episode"], 1], (self.item, row, 1))
            return {key: {"return": 0.7 if isinstance(key, tuple) else 0.3,
                          "row": row, "calls": [], "alias_calls": 0} for key in cases}, 0.2

        with patch.object(evaluator, "evaluate_boards", side_effect=evaluate) as called:
            stats = evaluator.evaluate_edits(None, edits, events)
        called.assert_called_once()
        self.assertEqual(len(stats["factual_evals"]), 1)
        self.assertEqual([event["factual_return"] for event in events], [0.7, 0.7])

    def test_alias_scoring_batches_fit_both_engine_limits(self):
        engine = ScoringEngine([["ignored"] * 2, ["ignored"] * 2, ["ignored"]])
        engine.stack = {**engine.stack, "max_num_batched_tokens": 36, "max_num_seqs": 2}
        prompt = evaluator.continue_board(self.item, self.factual(False), 1)
        request, = next(prompt)
        queries = evaluator.alias_requests(engine, request, ("Berlin", "Rome", "Foo", "Bar", "Long alias"))
        scored = list(evaluator.score_alias_requests(engine, iter(queries)))
        self.assertEqual([row["action"] for row in scored], [query.action for query in queries])
        self.assertEqual([len(batch) for batch in engine.batches], [2, 2, 1])
        self.assertTrue(all(sum(len(query.input_ids) + query.cap for query in batch) <= 36
                            for batch in engine.batches))

    def test_rejected_value_issues_no_evaluator_or_forced_request(self):
        row = self.factual(False)
        for write in row["waves"][0]["readers"]:
            write["call"].update(text="VALUE: absent", completion_ids=[1])
        engine = ScoringEngine([])
        result = replay_group(engine, [self.item], [row], 1, evaluator.evaluate_edits)
        self.assertEqual(result["evaluator"]["evaluator_calls"], 0)
        self.assertEqual(engine.batches, [])
        self.assertTrue(all("replay" not in event and "forced" not in event for event in result["events"]))

    def test_answer_only_wave_repeats_the_answerer_decision(self):
        row = self.factual(False)
        engine = ScoringEngine([["ANSWER: Berlin"], ["ignored", "ignored"]])
        evaluator.evaluate_boards(engine, {0: (self.item, row, 2)})
        decision = engine.batches[0][0]
        self.assertEqual(decision.action, "wave:2:answerer")
        self.assertEqual(decision.seed, row["waves"][1]["answerer"]["seed"])


if __name__ == "__main__":
    unittest.main()
