"""CPU checks for the Amendment 16 estimator and replay protocol."""

import unittest
from statistics import mean, stdev
from random import Random

from swarm import ours_a16 as branch
from swarm.ours_a13_relay import run_item
from swarm.ours_a13_train import score_answerer_group
from swarm.tasks import Problem

from test_ours_v4 import FakeEngine


class BranchEngine(FakeEngine):
    tokenizer = None
    stack = {"fixture": True}

    def generate(self, requests):
        responses = super().generate(requests)
        for request, row in zip(requests, responses, strict=True):
            token = 1 if row["text"].startswith("VALUE:") or request.force_first_token else 2
            row.update(prompt_ids=[3], completion_ids=[token], sample_logprobs=[-1.0],
                       thinking=False, temperature=0.7)
        return responses


class Amendment16Tests(unittest.TestCase):
    def setUp(self):
        self.item = Problem("branch-test", "T1", "train", "Where does Ada work?", ("Berlin",),
                            ("Ada\nAda works at Central.", "Central\nCentral is based in Berlin.",
                             "Third\nA third evidence share.", "Fourth\nAnother evidence share."), (0, 1))
        self.owners = {p: i for i, hand in enumerate(self.item.policy_input().policy_evidence_indices(4)) for p in hand}

    def factual(self, post):
        first = ["NONE"] * 4
        if post:
            first[self.owners[0]] = "VALUE: Central"
        answers = ["ANSWER: Berlin", "ANSWER: Berlin", "ANSWER: Rome", "MORE"]
        batches = [first, ["VALUE: Berlin"], answers] if post else [first, answers]
        row = run_item(BranchEngine(batches), self.item, 4, replay=True,
                       train_answerer=True, triggered_relay=True)
        score_answerer_group(self.item, row["em"], row["waves"][-1])
        return row

    def test_estimator_matches_exact_gate_and_value_gradient(self):
        rng = Random(20261126)
        p, q, empty = 0.63, 0.39, 0.25
        gate_gradient, value_gradient = [], []
        for _ in range(120_000):
            value_start = rng.random() < p
            if value_start:
                value = float(rng.random() < q)
                first, rest = branch.advantages(True, True, p, value, empty, False)
                gate_gradient.append(first * (1 - p))
                value_gradient.append(rest * (value - q))
            else:
                forced = float(rng.random() < q)
                first, _ = branch.advantages(False, False, p, empty, forced, False)
                gate_gradient.append(first * -p)
                value_gradient.append(0.0)
        for samples, exact in ((gate_gradient, p * (1 - p) * (q - empty)),
                               (value_gradient, p * q * (1 - q))):
            self.assertLessEqual(abs(mean(samples) - exact), stdev(samples) / len(samples) ** 0.5)

    def test_identical_branches_skip_replay_and_get_zero_advantage(self):
        factual = self.factual(post=False)
        rejected = factual["waves"][0]["readers"][0]
        rejected.update(check="sentence_not_located")
        rejected["call"].update(text="VALUE: absent", completion_ids=[1])
        engine = BranchEngine([["VALUE: absent"] * 3])
        group = branch.replay_group(engine, [self.item], [factual], 1)
        self.assertEqual(len(engine.batches), 1)
        self.assertTrue(all(query.force_first_token == 1 for query in engine.batches[0]))
        self.assertTrue(all("replay" not in event for event in group["events"]))
        self.assertNotIn("forced", group["events"][0])
        self.assertEqual(sum("forced" in event for event in group["events"]), 3)
        self.assertEqual(branch.advantages(False, False, 0.8, 0.7, 0, True), (0.0, 0.0))
        self.assertEqual(branch.advantages(True, False, 0.8, 0.7, 0, False), (0.0, 0.0))

    def test_shared_answerer_calls_use_factual_seed_when_wave_changes(self):
        factual = self.factual(post=True)
        engine = BranchEngine([["ANSWER: Rome"] * 4])
        result = branch.run_branches(engine, {0: branch.branch_episode(self.item, factual, 1, self.owners[0], None)})[0]
        queries = engine.batches[0]
        saved = factual["waves"][-1]["answerer_samples"]
        self.assertEqual([query.seed for query in queries], [call["seed"] for call in saved])
        self.assertTrue(all(query.action.startswith("wave:2:") for query in queries))
        self.assertEqual(result["return"], 0.0)
        self.assertEqual(branch.end_return(factual), 0.5)

    def test_shared_later_reader_uses_factual_seed(self):
        factual = self.factual(post=True)
        output = factual["waves"][0]["readers"][self.owners[2]]["call"]
        forced = {**output, "text": "VALUE: evidence share", "completion_ids": [1]}
        shared_reader = factual["waves"][1]["readers"][0]["call"]
        # The edit does not change the seed of a reader activated by Central.
        replay = branch.branch_episode(self.item, factual, 1, self.owners[2], forced)
        query = next(q for q in next(replay) if q.action == shared_reader["action"])
        self.assertEqual(query.seed, shared_reader["seed"])
        replay.close()

    def test_late_edit_uses_recorded_prefix_and_replays_only_later_answerer(self):
        item = Problem("long-chain", "T1", "train", "Where does Ada work?", ("Berlin",),
                       ("Ada\nAda works at Central.", "Central\nCentral is based in North.",
                        "North\nNorth's largest city is Berlin.", "Berlin\nBerlin is in Germany."), (0, 1, 2))
        owners = {p: i for i, hand in enumerate(item.policy_input().policy_evidence_indices(4)) for p in hand}
        first = ["NONE"] * 4
        first[owners[0]] = "VALUE: Central"
        engine = BranchEngine([first, ["VALUE: North"], ["MORE"] * 4, ["VALUE: Berlin"],
                               ["MORE"] * 4, ["VALUE: Germany"], ["ANSWER: Berlin"] * 4])
        factual = run_item(engine, item, 4, replay=True, train_answerer=True, triggered_relay=True)
        for wave in factual["waves"]:
            if "answerer_samples" in wave:
                score_answerer_group(item, factual["em"], wave)
        replay_engine = BranchEngine([["ANSWER: Rome"] * 4])
        replay = branch.branch_episode(item, factual, 4, owners[3], None)
        result = branch.run_branches(replay_engine, {0: replay})[0]
        self.assertEqual(len(replay_engine.batches), 1)
        self.assertEqual([query.seed for query in replay_engine.batches[0]],
                         [call["seed"] for call in factual["waves"][4]["answerer_samples"]])
        self.assertTrue(all(call["action"].startswith("wave:5:") for call in result["calls"]))
        self.assertEqual(result["differences"]["boards_changed"], 2)
        self.assertEqual(result["differences"]["answerer_outputs_changed"], 4)

    def test_other_outputs_are_rechecked_in_posting_order(self):
        item = Problem("same-check", "T1", "train", "Where does Ada work?", ("Berlin",),
                       ("Ada\nAda works in Berlin.", "Ada\nAda has an office in Berlin.",
                        "Third\nA third evidence share.", "Fourth\nAnother evidence share."), (0, 1))
        owners = {p: i for i, hand in enumerate(item.policy_input().policy_evidence_indices(4)) for p in hand}
        first = ["NONE"] * 4
        for paragraph in (0, 1):
            first[owners[paragraph]] = "VALUE: Berlin"
        answers = ["ANSWER: Berlin"] * 4
        factual = run_item(BranchEngine([first, ["NONE"], answers]), item, 4,
                           replay=True, train_answerer=True, triggered_relay=True)
        score_answerer_group(item, factual["em"], factual["waves"][-1])
        alternative = branch.branch_episode(item, factual, 1, min(owners[0], owners[1]), None)
        result = branch.run_branches(BranchEngine([["NONE"], answers]), {0: alternative})[0]
        self.assertEqual(result["differences"]["other_same_wave_checks_changed"], 1)

    def test_recorded_p_injections_match_a44(self):
        from swarm.ours_a13_train import injections

        for update in range(1, 9):
            with self.subTest(update=update):
                items = branch.stage_c.train_items(branch.stage_c.task_ids(update, "B"))
                received = branch.p_injections(branch.QWEN, update, items)
                self.assertEqual(received, injections(branch.QWEN, update, items, out=branch.P_OUT, arm="P"))


if __name__ == "__main__":
    unittest.main()
