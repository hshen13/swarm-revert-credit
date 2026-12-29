import unittest
from types import SimpleNamespace
from unittest.mock import patch

from swarm import ours_a13_relay as relay, ours_a22 as a22, ours_a25_train as train
from swarm.engine import Request
from swarm.ours_a25_training_report import credit_curve, reader_contrast


class Amendment25TrainingTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.items = {"task": SimpleNamespace(answers=("Gold", "Alias"))}
        self.scores = {"factual": {}, "edits": []}
        for replicate, (ungated, sync) in enumerate(((.75, .5), (.625, .25), (.25, 0), (.25, 0))):
            episode = f"rollout{replicate}"
            posted = {"reader": 0, "posted": True, "call": {"action": f"{episode}:posted"}}
            none = {"reader": 1, "posted": False, "call": {"action": f"{episode}:none"}}
            more = {"action": f"{episode}:more"}
            final = {"action": f"{episode}:final"}
            waves = [{"wave": 1, "readers": [posted, none], "answerer_samples": [more]},
                     {"wave": 2, "readers": [], "answerer_samples": [final], "board": [{"value": "Gold"}]}]
            self.rows.append({"waves": waves, "episode": episode, "problem": "task", "answer": "Alias"})
            self.scores["factual"][episode] = (ungated, sync)
            self.scores["edits"].append({"episode": episode, "wave": 1, "reader": 0, "scores": (.125, .0625)})

    def test_seed_two_matches_s_credit(self):
        actual = train.advantages("S-s2", self.rows, self.items, self.scores)["task"]
        expected = []
        for row in self.rows:
            expected.extend(a22.sync_actions(row, self.items["task"].answers,
                                            self.scores["factual"][row["episode"]][1], {(1, 0): .0625}))
        self.assertEqual(actual, expected)

    def test_score_changes_reader_coefficients_only(self):
        for arm, expected in (("F-GS", (5/12, 5/12)), ("F-GU", (.375, .375)), ("F-RU", (.625, 0.))):
            with self.subTest(arm=arm):
                weights = [weight for _, weight in train.advantages(arm, self.rows, self.items, self.scores)["task"]]
                self.assertAlmostEqual(weights[0], expected[0])
                self.assertAlmostEqual(weights[1], expected[1])
                self.assertEqual(weights[2:4], [0., -.5])
        for arm in train.GROUP_ARMS:
            weights = [weight for _, weight in train.advantages(arm, self.rows, self.items, self.scores)["task"]]
            self.assertAlmostEqual(sum(weights[::4]), 0.)
            self.assertEqual(weights[::4], weights[1::4])

    def test_rollout_seed_offset_changes_only_requested_seeds(self):
        reader = Request("task", "episode", "wave:1:reader:0", "reader", 12, 4)
        answerer = Request("task", "episode", "wave:2:answerer", "answerer", 32, 4)

        def episode(*args, **kwargs):
            yield [reader]
            yield [answerer]
            return {"problem": "task"}

        seen = []

        def generate(requests):
            seen.extend(requests)
            return [{} for _ in requests]

        with patch.object(relay, "episode", episode):
            rows = relay.run_batch(SimpleNamespace(generate=generate), [(None, 3, {})], 1, seed_offset=1000)
        self.assertEqual(rows, [{"problem": "task", "replicate": 3}])
        self.assertEqual([(call.action, call.text, call.seed) for call in seen],
                         [(reader.action, reader.text, 1012), (answerer.action, answerer.text, 1032)])

    def test_within_rollout_contrast_is_zero_for_group_credit(self):
        outputs = [{"problem": "task", "episode": "rollout", "wave": 1, "reader": reader, "share": reader,
                    "text": text, "advantage": .25} for reader, text in enumerate(("VALUE: Gold", "NONE"))]
        aliases = {"task": [{"gold"}, {"silver"}]}
        contrast = reader_contrast(outputs, aliases)
        self.assertEqual(contrast["r_within"], 0.)
        self.assertEqual(contrast["exact_share"], .5)
        outputs[1]["advantage"] = -.25
        self.assertEqual(reader_contrast(outputs, aliases)["r_within"], 1.)
        self.assertEqual(credit_curve({1: contrast, 2: contrast, 3: contrast})["C_K"], 0.)


if __name__ == "__main__":
    unittest.main()
