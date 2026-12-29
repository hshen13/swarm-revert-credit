"""CPU coverage for the shared Arm F loss and diagnostics."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from swarm import ours_a12 as train, ours_a16 as branches, ours_a18 as arm_f
from swarm.ours_a13_train import answerer_credit
from swarm.ours_a13_relay import run_item
from swarm.ours_v4_train import task_ids
from swarm.tasks import Problem

from test_ours_a17 import ScoringEngine


class Amendment18Tests(unittest.TestCase):
    def test_shared_rollout_normalizer_and_role_gradient_norms(self):
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.SGD([parameter], lr=0)
        rows = [{"problem": str(i)} for i in range(8)]
        actions, old = {}, {}
        for row in rows:
            reader = {"action": "wave:1:reader:0", "prompt_ids": [1], "completion_ids": [2, 3]}
            answerer = {"action": "wave:2:answerer", "prompt_ids": [1], "completion_ids": [4, 5]}
            actions[row["problem"]] = [(reader, (0.25, 0.75)), (answerer, -0.25)]
            old.update({id(call): torch.zeros(2) for call in (reader, answerer)})

        def replay(policy, batch, *_):
            return policy.value.expand(len(batch), 2), torch.ones((len(batch), 2), dtype=torch.bool)

        with patch.object(train, "replay", side_effect=replay), patch.object(torch.cuda, "synchronize"):
            steps = train.optimize(SimpleNamespace(value=parameter, device="cpu"), optimizer, [parameter],
                                   0, "fixture", "qwen35_9b", rows, actions, old, shared_normalizer=True)
        self.assertEqual(len(steps), 8)
        for step in steps:
            self.assertEqual(step["rollout_normalizer"], 8)
            self.assertEqual(step["role_grad_norms"], {"reader": 0.25, "answerer": 0.125})
            self.assertEqual(step["grad_norm"], 0.125)

    def test_credit_keeps_raw_coefficients_for_both_roles(self):
        calls = [{"reward": 1, "advantage": 0.5, "completion_ids": [1]} for _ in range(3)]
        row = {"problem": "item", "waves": [{"answerer_samples": calls, "malformed_answerer_samples": 0,
                                              "distinct_answerer_outputs": 1}]}
        actions, _ = answerer_credit([row], unnormalized=True)
        self.assertEqual([weight for _, _, weight in actions], [0.5] * 3)

        row = {"problem": "item", "episode": "ep", "share_count": 1}
        call = {"completion_ids": [1, 2]}
        write = {"reader": 0, "call": call, "check": "posted"}
        wave = {"wave": 1}
        event = {"episode": "ep", "wave": 1, "reader": 0, "starts_value": True,
                 "posted": True, "factual_return": 0.75, "replay": {"return": 0.25}}
        item = SimpleNamespace(id="item", supporting=(),
                               policy_input=lambda: SimpleNamespace(policy_evidence_indices=lambda _: [()]))
        with patch.object(branches, "collect_branches", return_value=([event], 1, {})), \
                patch.object(branches.stage_c, "reader_writes", return_value=[(wave, write)]), \
                patch.object(branches.stage_c, "train_items", return_value=[item]), \
                patch.object(train, "training_replay_batches", side_effect=lambda base, actions: [actions]), \
                patch.object(train, "replay", return_value=(torch.tensor([[0.5]]).log(), None)):
            actions, stats = branches.reader_credit(None, None, "qwen35_9b", [row], 0, "fixture", None,
                                                    evaluator=True, unnormalized=True)
        expected = branches.advantages(True, True, 0.5, 0.75, 0.25, False)
        self.assertEqual(actions["item"], [(call, expected)])
        self.assertEqual(stats["advantages"]["first_token"]["mean"], expected[0])

    def test_large_repeatability_sd_is_only_reported(self):
        item = SimpleNamespace(id="task")
        row = {"waves": [{"wave": 1}, {"wave": 2}]}
        first = {("task", wave): {"return": 0.5, "calls": []} for wave in (1, 2)}
        second = {("task", wave): {"return": probability, "calls": []}
                  for wave, probability in ((1, 0.0), (2, 1.0))}
        with patch.object(arm_f, "evaluate_boards", side_effect=[(first, 1.0), (second, 1.0)]):
            result = arm_f.repeatability(None, [(item, row)])
        self.assertEqual(result["difference_sd"], 0.5)
        self.assertEqual(len(result["pairs"]), 2)
        self.assertNotIn("passed", result)

    def test_time_stop_uses_ungated_evaluation_and_strict_threshold(self):
        timing = arm_f.rollout_timing({"rows": [{"seconds": 2}, {"seconds": 3}], "wall_seconds": 1.7})
        self.assertEqual(timing["amortized_task_seconds"], 0.85)
        self.assertEqual(timing["mean_task_seconds"], 2.5)
        self.assertNotIn("time_limit_exceeded", timing)
        arm_f.log_rollout_timing(timing)
        summary = {"timing": {"task": {"mean": 1.64}}}
        arm_f.stop_after_evaluation(summary, 4)
        summary["timing"]["task"]["mean"] = 1.65
        with self.assertRaises(SystemExit) as stopped:
            arm_f.stop_after_evaluation(summary, 4)
        self.assertEqual(stopped.exception.code, arm_f.TIME_STOP)

    def test_final_board_scoring_draws_only_alias_requests(self):
        item = Problem("f5-test", "T1", "dev", "Where does Ada work?", ("Berlin", "Rome"),
                       ("Ada\nAda works in Berlin.", "Other\nOther evidence."), (0,))
        row = run_item(ScoringEngine([["NONE"] * 2, ["ANSWER: Berlin"]]), item, 2,
                       train_answerer=True, triggered_relay=True)
        for adapter in (False, True):
            engine = ScoringEngine([["ignored", "ignored"]])
            scores = arm_f.score_final_boards(engine, [(item, row)], adapter=adapter)
            self.assertEqual(len(engine.batches), 1)
            self.assertTrue(all(query.adapter == adapter and query.prompt_score_tokens > 0
                                for query in engine.batches[0]))
            self.assertEqual(scores["scores"][0]["problem"], item.id)

    def test_same_e_training_tasks(self):
        for update in range(1, 9):
            self.assertEqual(task_ids(update, "F"), task_ids(update, "E"))


if __name__ == "__main__":
    unittest.main()
