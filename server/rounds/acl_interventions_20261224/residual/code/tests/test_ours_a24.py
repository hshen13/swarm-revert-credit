"""CPU checks for equal-step baseline credit and replay."""

from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from swarm import ours_a19_train as a19
from swarm import ours_a24 as a24
from swarm import ours_a24_report as report
from swarm.ours_v3 import read
from swarm.training import ppo_loss


def toy_batch():
    rows = []
    for task in range(16):
        for sample in range(4):
            seed = 8 * task + 2 * sample
            reader = {"action": "wave:1:reader:0", "seed": seed, "text": "VALUE: Berlin",
                      "prompt_ids": [1], "completion_ids": [2, 3]}
            answerer = {**reader, "action": "wave:1:answerer", "seed": seed + 1, "text": "ANSWER: Berlin"}
            alternative = {**reader, "seed": seed + 1000, "text": "NONE"}
            rows.append({"problem": str(task), "episode": f"{task}/{sample}", "width": 1, "em": sample % 2,
                         "waves": [{"wave": 1, "readers": [{"reader": 0, "share": 0, "check": "posted",
                                                            "call": reader}], "answerer": answerer,
                                    "answerer_samples": [answerer], "final_answerer": True}],
                         "atgrpo_groups": [{"alternatives": [reader, alternative], "selected": 0,
                                            "locals": [0.2, 0.2]}]})
    return rows


class EqualStepsTests(unittest.TestCase):
    def test_all_arms_keep_a19_advantages(self):
        for arm in a24.ARMS.values():
            with self.subTest(arm=arm), TemporaryDirectory() as temporary, ExitStack() as stack:
                root = Path(temporary)
                rows = toy_batch()
                if arm == "BL-1GRPO":
                    rows = [{"problem": row["problem"], "em": row["em"], "replicate": index % 4,
                             "call": row["waves"][0]["answerer"]} for index, row in enumerate(rows)]
                rollout = {"rows": rows}
                stack.enter_context(patch.object(a19.stage_d, "train_items", return_value=[]))
                if arm in ("BL-SHARP", "BL-CCPO"):
                    ablated = {row["episode"]: {"removed": [0], "solo": 0} for row in rows}
                    stack.enter_context(patch.object(a19.ablation, "measure", return_value=(ablated, {})))
                if arm in ("BL-C3", "BL-COSAC"):
                    actions = []
                    for row in rows:
                        call = row["waves"][0]["readers"][0]["call"]
                        actions.append((call, 0.25))
                        if arm == "BL-C3":
                            actions.append(({**call, "seed": call["seed"] + 2000, "problem": row["problem"],
                                             "episode": row["episode"]}, -0.25))
                    target = patch.object(a19, "c3_actions", return_value=(actions, {})) if arm == "BL-C3" else (
                        patch.object(a19.cosac, "collect_actions", return_value=(actions, {})))
                    stack.enter_context(target)
                if arm == "BL-LEAD":
                    judges = dict.fromkeys((*a19.TOKEN_FIELDS, "gpu_seconds", "wall_seconds"), 0)
                    judges.update(calls=[], labels={})
                    stack.enter_context(patch.object(a19.lead, "judge_rollouts", return_value=judges))
                a19_actions = []

                def a19_step(_batch, _trainer, _padding, actions, **_):
                    a19_actions.extend(actions)
                    return {"mean_kl": 0.1}

                def mappo(_engine, _trainer, _padding, _critic, _items, rows, *, save_actions=a19_actions.extend):
                    states = [[{"old_value": 0.0}] for _ in rows]
                    history = {"mean_ema": 0.0, "square_ema": 0.0, "mass": 0.0}
                    a19.mappo.prepare(rows, states, history)
                    save_actions([action for sequence in states for state in sequence for action in state["actions"]])
                    return {"optimizer_steps": [{}] * 8}

                stack.enter_context(patch.object(a19.PolicyBatch, "step", a19_step))
                if arm == "BL-MAPPO":
                    stack.enter_context(patch.object(a19.mappo, "train", mappo))
                a19.optimize_arm(None, None, "right", arm, 1, root, rollout)
                with patch.object(a24, "source", return_value={}), patch.object(a24, "train_policy",
                        return_value={"optimizer_steps": [{"mean_kl": 0.1}] * 8}) as train:
                    a24.optimize(None, None, "right", arm, 1, root, rollout, None)
                outputs = read(root / "update_1/advantages.json")["outputs"]
                self.assertEqual([(event["seed"], event["advantage"]) for event in outputs],
                                 [(call["seed"], advantage) for call, advantage in a19_actions])
                if arm != "BL-MAPPO":
                    _, _, batch, shards = train.call_args.args
                    self.assertEqual(batch.dual_clip, 3.0 if arm == "BL-COSAC" else None)
                    self.assertEqual([tasks for tasks, _ in shards],
                                     [[str(task) for task in range(start, start + 4)] for start in (0, 4, 8, 12)])
                    self.assertEqual(sum(len(actions) for _, actions in shards), len(outputs))
                if arm in ("BL-ATGRPO", "BL-C3"):
                    self.assertTrue(any(not row["factual"] and row["reader"] == 0 for row in outputs))

    def test_eight_steps_reuse_the_pre_update_token_scores(self):
        weight = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.SGD([weight], lr=0.5)
        trainer = None, optimizer, [weight], 0
        calls = [{"prompt_ids": [1], "completion_ids": [2, 3]} for _ in range(4)]
        actions = [(call, 1.0) for call in calls]
        shards = [([str(idx)], [action]) for idx, action in enumerate(actions)]
        batch = a19.PolicyBatch(actions, 1)

        def score(_policy, batch, *_):
            values = weight.expand(len(batch), 2)
            return values, torch.ones_like(values, dtype=torch.bool)

        def replay_batches(_base, items):
            yield items

        with patch.object(a24, "replay", score), patch.object(a19, "replay", score), \
                patch.object(a24, "training_replay_batches", replay_batches), \
                patch.object(a19, "training_replay_batches", replay_batches), patch.object(torch.cuda, "synchronize"):
            result = a24.train_policy(trainer, "right", batch, shards)
        steps = result["optimizer_steps"]
        self.assertEqual([step["tasks"] for step in steps], [[str(idx)] for idx in range(4)] * 2)
        self.assertAlmostEqual(steps[0]["gradient_norm"], 2.0)
        self.assertTrue(all(step["gradient_norm"] == 0 for step in steps[1:]))
        self.assertEqual(result["old_policy_scoring"]["completion_tokens"], 8)

    def test_cosac_at_ratio_one_matches_a19_loss_and_gradient(self):
        policy = Mock()
        policy.disable_adapter.side_effect = nullcontext
        logp = torch.nn.Parameter(torch.tensor([[-1.1, -1.9], [-2.2, 0.0]]))
        optimizer = torch.optim.SGD([logp], lr=0.0)
        actions = [({"prompt_ids": [1], "completion_ids": [2, 3]}, -0.65),
                   ({"prompt_ids": [1], "completion_ids": [4]}, 0.35)]
        batch = a19.PolicyBatch(actions, divisor=2, kl_coefficient=0.001, dual_clip=3.0)
        mask = torch.tensor([[True, True], [True, False]])
        reference = logp.detach() - 0.25
        old = {id(call): values[valid] for (call, _), values, valid in zip(actions, logp.detach(), mask, strict=True)}
        trainer = policy, optimizer, [logp], 0
        with patch.object(a19, "training_replay_batches", return_value=[actions]), \
                patch.object(a19, "replay", side_effect=[(reference, mask), (logp, mask)] * 2), \
                patch.object(torch.cuda, "synchronize"):
            previous = batch.step(trainer, "right", actions)
            previous_gradient = logp.grad.clone()
            equal_step = batch.step(trainer, "right", actions, old_logp=old)
        self.assertEqual(equal_step["loss"], previous["loss"])
        self.assertEqual(equal_step["mean_kl"], previous["mean_kl"])
        self.assertEqual(equal_step["dual_clip"], 3.0)
        torch.testing.assert_close(logp.grad, previous_gradient)

    def test_cosac_second_clip_changes_only_negative_advantages_above_three(self):
        ratios = torch.tensor([0.6, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        logp = ratios.log().repeat(3).requires_grad_()
        old = torch.zeros_like(logp)
        advantage = torch.tensor([-2.0, 2.0, 0.0], dtype=logp.dtype).repeat_interleave(len(ratios))
        ordinary = ppo_loss(logp, old, advantage)
        dual = ppo_loss(logp, old, advantage, dual_clip=3.0)
        changed = ~torch.isclose(ordinary, dual, rtol=0, atol=1e-12)
        self.assertEqual(changed.nonzero().flatten().tolist(), [4])
        self.assertAlmostEqual(dual[4].item(), 6.0)
        self.assertAlmostEqual(dual[0].item(), 1.6)
        self.assertAlmostEqual(dual[-6].item(), -2.4)
        dual.sum().backward()
        self.assertAlmostEqual(logp.grad[2].item(), 4.0)
        self.assertEqual(logp.grad[4].item(), 0.0)

    def test_credit_signs_label_only_wave_one_and_match_the_holders_own_hops(self):
        event = {"problem": "q", "wave": 1, "share": 0, "text": "VALUE: Berlin", "advantage": 0.2}
        signs = report.class_credits(
            [event, {**event, "advantage": -0.4}, {**event, "text": "VALUE: Berlin is the city"},
             {**event, "share": 1}, {**event, "wave": 2, "advantage": 10}],
            {"q": [{"berlin"}, set()]})
        self.assertEqual([entry["sign"] for entry in signs.values()], ["−", "+", "+"])
        self.assertEqual([entry["count"] for entry in signs.values()], [2, 1, 1])

    def test_registered_outcomes_use_last_evaluation_and_require_eight_credit_updates(self):
        good = {"fill": 0.15, "exact_share": 0.25, "right_without_last": 2, "em_count": 21, "first_last": 13}
        arms = {arm: {"evaluations": {4: {**good, "em_count": 30}, 8: good}, "credits": {}}
                for arm in report.SWARMS}
        for arm in report.COUNTERFACTUAL:
            arms[arm]["evaluations"][8] = {**good, "first_last": 17}
        arms["BL-SHARP"]["evaluations"][8] = {**good, "first_last": 18}
        for arm in (*report.COUNTERFACTUAL, "BL-MaxRL", "BL-DrMAS-r2", "BL-ATGRPO-8"):
            positive = 7 if arm in report.COUNTERFACTUAL else 6
            arms[arm]["credits"] = {step: {"holder exact": {"sign": "+" if step <= positive else "−"}}
                                    for step in range(1, 9)}
        self.assertTrue(all(row["passed"] for row in report.predictions(arms).values()))
        del arms["BL-CCPO"]["credits"][8]
        self.assertIsNone(report.predictions(arms)["F5"]["passed"])
        arms["BL-COSAC"]["evaluations"][8] = {**good, "right_without_last": 1}
        self.assertFalse(report.predictions(arms)["U3"]["passed"])


if __name__ == "__main__":
    unittest.main()
