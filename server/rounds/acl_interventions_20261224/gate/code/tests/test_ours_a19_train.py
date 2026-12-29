"""CPU checks for the shared Stage D baseline rollout and policy loss."""

import unittest
from unittest.mock import patch

import torch

from swarm import ours_a19_train as train
from swarm import ours_a19_c3 as c3
from swarm import ours_a19_atgrpo as atgrpo
from swarm import ours_a19_lead as lead
from swarm import ours_a19_ablation as ablation
from swarm import ours_a19_cosac as cosac
from swarm import ours_a19_mappo as mappo
from swarm.ours_a13_relay import run_item
from swarm.ours_a19_credit import magrpo_advantages
from swarm.tasks import Problem

from test_ours_a17 import ScoringEngine


class BaselineTrainingTests(unittest.TestCase):
    def test_mappo_replays_actor_and_trains_shared_adapter_and_value_head(self):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        config = Qwen3_5TextConfig(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                                  layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1,
                                  head_dim=8, pad_token_id=0)
        config._attn_implementation = "eager"
        policy = get_peft_model(Qwen3_5ForCausalLM(config), LoraConfig(r=2, target_modules=["o_proj"]))
        params = [param for param in policy.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=0.001)
        trainer = policy, optimizer, params, 0
        head, history = mappo.attach(trainer, None, False)
        original_head = head.weight.detach().clone()
        rows = []
        for idx in range(4):
            call = {"prompt_ids": [1, 2, 3], "completion_ids": [4 + idx, 5 + idx], "temperature": 0.7,
                    "sample_logprobs": [-1.0, -1.0]}
            rows.append({"problem": str(idx), "em": idx % 2, "waves": [
                {"readers": [], "answerer": True, "answerer_samples": [call]}]})
        with patch.object(mappo, "state_ids", return_value=[1, 2]), patch.object(torch.cuda, "synchronize"):
            result = mappo.train(ScoringEngine([]), trainer, "right", (head, history),
                                 {row["problem"]: None for row in rows}, rows)
        self.assertEqual(len(result["optimizer_steps"]), 8)
        self.assertTrue(history["mass"] > 0 and all(step["gradient_norm"] > 0 for step in result["optimizer_steps"]))
        self.assertFalse(torch.equal(original_head, head.weight))

    def test_one_agent_group_sees_full_evidence_with_independent_seeds(self):
        item = Problem("one", "T1", "train", "Where is Ada?", ("Berlin",),
                       ("Ada\nAda lives in Berlin.", "Others\nOther evidence."), (0,))
        engine = ScoringEngine([["ANSWER: Berlin", "ANSWER: Rome", "ANSWER: Berlin", "ANSWER: Rome"]])
        indexed = [(item, sample, {"replay": True, "label": "C:train:1"}) for sample in range(4)]
        rows = train.one_agent_batch(engine, indexed, 1)
        self.assertEqual(len({query.seed for query in engine.batches[0]}), 4)
        self.assertTrue(all(query.adapter and not query.thinking and "Other evidence." in query.text
                            for query in engine.batches[0]))
        self.assertEqual([row["em"] for row in rows], [1, 0, 1, 0])

    def test_removal_masks_reader_and_prevents_its_frontier_trigger(self):
        item = Problem("remove", "T1", "train", "Where does Ada work?", ("Berlin",),
                       ("Ada\nAda works at Central.", "Central\nCentral is based in Berlin."), (0, 1))
        owner = next(index for index, hand in enumerate(item.policy_input().policy_evidence_indices(2)) if 0 in hand)
        first = ["NONE"] * 2
        first[owner] = "VALUE: Central"
        factual = run_item(ScoringEngine([first, ["VALUE: Berlin"], ["ANSWER: Berlin"]]), item, 2,
                           replay=True, train_answerer=True, triggered_relay=True, answerer_samples=1)
        # Each variant has one request and ends without a second reader wave.
        engine = ScoringEngine([["NONE" if removed == owner else "VALUE: Central" for removed in range(2)],
                                ["ANSWER: Rome" if removed == owner else "ANSWER: Berlin" for removed in range(2)],
                                ["ANSWER: Rome"]])
        result = ablation.measure_batch(engine, {item.id: item}, [factual], solo=True)
        self.assertEqual(result["outcomes"][factual["episode"]], {"removed": [int(owner != s) for s in range(2)],
                                                                "solo": 0})
        self.assertEqual([len(batch) for batch in engine.batches], [2, 2, 1])
        self.assertEqual({request.action for request in engine.batches[0]}, {"wave:1:reader:0", "wave:1:reader:1"})
        self.assertNotIn("Ada works at Central.", engine.batches[1][owner].text)
        self.assertIn("Ada works at Central.", engine.batches[1][1 - owner].text)

    def test_cosac_fictitious_branches_never_score_gold(self):
        item = Problem("cosac", "T1", "train", "Where does Ada work?", ("Berlin",),
                       ("Ada\nAda works at Central.", "Central\nCentral is based in Berlin."), (0, 1))
        fallback = ScoringEngine([["NONE", "NONE"], ["ANSWER: Berlin"]])
        row = run_item(fallback, item, 2, replay=True, train_answerer=True, triggered_relay=True, answerer_samples=1)
        model = cosac.fit([row])
        engine = ScoringEngine([["NONE"] * 4, ["ANSWER: Berlin"] * 8])
        decision = next(c3.decisions([row]))
        with patch("swarm.ours_a13_relay.score_problem", side_effect=AssertionError("fictitious gold check")):
            measured = cosac.score_batch(engine, {item.id: item}, [decision], model)
        self.assertEqual(measured["events"][0]["advantage"], 0.0)
        self.assertEqual(measured["continuations"], 8)

    def test_lead_judge_confidence_and_ids(self):
        good = '{"id":"a","label":"helpful","confidence":0.9}'
        neutral = '{"id":"b","label":"harmful","confidence":0.79}'
        self.assertEqual(lead.labels(f"[{good},{neutral}]", ["a", "b"]), ({"a": 1, "b": 0}, True))
        self.assertEqual(lead.labels(f"[{good},{good}]", ["a", "b"]), ({}, False))
        self.assertEqual(lead.labels('[{"id":"a","label":[],"confidence":1}]', ["a"]), ({}, False))

    def test_lead_weights_full_answerer_trajectory_and_gates_each_reader(self):
        def call(action, tokens):
            return {"action": action, "completion_ids": list(range(tokens))}

        waves = [{"readers": [{"call": call("reader0", 2)}, {"call": call("reader1", 4)}],
                  "answerer": True, "answerer_samples": [call("answerer0", 2)]},
                 {"readers": [], "answerer": True, "answerer_samples": [call("answerer1", 4)]}]
        rows = [{"problem": "same", "episode": str(score), "em": score, "waves": waves} for score in (1, 0)]
        weights = lead.actions(rows, {"1": {"reader0": 1, "reader1": -1}}, 0)
        expected = [0.2, 0.0, 1 / 6, 1 / 6, -0.1, -0.05, -1 / 6, -1 / 6]
        for (_, actual), value in zip(weights, expected, strict=True):
            self.assertAlmostEqual(actual, value, places=5)

    def test_atgrpo_selects_using_format_and_credits_only_the_winning_path(self):
        item = Problem("atgrpo-test", "T1", "train", "Where is Ada?", ("Berlin",),
                       ("Ada\nAda lives in Berlin.", "Others\nOther evidence."), (0,))
        engine = ScoringEngine([["malformed", "VALUE: Unknown", "NONE", "NONE", *(["NONE"] * 4)],
                                ["MORE", "ANSWER: Rome", "ANSWER: Berlin", "ANSWER: Berlin"]])
        indexed = [(item, 0, {"replay": True, "train_answerer": True, "answerer_samples": 1,
                              "triggered_relay": True})]
        row, = atgrpo.collect_batch(engine, indexed, 2)
        groups = row["atgrpo_groups"]
        self.assertEqual(row["em"], 1)
        self.assertEqual([group["selected"] for group in groups], [1, 0, 2])
        self.assertEqual(groups[0]["locals"], [0, 0.2, 0.2, 0.2])
        self.assertEqual(groups[2]["locals"], [0, 0.2, 1, 1])
        self.assertEqual(row["waves"][0]["readers"][0]["check"], "sentence_not_located")
        for (_, weight), expected in zip(atgrpo.actions([row])[:4], [-4, 8, -2, -2], strict=True):
            self.assertAlmostEqual(weight, expected / 22 ** 0.5, places=5)
        for batch in engine.batches:
            self.assertEqual(len({request.seed for request in batch}), len(batch))

    def test_c3_replaces_one_reader_and_draws_independent_continuations(self):
        item = Problem("c3-test", "T1", "train", "Where does Ada work?", ("Berlin",),
                       ("Ada\nAda works at Central.", "Central\nCentral is based in Berlin."), (0, 1))
        original = ScoringEngine([["NONE", "NONE"], ["ANSWER: Rome"]])
        row = run_item(original, item, 2, replay=True, train_answerer=True,
                       triggered_relay=True, answerer_samples=1)
        reader = next(index for index, hand in enumerate(item.policy_input().policy_evidence_indices(2))
                      if 0 in hand)
        decision = next(event for event in c3.decisions([row]) if event[2] == reader)
        engine = ScoringEngine([["VALUE: Central"], ["ANSWER: Rome"] * 4,
                                ["VALUE: Berlin"] * 4, ["ANSWER: Berlin"] * 4])
        result = c3.evaluate_decisions(engine, {item.id: item}, [decision])
        event, = result["events"]
        self.assertEqual(event["returns"], [[0] * 4, [1] * 4])
        self.assertEqual(event["advantages"], [-1, 1])
        self.assertEqual(result["continuation_rollouts"], 8)
        self.assertEqual(engine.batches[0][0].input_ids, decision[3]["prompt_ids"])
        for batch in engine.batches:
            self.assertEqual(len({request.seed for request in batch}), len(batch))

    def test_c3_final_answerer_samples_are_scored_without_continuation(self):
        item = Problem("c3-terminal", "T1", "train", "Where is Ada?", ("Berlin",),
                       ("Ada\nAda lives in Berlin.", "Others\nOther evidence."), (0,))
        original = ScoringEngine([["NONE", "NONE"], ["ANSWER: Berlin"]])
        row = run_item(original, item, 2, replay=True, train_answerer=True,
                       triggered_relay=True, answerer_samples=1)
        engine = ScoringEngine([["MORE", "ANSWER: Berlin", "ANSWER: Rome"]])
        result = c3.evaluate_decisions(engine, {item.id: item}, [list(c3.decisions([row]))[-1]])
        event, = result["events"]
        self.assertEqual(event["returns"], [[1], [0], [1], [0]])
        self.assertAlmostEqual(event["advantages"][0], 2 / 3)
        self.assertEqual(result["continuation_rollouts"], 0)

    def test_drmas_uses_active_slot_moments_and_episode_invalid_penalty(self):
        call = {"completion_ids": [1], "text": "NONE"}
        reader = {"reader": 3, "check": "none", "call": call}
        malformed = {**reader, "reader": 7, "check": "format"}
        wave = {"answerer": None, "readers": [reader]}
        rows = [{"problem": "same", "em": 1, "waves": [wave, {**wave, "readers": [malformed]}]},
                {"problem": "same", "em": 1, "waves": [wave]}]
        self.assertEqual([round(weight, 3) for _, weight in train.drmas_actions(rows)], [-1, 0, 1])

    def test_drmas_rerun_does_not_penalize_reader_content_rejection(self):
        call = {"completion_ids": [1], "text": "VALUE: Unknown"}
        reader = {"reader": 3, "check": "sentence_not_located", "call": call}
        wave = {"answerer": None, "readers": [reader]}
        rows = [{"problem": "same", "em": 1, "waves": [wave]},
                {"problem": "same", "em": 1, "waves": [{**wave, "readers": [{**reader, "check": "posted"}]}]}]

        self.assertEqual([weight for _, weight in train.drmas_actions(rows)], [0, 0])
        original = train.drmas_actions(rows, penalize_content_rejections=True)
        self.assertEqual([round(weight, 3) for _, weight in original], [-1, 1])

    def test_all_f_tasks_are_covered_in_order_over_each_four_update_block(self):
        for start in (1, 5):
            tasks = train.stage_d.task_ids(start, "F")
            selected = [train.task_groups(train.stage_d.task_ids(step, "F"), step, 4)
                        for step in range(start, start + 4)]
            self.assertTrue(all(len(group) * 4 == len(tasks) for group in selected))
            self.assertEqual([task for group in selected for task in group], tasks)

    def test_training_runtime_records_one_answerer_action_with_the_factual_seed(self):
        item = Problem("baseline-test", "T1", "dev", "Where does Ada work?", ("Berlin",),
                       ("Ada\nAda works in Berlin.", "Other\nOther evidence."), (0,))
        engine = ScoringEngine([["NONE", "NONE"], ["ANSWER: Berlin"]])
        row = run_item(engine, item, 2, label="C:train:1", replay=True, train_answerer=True,
                       answerer_samples=1, triggered_relay=True)
        self.assertEqual(row["em"], 1)
        self.assertEqual(len(engine.batches[-1]), 1)
        self.assertEqual(row["waves"][-1]["answerer_samples"][0]["seed"], engine.batches[-1][0].seed)
        self.assertTrue(engine.batches[-1][0].adapter)

    def test_on_policy_joint_loss_uses_trajectory_mean_and_token_sum(self):
        weight = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.SGD([weight], lr=0.1)
        calls = [{"prompt_ids": [1], "completion_ids": [2], "scale": scale} for scale in (1, 2, 0)]
        rows = [{"problem": "same", "em": value, "calls": chosen}
                for value, chosen in ((1, calls[:2]), (0, calls[2:]))]

        def score(_policy, batch, *_):
            logp = torch.stack([weight * call["scale"] for call, _ in batch]).unsqueeze(1)
            return logp, torch.ones_like(logp, dtype=torch.bool)

        with patch.object(train.stage_d, "all_calls", side_effect=lambda row: row["calls"]), \
                patch.object(train, "training_replay_batches", side_effect=lambda _base, actions: [actions]), \
                patch.object(train, "replay", side_effect=score), patch.object(torch.cuda, "synchronize"):
            result = train.policy_gradient_step(None, optimizer, [weight], 0, "left", rows, magrpo_advantages)
        self.assertEqual(result["gradient_norm"], 0.75)
        self.assertAlmostEqual(float(weight.detach()), 0.075)
