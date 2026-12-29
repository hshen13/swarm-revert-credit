"""CPU fixtures for the registered Amendment 28 teacher and optimizer."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from swarm import ours_a19_train as a19, ours_a22 as a22, ours_a24 as a24, ours_a26 as a26
from swarm import ours_a28_eval as evaluation, ours_a28_teacher as teacher, ours_a28_train as training
from swarm.ours_a12 import minibatches
from swarm.ours_a21 import tokenize_qwen
from swarm.ours_v3 import read, reference_request
from swarm.tasks import Problem
from swarm.training import ppo_loss, token_advantages


class TeacherOnWhiteboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(a22.OUT / "S/update_1/rollout.json")["rows"]
        cls.items = {item.id: item for item in a19.stage_d.train_items(
            dict.fromkeys(row["problem"] for row in cls.rows))}

    def test_note_request_keeps_reference_seed_and_full_evidence(self):
        item = next(iter(self.items.values()))
        settings = read(a19.REFERENCE_PLAN)
        request = teacher.note_request(item, settings)
        self.assertEqual(request, replace(reference_request(a19.QWEN, "long_thinking", item, settings),
                                          adapter=False))
        self.assertEqual((request.thinking, request.cap), (True, 8192))
        self.assertTrue(all(passage in request.text for passage in item.evidence))
        self.assertEqual(len(set(teacher.schedule())), 128)

    def test_note_filter_keeps_thinking_through_the_final_answer(self):
        item = Problem("musique:toy", "T1", "train", "Question?", ("Springfield", "Spring Field"))
        completion = "<think>\nAnswer: decoy\n</think>\nFinal answer: Spring Field\nExtra text.\n"
        call = {"text": completion, "finish": "stop", "completion_tokens": 20, "start": 0., "end": 1.}
        self.assertEqual(teacher.note_result(item, call)["note"], completion.split("\nExtra text.")[0])
        self.assertIsNone(teacher.note_result(item, {**call, "finish": "length"})["note"])
        self.assertIsNone(teacher.note_result(item, {**call, "completion_tokens": 8192})["note"])
        self.assertIsNone(teacher.note_result(item, {**call, "text": "<think>\nAnswer: Springfield\n</think>"})["note"])

    def test_paired_requests_only_add_note_to_teacher_user_turn(self):
        tokenizer = tokenize_qwen()
        for row in self.rows[:2]:
            for call in a19.stage_d.all_calls(row):
                original = call["prompt_ids"]
                completion = call["completion_ids"]
                if not completion:
                    continue
                pair = {"prompt_ids": original, "completion_ids": completion, "note": "<think>reason</think>\nAnswer: B"}
                old, taught = teacher.score_requests(tokenizer, [pair])
                self.assertEqual(old.input_ids, original + completion)
                self.assertTrue(old.adapter)
                self.assertFalse(taught.adapter)
                self.assertEqual((old.temperature, taught.temperature), (1.0, 1.0))
                self.assertEqual(taught.prompt_score_tokens, len(completion))
                self.assertEqual(taught.input_ids[-len(completion):], completion)
                decoded = tokenizer.decode(taught.input_ids[:-len(completion)], clean_up_tokenization_spaces=False)
                expected = tokenizer.decode(original, clean_up_tokenization_spaces=False).replace(
                    teacher.USER_HEADER, teacher.USER_HEADER + teacher.NOTE_HEADER + pair["note"] + teacher.NOTE_FOOTER, 1)
                self.assertEqual(decoded, expected)

    def test_teacher_eligibility_uses_the_board_seen_by_the_answerer(self):
        item = Problem("musique:toy", "T1", "train", "Question?", ("Springfield",))
        card = {"value": "Springfield"}
        calls = [{"action": action} for action in ("NONE", "rejected", "MORE", "ANSWER")]
        row = {"waves": [
            {"readers": [{"call": calls[0]}, {"call": calls[1]}], "answerer_samples": [calls[2]],
             "board_before": [], "board": [card]},
            {"readers": [], "answerer_samples": [calls[3]], "board_before": [card], "board": [card]},
        ]}
        self.assertEqual(list(training.teacher_calls(row, item, solo=False)), [calls[0], calls[1], calls[3]])
        self.assertEqual(list(training.teacher_calls({"call": calls[2]}, item, solo=True)), [calls[2]])

    def test_beta_zero_matches_saved_s_update_weights_loss_and_gradient_exactly(self):
        scored = read(a22.OUT / "S/update_1/removals.json")
        original = a22.sync_weights(self.rows, self.items, scored)
        ratios = {a24.call_key(call): tuple((index + 1) / 128 for index in range(len(call["completion_ids"])))
                  for actions in original.values() for call, _ in actions}
        zero = training.apply_teacher(original, ratios, beta=0.)
        self.assertEqual(original, zero)
        for (_, old), (_, new) in zip(minibatches(self.rows, original), minibatches(self.rows, zero), strict=True):
            self.assertEqual(old, new)
            lengths = [len(call["completion_ids"]) for call, _ in old]
            width = max(lengths)
            mask = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
            current = torch.linspace(-3, 2, steps=len(old) * width).reshape(-1, width).requires_grad_()
            before = current.detach()[mask] + torch.linspace(-.5, .5, steps=sum(lengths))
            reference_weights = current.new_tensor([weight for _, weight in old])[:, None].expand_as(current)[mask]
            updated_weights = token_advantages(current, mask, new)
            reference_loss = ppo_loss(current[mask], before, reference_weights).sum() / 64
            updated_loss = ppo_loss(current[mask], before, updated_weights).sum() / 64
            self.assertTrue(torch.equal(reference_weights, updated_weights))
            self.assertTrue(torch.equal(reference_loss, updated_loss))
            first = torch.autograd.grad(reference_loss, current)[0]
            second = torch.autograd.grad(updated_loss, current)[0]
            self.assertTrue(torch.equal(first, second))

    def test_vector_advantages_mix_with_scalar_and_survive_zero_s_credit(self):
        calls = [{"completion_ids": [3, 4]}, {"completion_ids": [5]}]
        logp = torch.tensor([[-1., -.8], [-.2, 0.]])
        mask = torch.tensor([[True, True], [True, False]])
        weight = training.token_weights(0., (.5, -.3), 1.)
        actual = token_advantages(logp, mask, [(calls[0], weight), (calls[1], .2)])
        torch.testing.assert_close(actual, torch.tensor([.5, -.3, .2]))
        rows = [{"problem": f"task{i}"} for i in range(4)]
        shards = minibatches(rows, {"task0": [(calls[0], weight)], "task1": [(calls[1], (0.,))]})
        self.assertEqual(shards[0][1], [(calls[0], weight)])
        self.assertEqual(shards[1][1], [])

    def test_single_arm_collects_bl_1grpo_runtime(self):
        with patch.object(a19, "collect") as collect:
            training.collect_single(None, training.SINGLE, 7, out=training.OUT)
        collect.assert_called_once_with(None, "BL-1GRPO", 7, run_name=training.SINGLE, out=training.OUT)

    def test_t0_matches_e5a_eligible_reader_keys(self):
        tokenizer = tokenize_qwen()
        rows = read(a26.SAVED / "update_1/rollout.json")["rows"]
        baseline = read(a26.OUT / "E5a/update_1/reader_probabilities.json")["candidates"]
        for row in rows:
            item = self.items[row["problem"]]
            candidates = list(evaluation.candidate_pairs(row, item, tokenizer, "fixture"))
            self.assertEqual({(key[0], key[1], alias) for (key, alias, _, _), _ in candidates},
                             {(saved["wave"], saved["reader"], saved["alias"])
                              for saved in baseline.get(row["episode"], ())})
            for _, pair in candidates:
                self.assertEqual(pair["completion_ids"][-1], tokenizer.convert_tokens_to_ids("<|im_end|>"))

    def test_t0_gate_uses_paired_temperature_one_scores(self):
        readers = [{"problem": "x", "recorded_alias": True, "teacher": .5, "old": .3, "old_temperature_0_7": .8},
                   {"problem": "y", "recorded_alias": False, "teacher": .4, "old": .2, "old_temperature_0_7": .8}]
        update = {"readers": readers, "contributions": [], "scoring": {"gpu_seconds": 10.}}
        result = evaluation.gate_summary([update])
        self.assertTrue(result["gate_passed"])
        self.assertAlmostEqual(result["gate_delta"], .2)
        self.assertFalse(evaluation.gate_summary([])["gate_passed"])
