"""CPU coverage for the registered Stage D benchmark refactor."""

from dataclasses import replace
from itertools import islice
import json
import unittest
from unittest.mock import patch

from swarm import ours_a22, ours_a25_train, ours_a27_data as grid, ours_v4_train as stage_d
from swarm.engine import Engine
from swarm.ours_a12 import minibatches
from swarm.ours_a13 import evaluate_rows, hotpot_holder_counts
from swarm.ours_a13_relay import episode, run_batch
from swarm.ours_a16 import factual_options
from swarm.ours_a19_train import task_groups
from swarm.ours_a21_response import board_queries
from swarm.ours_a25_cpu import h300
from swarm.ours_a27_fit import TASKS
from swarm.ours_v3 import problems as musique_dev50, read
from swarm.policy import load_policy
from swarm.runtime import ROOT, snapshot
from swarm.scoring import score_problem
from swarm.tasks import Problem, load_problems


class StageDBenchmarks(unittest.TestCase):
    def test_qwen38_trainer_loads_native_text_config_after_serving(self):
        from transformers import AutoConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        from vllm.transformers_utils.config import get_config

        path = snapshot("qwen38")
        native_text = AutoConfig.from_pretrained(path, local_files_only=True).get_text_config()
        with (patch.dict(CONFIG_MAPPING._extra_content),
              patch.object(Qwen3_5ForCausalLM, "from_pretrained") as model_load,
              patch("peft.get_peft_model") as wrap):
            get_config(str(path), trust_remote_code=False)
            self.assertIsNot(type(AutoConfig.from_pretrained(path, local_files_only=True).get_text_config()),
                             Qwen3_5TextConfig)
            self.assertIs(load_policy("qwen38", "cuda"), wrap.return_value)
            trainer_config = model_load.call_args.kwargs["config"]
            self.assertIs(type(trainer_config), Qwen3_5TextConfig)
            self.assertEqual(trainer_config.to_dict(), native_text.to_dict())
            self.assertEqual(model_load.call_args.args, (path,))
            self.assertEqual(model_load.call_args.kwargs["attn_implementation"], "sdpa")

    def test_musique_s_saved_rollouts_reproduce_byte_for_byte(self):
        from transformers import AutoTokenizer

        class ReplayEngine(Engine):
            def __init__(self, rows):
                self.calls = {(row["episode"], call["action"]): call
                              for row in rows for call in stage_d.all_calls(row)}
                self.tokenizer = tokenizer

            def generate(self, requests):
                results = []
                for request in requests:
                    recorded = self.calls.pop((request.episode, request.action))
                    self_test.assertEqual(request.seed, recorded["seed"])
                    self_test.assertEqual(request.cap, recorded["cap"])
                    self_test.assertEqual(self.input_ids(request), recorded["prompt_ids"])
                    results.append(recorded)
                return results

        self_test = self
        tokenizer = AutoTokenizer.from_pretrained(snapshot("qwen35_9b"), local_files_only=True)
        for step in (1, 3):
            saved = read(ours_a22.OUT / "S" / f"update_{step}/rollout.json")["rows"]
            task_ids = list(dict.fromkeys(row["problem"] for row in saved))
            self.assertEqual(task_ids, task_groups(stage_d.task_ids(step, "F"), step, 4))
            items = {item.id: item for item in stage_d.train_items(task_ids)}
            engine = ReplayEngine(saved)
            replayed = run_batch(engine, [(items[row["problem"]], row["replicate"],
                                           {**factual_options(row), "replay": True, "answerer_samples": 1})
                                          for row in saved], stage_d.WIDTH)
            self.assertEqual(len(engine.calls), 0)
            for actual, expected in zip(replayed, saved, strict=True):
                self.assertTrue(json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False),
                                f"Changed MuSiQue replay for {expected['episode']}")
        self.assertEqual(stage_d.problems(), musique_dev50())
        self.assertEqual(stage_d.heldout_problems(), h300())

    def test_fit_cohort_reuses_s_board_credit_and_four_task_shards(self):
        from transformers import AutoTokenizer

        folder = ours_a22.OUT / "S/update_1"
        saved = read(folder / "rollout.json")["rows"]
        tasks = task_groups(stage_d.task_ids(1, "F"), 1, 4)[:TASKS]
        rows = [row for row in saved if row["problem"] in tasks]
        self.assertEqual(len(rows), 32)
        items = {item.id: item for item in stage_d.train_items(tasks)}
        tokenizer = AutoTokenizer.from_pretrained(snapshot("qwen38"), local_files_only=True)
        queries, factual, edits, _ = board_queries(tokenizer, rows, items, include_empty_factual=True)
        scored = read(folder / "removals.json")
        self.assertEqual(len(factual), len(rows))
        self.assertEqual(len(queries), len(factual) + len(edits))
        relevant_edits = [edit for edit in scored["edits"] if edit["episode"] in factual]
        self.assertEqual(set(edits), {(edit["episode"], edit["wave"], edit["reader"])
                                     for edit in relevant_edits})
        weights = ours_a22.sync_weights(rows, items, {**scored, "edits": relevant_edits})
        shards = minibatches(rows, weights)
        self.assertEqual([keys for keys, _ in shards], [tasks[i:i + 2] for i in range(0, TASKS, 2)])
        self.assertTrue(any(entries for _, entries in shards))

    def test_hotpot_schedule_and_empty_hands(self):
        dev, test = stage_d.problems(stage_d.HOTPOT), stage_d.heldout_problems(stage_d.HOTPOT)
        self.assertEqual((len(dev), len(test)), (50, 300))
        for split, items in (("dev", dev), ("test", test)):
            original = islice(load_problems(stage_d.HOTPOT, split), len(items))
            self.assertEqual([item.id for item in items], [item.id for item in original])
        tasks = [task_groups(stage_d.task_ids(step, "F", stage_d.HOTPOT), step, 4) for step in range(1, 9)]
        self.assertEqual(len({key for step in tasks for key in step}), 128)
        self.assertEqual({len(step) for step in tasks}, {16})
        item = dev[0]
        original = next(load_problems(stage_d.HOTPOT, "dev"))
        self.assertEqual(item, replace(original, supporting=(), reference=None))
        self.assertEqual(grid.hand_sizes(item), [1] * 10 + [0] * 6)
        self.assertEqual(item.policy_input().policy_evidence_indices(16),
                         original.policy_input().policy_evidence_indices(16))
        relay = episode(item, 16, triggered_relay=True)
        calls = next(relay)
        self.assertEqual(len(calls), 16)
        responses = [{"start": 0, "end": 1, "text": "VALUE: fictitious span"} for _ in calls]
        [answerer] = relay.send(responses)
        self.assertEqual(answerer.action, "wave:2:answerer")
        with self.assertRaises(StopIteration) as stopped:
            relay.send([{"start": 2, "end": 3, "text": "ANSWER: fictitious span"}])
        self.assertTrue(all(call["check"] == "sentence_not_located"
                            for call in stopped.exception.value["waves"][0]["readers"][10:]))

    def test_browsecomp_f1_scores_partial_answers(self):
        item = Problem("browsecomp_plus:toy", "T5", "test", "Question?", ("Boston Common",))
        self.assertEqual(score_problem("Boston", item), (0.0, 2 / 3))
        self.assertEqual(score_problem("The Boston Common", item), (1.0, 1.0))

    def test_browsecomp_document_cap_includes_document_heading(self):
        class WordTokenizer:
            def encode(self, text, *, max_length=None, **options):
                return text.split()[:max_length]

            def decode(self, words, **options):
                return " ".join(words)

        tokenizer = WordTokenizer()
        excerpt = grid.passage(tokenizer, "123", "word " * 600)
        self.assertEqual(excerpt.splitlines()[0], "Document 123")
        self.assertEqual(len(tokenizer.encode(excerpt)), 512)

    def test_browsecomp_raw_output_requires_private_directory(self):
        with self.assertRaisesRegex(ValueError, "raw evaluation rows"):
            evaluate_rows(None, ROOT / "results/a27", [], benchmark=grid.BENCHMARK)

    def test_hotpot_readout_labels_woken_holders_by_supporting_title(self):
        original = next(load_problems(stage_d.HOTPOT, "dev"))
        item = replace(original, supporting=(), reference=None)
        hands = item.policy_input().policy_evidence_indices(16)
        holder = next(slot for slot, hand in enumerate(hands) if set(hand).intersection(original.supporting))
        row = {"problem": item.id, "share_count": 16, "waves": [
            {"readers": []}, {"readers": [{"reader": holder, "triggers": ["seed"], "posted": True},
                                          {"reader": 15, "triggers": ["seed"], "posted": False}]},
        ]}
        with patch("swarm.ours_a13.annotations", side_effect=AssertionError("MuSiQue labels")):
            self.assertEqual(hotpot_holder_counts([row], [item]), {"woken_holder_outputs": 1, "woken_holder_posts": 1})

    def test_hotpot_heldout_checkpoint_is_final_only(self):
        item = stage_d.problems(stage_d.HOTPOT)[0]
        answerer = {"waves": [{"answerer": {"seed": 17}}]}
        with (patch.object(stage_d, "problems", return_value=[item]),
              patch.object(stage_d, "heldout_problems", return_value=[item]) as heldout,
              patch.object(ours_a25_train, "evaluate_rows") as evaluate,
              patch.object(ours_a25_train, "read", return_value=answerer)):
            ours_a25_train.evaluate_checkpoint(None, "S", 4, benchmark=stage_d.HOTPOT)
            heldout.assert_not_called()
            ours_a25_train.evaluate_checkpoint(None, "S", 8, benchmark=stage_d.HOTPOT)
        self.assertEqual([call.args[1].parent.name for call in evaluate.call_args_list],
                         ["dev50", "dev50", "dev50", "dev50", "H300", "H300"])
        self.assertEqual(evaluate.call_args.kwargs["final_seeds"], {item.id: 17})
