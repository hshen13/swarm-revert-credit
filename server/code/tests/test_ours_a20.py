"""CPU tests for the latent-board likelihood estimator."""

import math
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from swarm import alias_scoring
from swarm import ours_a20 as latent
from swarm.ours_v3 import read
from swarm.runtime import write_json


class LatentBoardTests(unittest.TestCase):
    def test_posterior_over_twelve_orders_of_magnitude(self):
        scores = [1e-12, 1e-8, 0.05, 1.0]
        weights = latent.posterior([math.log(score) for score in scores])
        for actual, value in zip(weights, scores, strict=True):
            self.assertAlmostEqual(actual, value / sum(scores), delta=1e-14)

    def test_binary_scores_give_maxrl_coefficients(self):
        returns = [0, 1, 0, 1]
        logs = [0.0 if outcome else -math.inf for outcome in returns]
        self.assertEqual([weight - 0.25 for weight in latent.posterior(logs)],
                         [outcome / sum(returns) - 0.25 for outcome in returns])

    def test_alias_outcomes_sum_and_all_pre_final_messages_share_board_coefficient(self):
        def call(role, *tokens):
            return {"action": f"wave:1:{role}", "prompt_ids": [10], "completion_ids": tokens}

        reads = [call("reader:0", 1, 2), call("reader:1", 4)]
        decision, final = call("answerer", 5), call("answerer", 6)
        waves = [{"readers": [{"call": read} for read in reads], "answerer": decision,
                  "answerer_samples": [decision, call("answerer", 7)]},
                 {"readers": [], "answerer": final, "answerer_samples": [final]}]
        rows = [{"problem": "q", "replicate": index, "em": 0, "waves": waves} for index in range(4)]
        tokenizer = type("ToyTokenizer", (), {"eos_token_id": 255, "encode": lambda self, text, **_: list(text.encode())})()
        aliases = latent.alias_actions(tokenizer, rows[0], ["A", "A B", "A"])
        self.assertEqual([alias["completion_ids"][-1] for alias in aliases], [255, 255])
        self.assertEqual(len(aliases), 2)
        scores = [[math.log(x) for x in group] for group in ((0.2, 0.1), (0.1, 0.01), (0.1, 0.01), (0.1, 0.01))]
        actions, report = latent.weights_and_actions(rows, [aliases] * 4, scores)
        self.assertAlmostEqual(math.exp(report["boards"][0]["log_likelihood"]), 0.3)
        self.assertAlmostEqual(report["boards"][0]["weight"], 0.3 / 0.63)
        self.assertEqual([item for item, _ in actions[:3]], [*reads, decision])
        self.assertEqual(len({weight for _, weight in actions[:3]}), 1)
        self.assertAlmostEqual(actions[3][1] + actions[4][1], 0.3 / 0.63)
        self.assertNotIn(final, [action for action, _ in actions])


class AliasScoringTests(unittest.TestCase):
    def test_eager_restart_resumes_in_both_reference_and_remaining_batches(self):
        stack = {"max_num_batched_tokens": 12, "max_num_seqs": 64}
        engines = [Mock(stack=stack, load_seconds=2.0) for _ in range(4)]
        requests = [[] for _ in engines]

        def generate(batch, attempt):
            indices = [int(request.problem) for request in batch]
            requests[attempt].append(indices)
            if (attempt, indices) == (0, [4, 5, 6, 7]):
                raise RuntimeError("CUDA error: an illegal memory access was encountered")
            if (attempt, indices) == (1, [24, 25, 26, 27]):
                raise RuntimeError("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling cublasGemmEx")
            if (attempt, indices) == (2, [26, 27]):
                raise RuntimeError("CUDA error: an illegal memory access was encountered")
            return [{"prompt_tokens": 2, "cached_prompt_tokens": 0, "completion_tokens": 1,
                     "gpu_seconds": 0.1, "wall_seconds": 0.1, "prompt_suffix_log_likelihood": -index}
                    for index in indices]

        engines[0].generate.side_effect = lambda batch: generate(batch, 0)
        engines[1].generate.side_effect = lambda batch: generate(batch, 1)
        engines[2].generate.side_effect = lambda batch: generate(batch, 2)
        engines[3].generate.side_effect = lambda batch: generate(batch, 3)

        def fake_child(args, *, stdout, **_):
            self.assertIn("--resume-batches", args)
            split_batch = int(args[args.index("--split-batch") + 1]) if "--split-batch" in args else None
            split_parts = int(args[args.index("--split-parts") + 1]) if "--split-parts" in args else 2
            positional = args[5:10]
            try:
                alias_scoring.worker(*positional[:2], *map(Path, positional[2:]), resume_batches=True,
                                     split_batch=split_batch, split_parts=split_parts,
                                     split_reference="--split-reference" in args)
            except RuntimeError as error:
                stdout.write(str(error))
                return CompletedProcess(args, 1)
            return CompletedProcess(args, 0)

        boards = [[{"prompt_ids": [10], "completion_ids": [11]}]] * 32
        forward = Mock()
        with (TemporaryDirectory() as tmp,
              patch.object(alias_scoring, "qualified_engine", side_effect=engines),
              patch.object(alias_scoring, "run", side_effect=fake_child), patch("builtins.print")):
            result = alias_scoring.score(latent.QWEN, "adapter", boards, Path(tmp), forward, resume_batches=True)
        self.assertEqual(requests[0], [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(requests[1][:2], [[4, 5], [6, 7]])
        self.assertEqual(requests[1][-2:], [[20, 21, 22, 23], [24, 25, 26, 27]])
        self.assertEqual(requests[2], [[24, 25], [26, 27]])
        self.assertEqual(requests[3], [[26, 27], [28, 29, 30, 31]])
        self.assertEqual(result["log_scores"], [[-index] for index in range(32)])
        self.assertEqual(result["score_paths"], ["eager_vllm"] * 32)
        self.assertEqual(result["eager_vllm_resumed_batches"], 1)
        self.assertEqual(result["eager_vllm_retry_batch"], 1)
        self.assertEqual(result["load_seconds"], 8.0)
        forward.assert_not_called()
        for engine in engines:
            engine.close.assert_called_once()

    def test_other_cuda_errors_retry_without_training_forward(self):
        def fake_child(args, *, stdout, **_):
            if "--split-batch" not in args:
                write_json(Path(args[-2]), {"calls": []})
            stdout.write(message)
            return CompletedProcess(args, 1)

        for message in ("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED",
                        "CUDA error: an illegal instruction was encountered"):
            with (self.subTest(message=message), TemporaryDirectory() as tmp,
                  patch.object(alias_scoring, "run", side_effect=fake_child) as child, patch("builtins.print")):
                forward = Mock()
                with self.assertRaisesRegex(RuntimeError, "A60 alias scorer exited with code 1"):
                    alias_scoring.score(latent.QWEN, "adapter", [], Path(tmp), forward, resume_batches=True)
                self.assertEqual(child.call_count, 5)
                forward.assert_not_called()

    def test_worker_uses_eager_engine_and_bounded_requests(self):
        engine = Mock(stack={"max_num_batched_tokens": 16384, "max_num_seqs": 64}, load_seconds=2.0)

        def generate(requests):
            self.assertLessEqual(sum(len(request.input_ids) + request.cap for request in requests), 16384)
            self.assertTrue(all(request.input_ids[-2:] == [91, 42] for request in requests))
            return [{"prompt_tokens": len(request.input_ids), "cached_prompt_tokens": 0, "completion_tokens": 1,
                     "gpu_seconds": 0.1, "wall_seconds": 0.1, "prompt_suffix_log_likelihood": -1.0}
                    for request in requests]

        engine.generate.side_effect = generate
        with TemporaryDirectory() as tmp, patch.object(alias_scoring, "qualified_engine", return_value=engine) as load:
            root = Path(tmp)
            boards = [[{"prompt_ids": [1] * 5000, "completion_ids": [91, 42]}]] * 21
            write_json(root / "inputs.json", boards)
            alias_scoring.worker(latent.QWEN, "adapter", root / "inputs.json", root / "reference.json", root / "out.json")
            self.assertFalse(load.call_args.kwargs["prefix_cache"])
            self.assertFalse(load.call_args.kwargs["async_scheduling"])
            self.assertTrue(load.call_args.kwargs["enforce_eager"])
            self.assertEqual(load.call_args.kwargs["adapter_path"], "adapter")
            self.assertEqual(len(read(root / "reference.json")["calls"]), 20)
            self.assertEqual(len(read(root / "out.json")["calls"]), 21)
            self.assertGreater(engine.generate.call_count, 2)
            engine.close.assert_called_once()

    def test_illegal_access_fallback_requires_twenty_matching_boards(self):
        call = {"prompt_tokens": 2, "cached_prompt_tokens": 0, "completion_tokens": 1,
                "prompt_suffix_log_likelihood": -1.0}
        boards = [[{"prompt_ids": [10], "completion_ids": [11]}]] * 24

        def fake_child(args, *, stdout, **_):
            self.assertEqual(args[-4], "serving-adapter")
            if have_reference:
                write_json(Path(args[-2]), {"calls": [[call]] * 20, "inference_stack": {}, "load_seconds": 1.0})
            stdout.write("CUDA error: an illegal memory access was encountered")
            return CompletedProcess(args, 1)

        for have_reference, delta, passed in ((True, 0.0009, True), (True, 0.0011, False), (False, 0.0, False)):
            with (self.subTest(have_reference=have_reference, delta=delta), TemporaryDirectory() as tmp,
                  patch.object(alias_scoring, "run", side_effect=fake_child), patch("builtins.print")):
                root = Path(tmp)
                forward = Mock(side_effect=lambda batch: [[-1.0 + delta]] * len(batch))
                if passed:
                    result = alias_scoring.score(latent.QWEN, "serving-adapter", boards, root, forward)
                    self.assertEqual(result["score_paths"], ["training_forward"] * 24)
                    self.assertEqual(result["crosscheck"]["boards"], 20)
                    self.assertEqual([len(call.args[0]) for call in forward.call_args_list], [20, 4])
                else:
                    with self.assertRaisesRegex(RuntimeError, "A60 fallback"):
                        alias_scoring.score(latent.QWEN, "serving-adapter", boards, root, forward)
                    self.assertEqual(forward.call_count, int(have_reference))
