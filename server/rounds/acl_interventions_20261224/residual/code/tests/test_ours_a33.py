"""CPU fixtures for Amendment 33 checkpoint selection and rollout inputs."""

from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from swarm import ours_a19_ablation as ablation, ours_a19_train as a19, ours_a22 as a22, ours_a24 as a24, ours_a33 as a33
from swarm import ours_a33_grid_report as grid_report
from swarm.ours_a13_relay import run_batch
from swarm.ours_a25_cpu import SEED
from swarm.runtime import write_json

from test_ours_a17 import ScoringEngine


class DeterministicAnswers(ScoringEngine):
    def generate(self, requests):
        self.replies = iter([["NONE" if ":reader:" in request.action else "ANSWER: Berlin" for request in requests]])
        return super().generate(requests)


class Amendment33Tests(unittest.TestCase):
    def test_x1_uses_registered_checkpoints_and_splits(self):
        registered = [("BL-MaxRL", 8), ("BL-DrMAS-r2", 8), ("BL-MAPPO", 8), ("BL-ATGRPO-8", 4),
                      ("BL-LEAD-8", 8), ("BL-COSAC", 3), ("BL-C3-8", 1)]
        Random(SEED).shuffle(registered)
        plan = a33.x1_plan()
        self.assertEqual([(entry["label"], entry["step"]) for entry in plan["checkpoints"]], registered)
        for entry in plan["checkpoints"]:
            splits = ["dev50", "H300"] if entry["label"] in ("BL-COSAC", "BL-C3-8") else ["H300"]
            self.assertEqual(entry["splits"], splits)

    def test_training_collection_only_changes_sampling_seed(self):
        variants = a33.x2_plan()["variants"]
        self.assertEqual([v["seed_offset"] for v in variants.values()], [2000, 1000, 2000, 1000, 2000])
        with TemporaryDirectory(dir=a33.OUT.parent) as temp:
            for label, spec in variants.items():
                engines = [DeterministicAnswers([]), DeterministicAnswers([])]
                common = {"task_limit": 1, "out": Path(temp)}
                original = a19.collect(engines[0], spec["arm"], 1, run_name=f"{label}-original", **common)
                changed = a19.collect(engines[1], spec["arm"], 1, run_name=label,
                                      seed_offset=spec["seed_offset"], **common)
                offset = spec["seed_offset"]
                self.assertEqual(changed["seed_offset"], offset)
                self.assertEqual(engines[1].batches, [[replace(request, seed=request.seed + offset)
                                 for request in batch] for batch in engines[0].batches])
                for key in ("group_size", "injection_chosen", "injected", "distinct_outputs"):
                    self.assertEqual(original[key], changed[key])

    def test_variants_use_original_training_wrappers(self):
        with (patch.object(a33, "read", return_value=a33.x2_plan()), patch.object(a22, "cell") as sync,
              patch.object(a19, "cell") as baseline):
            a33.x2_train("S-s3")
            a33.x2_train("BL-CCPO-s2")
            a33.x2_train("BL-SHARP-s3")
        self.assertEqual(sync.call_args.args, ("S",))
        self.assertEqual(sync.call_args.kwargs["seed_offset"], 2000)
        self.assertEqual([call.args for call in baseline.call_args_list], [("BL-CCPO",), ("BL-SHARP",)])
        self.assertEqual([call.kwargs["seed_offset"] for call in baseline.call_args_list], [1000, 2000])
        self.assertTrue(all(call.kwargs["optimize"] is a24.optimize for call in baseline.call_args_list))

    def test_x2_cap_selects_latest_completed_update_for_e1(self):
        label = "BL-SHARP-s3"
        with TemporaryDirectory(dir=a33.OUT.parent) as temp, patch.object(a33, "X2", Path(temp)):
            root = Path(temp)
            write_json(root / "plan.json", a33.x2_plan())
            write_json(root / "training" / label / "update_5/summary.json", {"training_gpu_seconds": 2300})
            write_json(root / "training" / label / "update_6/rollout.json", {})
            self.assertEqual(a33.x2_update(label), 5)
            with patch.object(a33, "x2_hold_seconds", side_effect=[35_000, 13_000, 35_000]):
                self.assertEqual(a33.x2_budget(label, "train"), 0)
                self.assertEqual(a33.x2_budget(label, "eval"), 58_584)
            with patch.object(a33.e1, "evaluate_checkpoint") as evaluate:
                a33.x2_evaluate(label)
            entry, folder, splits = evaluate.call_args.args
            self.assertEqual(entry["step"], 5)
            self.assertEqual(folder, root / "evaluation" / label)
            self.assertEqual([(split, len(items)) for split, (items, _) in splits.items()],
                             [("dev50", 50), ("H300", 300)])
            self.assertEqual(evaluate.call_args.kwargs["stack_source"], entry["evaluation"])

    def test_hotpot_initial_boards_and_credit_paths(self):
        benchmark = a19.stage_d.HOTPOT
        with TemporaryDirectory(dir=a33.OUT.parent) as temp, \
                patch.object(a19, "p_injections", side_effect=AssertionError("MuSiQue injections")):
            out = Path(temp)
            for arm in ("S", "BL-CCPO", "BL-MAGRPO", "BL-SHARP", "BL-MaxRL"):
                engine = DeterministicAnswers([])
                rollout = a19.collect(engine, arm, 1, out=out, benchmark=benchmark, task_limit=1)
                self.assertEqual(len(rollout["rows"]), 4)
                self.assertEqual(rollout["injected"], [])
                self.assertTrue(all(row["waves"][0]["board_before"] == [] for row in rollout["rows"]))
                self.assertEqual(len(engine.batches[0]), 64)
                if arm == "BL-MAGRPO":
                    self.assertEqual(len(a22.magrpo_actions(rollout["rows"])), 1)
                elif arm != "S":
                    batch, costs = a19.prepare_policy_batch(engine, arm, 1, out / arm, rollout,
                                                            benchmark=benchmark)
                    self.assertTrue(batch.actions)
                    if arm in ("BL-CCPO", "BL-SHARP"):
                        self.assertEqual(costs["reader_removals"], 64)
                        self.assertEqual(costs["solo_calls"], 4 if arm == "BL-CCPO" else 0)

    def test_x3_uses_original_arm_wrappers_and_latest_checkpoint(self):
        with patch.object(a22, "cell") as sync, patch.object(a19, "cell") as baseline:
            for arm in a33.X3_ARMS:
                a33.x3_train(arm)
        self.assertEqual([call.args for call in sync.call_args_list], [("S",), ("BL-MAGRPO-8",)])
        self.assertEqual([call.args for call in baseline.call_args_list], [("BL-CCPO",), ("BL-SHARP",), ("BL-MaxRL",)])
        for call in sync.call_args_list + baseline.call_args_list:
            self.assertEqual(call.kwargs["benchmark"], a19.stage_d.HOTPOT)
            self.assertEqual(call.kwargs["evaluation_steps"], ())
        label = "BL-SHARP"
        with patch.object(a33, "grid_update", return_value=4), patch.object(a33.e1, "evaluate_checkpoint") as evaluate:
            a33.x3_evaluate(label)
            a33.x3_evaluate("long-thinking")
        checkpoint, folder, splits = evaluate.call_args_list[0].args
        self.assertEqual(checkpoint["step"], 4)
        self.assertEqual([(split, len(items)) for split, (items, _) in splits.items()],
                         [("dev50", 50), ("H300", 300), ("dev50_wave1", 50), ("H300_wave1", 300)])
        self.assertEqual(splits["H300_wave1"][1], folder / "H300")
        _, _, splits = evaluate.call_args_list[1].args
        self.assertEqual([(split, len(items)) for split, (items, _) in splits.items()], [("dev50", 50), ("H300", 100)])

    def test_x4_qwen38_readout_keeps_e1_cohorts_and_reference_settings(self):
        from swarm.ours_v4_stage_a import VALUE_A6_PLAN

        with patch.object(a33, "grid_update", return_value=5) as update, patch.object(
                a33.e1, "evaluate_checkpoint") as evaluate:
            a33.x4_evaluate("BL-CCPO")
            a33.x4_evaluate("long-thinking")
        update.assert_called_once_with(a33.X4, "BL-CCPO")
        entry, folder, runs = evaluate.call_args_list[0].args
        self.assertEqual(entry["step"], 5)
        self.assertEqual(entry["adapter"], "adapters/train_a33/musique/qwen38/BL-CCPO/update_5")
        self.assertEqual(runs["H300_wave1"][1], folder / "H300")
        for call in evaluate.call_args_list:
            self.assertEqual(call.kwargs, {"base": "qwen38", "memory": 0.90, "benchmark": a19.stage_d.MUSIQUE})
        reference, _, runs = evaluate.call_args_list[1].args
        self.assertEqual([item.id for item in runs["H300"][0]], [item.id for item in a33.h300()[:100]])
        with patch.object(a33.e1, "read", wraps=a33.e1.read) as read_plan:
            a33.e1.reference_rows(Mock(), reference, [], a33.X4, Mock(), base="qwen38")
        read_plan.assert_called_once_with(VALUE_A6_PLAN)

    def test_x4_projection_and_training_caps(self):
        plan = a33.x4_plan()
        self.assertEqual((plan["fit_tasks"], plan["tasks_per_update"]), (8, 16))
        self.assertGreaterEqual(plan["projected_updates_within_cap"], 4)
        order = [*a33.X4_ARMS, a33.e1.BASE, *a33.e1.REFERENCES]
        Random(SEED).shuffle(order)
        self.assertEqual(plan["evaluation_order"], order)
        with TemporaryDirectory(dir=a33.OUT.parent) as temp, patch.object(a33, "X4", Path(temp)):
            write_json(Path(temp) / "training/S/update_3/summary.json", {"training_gpu_seconds": 1300})
            with patch.object(a33, "hold_seconds", side_effect=[818, 42_500, 42_000, 818, 42_500]):
                self.assertEqual(a33.x4_budget("S", "train"), 0)
                self.assertEqual(a33.x4_budget("S", "eval"), 108_000 - 818 - 42_500 - 16)

    def test_x4_credit_keeps_table_1_scoring_and_closes_engine(self):
        from swarm import ours_a33_x4_train as train

        engine = Mock()
        scope = Mock()
        checkpoint = Path("previous_adapter")
        call = {"problem": "item"}
        rollout = {"rows": [call]}
        item = Mock(id="item")
        with TemporaryDirectory(dir=a33.OUT.parent) as temp, patch.object(train, "X4", Path(temp)), \
                patch.object(train.fit, "serving_adapter", return_value=checkpoint), \
                patch.object(train, "resident_engine", return_value=engine), patch.object(train, "select_adapter"), \
                patch.object(a19, "collect", return_value=rollout), \
                patch.object(a19.stage_d, "train_items", return_value=[item]), \
                patch.object(train, "source", side_effect=str), \
                patch.object(a22, "sync_scores", return_value={"scoring": {"gpu_seconds": 3}}) as score, \
                patch.object(a22, "sync_weights", return_value=scope):
            def check_closed(*args, **kwargs):
                engine.close.assert_called_once()
                return {"scoring": {"gpu_seconds": 3}}

            score.side_effect = check_closed
            _, weights, _ = train.collect_update("S", 2, checkpoint, {"settings": {"vllm_memory_fraction": 0.90}})
            self.assertIs(weights, scope)
            self.assertEqual(score.call_args.kwargs, {"base": "qwen38", "memory": 0.90, "checkpoint": checkpoint})
            batch = Mock(actions=[(call, 1.0)])
            with patch.object(a19, "prepare_policy_batch", return_value=(batch, {"gpu_seconds": 4})) as credit, \
                    patch.object(a24, "partition", return_value=([], [])) as partition:
                _, prepared, _ = train.collect_update("BL-CCPO", 2, checkpoint, {})
            self.assertEqual(prepared, (batch, []))
            credit.assert_called_once_with(engine, "BL-CCPO", 2, Path(temp) / "training/BL-CCPO", rollout)
            partition.assert_called_once_with(rollout["rows"], batch.actions)
            self.assertEqual(engine.close.call_count, 2)

    def test_x4_ccpo_rebuilds_replay_from_saved_credit_without_serving(self):
        from swarm import ours_a33_x4_train as train

        rollout = {"rows": [{"problem": "item"}]}
        batch = Mock(actions=[(rollout["rows"][0], 1.0)])
        outputs, shards = [{"advantage": 1.0}], [("item", batch.actions)]
        with TemporaryDirectory(dir=a33.OUT.parent) as temp, patch.object(train, "X4", Path(temp)), \
                patch.object(train, "resident_engine") as serving, \
                patch.object(train.fit, "serving_adapter") as export, \
                patch.object(a19, "prepare_policy_batch", return_value=(batch, {"gpu_seconds": 4})) as credit, \
                patch.object(a24, "partition", return_value=(outputs, shards)):
            folder = Path(temp) / "training/BL-CCPO/update_1"
            write_json(folder / "rollout.json", rollout)
            write_json(folder / "advantages.json", {"outputs": outputs})
            recorded = train.source(folder / "advantages.json")
            result = train.collect_update("BL-CCPO", 1, Path("initial_adapter"), {})
            self.assertEqual(result, (rollout, (batch, shards), {"gpu_seconds": 4, "advantages": recorded}))
            credit.assert_called_once_with(None, "BL-CCPO", 1, folder.parent, rollout)
            serving.assert_not_called()
            export.assert_not_called()

    def test_x4_predictions_require_registered_accuracy_and_holder_thresholds(self):
        rows = {"S": {"em": 0.40, "woken_holder_exact_share": 0.20},
                "BL-CCPO": {"em": 0.40, "woken_holder_exact_share": 0.12}}
        self.assertEqual(grid_report.x4_predictions(rows, {"mean": 0.04, "ci95": [0.01, 0.07]}),
                         {"Z13": True, "Z14": True, "Z15": True})
        rows["BL-CCPO"].update(em=0.41, woken_holder_exact_share=None)
        self.assertEqual(grid_report.x4_predictions(rows, {"mean": 0.04, "ci95": [0.00, 0.07]}),
                         {"Z13": False, "Z14": False, "Z15": None})

    def test_x3_exact_share_uses_woken_supporting_title_holders(self):
        from swarm.tasks import Problem

        item = Problem("hotpot:fixture", "T1", "test", "Question?", ("Berlin",), ("Support\nBerlin.", "Other\nBerlin."))
        hands = item.policy_input().policy_evidence_indices(16)
        support = hands.index((0,))
        other = hands.index((1,))
        writes = [{"reader": reader, "triggers": triggers, "call": {"text": text}}
                  for reader, triggers, text in ((support, ["seed"], "VALUE: Berlin"), (support, ["seed"], "NONE"),
                                                  (support, [], "VALUE: Berlin"), (other, ["seed"], "VALUE: Berlin"))]
        counts = grid_report.holder_exact({"share_count": 16, "waves": [{}, {"readers": writes}]}, item, {"Support"})
        self.assertEqual(counts, (1, 2))

    def test_removed_readers_share_factual_sampling_offset(self):
        item = a19.stage_d.train_items(a19.stage_d.task_ids(1, "F")[:1])[0]
        options = {"label": "C:train:1", "train_answerer": True, "triggered_relay": True}
        rows = run_batch(DeterministicAnswers([]), [(item, 0, options)], 2, seed_offset=2000)
        original, shifted = DeterministicAnswers([]), DeterministicAnswers([])
        ablation.measure_batch(original, {item.id: item}, rows, solo=True)
        ablation.measure_batch(shifted, {item.id: item}, rows, solo=True, seed_offset=2000)
        self.assertEqual(shifted.batches[-1], original.batches[-1])
        self.assertEqual(shifted.batches[:-1], [[replace(request, seed=request.seed + 2000)
                         for request in batch] for batch in original.batches[:-1]])
