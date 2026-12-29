"""CPU checks for the cap-only evaluator and Amendment 35 readouts."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from swarm import ours_a35 as a35
from swarm import ours_a35_report as report
from swarm.engine import Request
from swarm.ours_v3 import read
from swarm.runtime import write_json


class Amendment35Tests(TestCase):
    def test_saved_check_covers_each_reference_and_split(self):
        plan = read(a35.OUT / "plan.json")
        check = read(a35.CHECK)
        self.assertTrue(check["passed"])
        for block, data in plan["blocks"].items():
            self.assertCountEqual(data["order"], a35.LABELS)
            for splits in check["rows"][block].values():
                for split, rows in splits.items():
                    self.assertEqual([row["problem"] for row in rows], data["splits"][split])
                    self.assertTrue(all(row["new_cap"] == 4096 and row["old_cap"] < 4096 for row in rows))
                    self.assertTrue(all(("saved" in row) == (block != "1" or split == "H300")
                                        for row in rows))

    def test_runtime_uses_checked_requests_and_recorded_stacks(self):
        plan = read(a35.OUT / "plan.json")
        for block in a35.BLOCKS:
            for label in a35.LABELS:
                with self.subTest(block=block, label=label), patch.object(a35.e1, "evaluate_checkpoint") as run:
                    a35.evaluate(block, label)
                    entry, _, splits = run.call_args.args
                    self.assertEqual(entry["label"], a35.LABELS[label])
                    self.assertEqual(run.call_args.kwargs["stack_source"],
                                     plan["blocks"][str(block)]["saved_summaries"][label])
                    self.assertEqual([len(items) for items, _ in splits.values()], [50, 300])
                    build = run.call_args.kwargs["request_builder"]
                    if label == "S u8":
                        self.assertIsNone(build)
                    else:
                        for items, _ in splits.values():
                            self.assertEqual(build(items[0]).cap, 4096)

    def test_request_check_rejects_other_changes(self):
        item = a35.items_for(a35.stage_d.MUSIQUE)["dev50"][0]
        old = Request(item.id, "episode", "reference", "prompt", 1, 1024)
        altered = replace(old, cap=4096, seed=2)
        with patch.object(a35, "reference_request", side_effect=[old, altered]):
            with self.assertRaisesRegex(ValueError, "request differs beyond the cap"):
                a35.request_pair(a35.QWEN, a35.stage_d.MUSIQUE, "default", item, {}, {})

    def test_predictions_use_registered_em_and_raw_anchor_ratio(self):
        direct = {"em": .324}
        default = {"em": .51, "cut_share": .05, "mean_seconds": 7.1,
                   "paired_s_minus_reference": {"mean": -.097, "ci95": [-.17, -.02]},
                   "previously_cut": 67, "previously_cut_em": .35,
                   "s_time_over_reference": {"raw": .199, "probe_normalized": .3}}
        rows = {"direct-4096": {"H300": direct}, "default-4096": {"H300": default}}
        self.assertTrue(all(row["status"] == "met" for row in report.predictions(1, rows).values()))
        del default["s_time_over_reference"]
        self.assertEqual(report.predictions(1, rows)["V3"]["status"], "n/a")

    def test_raw_and_probe_normalized_ratios_use_the_same_questions(self):
        anchor = {"tasks": {"a": {"seconds": 1, "block": 1}, "b": {"seconds": 3, "block": 2}},
                  "probe_seconds_per_step": [.1, .2]}
        direct = {"tasks": {"a": {"seconds": 2, "block": 1}, "b": {"seconds": 6, "block": 2}},
                  "probe_seconds_per_step": [.2, .4]}
        self.assertEqual(report.timing(anchor, direct, ["a", "b"]), {"raw": .5, "probe_normalized": 1.0})

    def test_report_pairs_against_original_swarm_and_scores_saved_cut_subset(self):
        with TemporaryDirectory(dir=a35.OUT) as temporary, patch.object(a35, "OUT", Path(temporary)):
            plan = read(a35.CHECK.parent / "plan.json")
            ids = plan["blocks"]["1"]["splits"]["H300"]
            label = "default-4096"
            original = read(a35.saved_folder(1, label, "H300") / "a25_summary.json")
            path = a35.folder(1, label) / "H300" / "a25_summary.json"
            write_json(path, original)
            summary = report.summarize(1, label, "H300", ids)
        self.assertEqual(summary["previously_cut"], 67)
        self.assertEqual(summary["previously_cut_em"], 0)
        self.assertAlmostEqual(summary["registered_s_em"], 124 / 300)
        self.assertAlmostEqual(summary["paired_s_minus_reference"]["mean"], -10 / 300)
