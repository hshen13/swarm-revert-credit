from collections import Counter
from math import sqrt

import unittest

from swarm import ours_a21 as law
from swarm.ours_a13_relay import run_item
from swarm.ours_a21_run import noise_inputs
from swarm.tasks import Problem

from test_ours_v4 import FakeEngine


class Amendment21Tests(unittest.TestCase):
    def test_cone_keeps_shared_child_and_removes_two_descendant_levels(self):
        board = [{"wave": wave, "reader": i, "value": value}
                 for i, (wave, value) in enumerate([(1, "root"), (1, "other"), (2, "branch"),
                                                     (2, "shared"), (3, "leaf"), (3, "safe")])]
        writes = {(2, 2): {"triggers": ["root"]}, (2, 3): {"triggers": ["root", "other"]},
                  (3, 4): {"triggers": ["branch"]}, (3, 5): {"triggers": ["shared"]}}
        assert law.cone(board, writes, 0) == ({0, 2, 4}, {3})


    def test_share_centers_within_situation_and_uses_whole_batch_energy(self):
        result = law.share([2, -1, 3], [1, 2, 2], {"a": [True, False, None]})["a"]
        assert result["p"] == 0.5
        assert result["denominator"] == sqrt(24)
        self.assertAlmostEqual(result["share"], 1.5 / sqrt(24))


    def test_probe_builder_reproduces_five_prompts_of_each_kind(self):
        tokenizer = law.tokenize_qwen()
        checked = Counter()
        for item in law.stage_d.problems():
            row = law.read(law.row_file(law.READOUTS[0], item))
            for wave, write in law.stage_d.reader_writes(row):
                kind = "triggered" if write["triggers"] else "wave1"
                if checked[kind] == 5 or (kind == "wave1" and wave["wave"] != 1):
                    continue
                ids = law.reader_prefix(tokenizer, item, row, wave, write["share"], write["triggers"])
                assert ids == write["call"]["prompt_ids"]
                checked[kind] += 1
            if checked == {"wave1": 5, "triggered": 5}:
                break
        assert checked == {"wave1": 5, "triggered": 5}


    def test_noise_requests_match_saved_evaluator_seeds(self):
        readers, distractors, _, positions = noise_inputs()
        assert all(req.temperature == 0 and req.cap == 32 for req in [query for query, _ in readers] + distractors)
        assert (len(distractors), sum(row["source"] == "repeatability" for row in positions)) == (32, 20)
        assert len(readers) >= 100

    def test_closed_reader_sees_one_parent_and_checks_only_its_ancestors(self):
        evidence = ("First\nThe route goes to Alpha.", "Second\nThe route goes to Beta.",
                    "Hub\nAlpha and Beta both connect to Gamma.")
        item = Problem("closed", "T1", "dev", "Where do the routes meet?", ("Gamma",), evidence, (0, 2))
        hands = item.policy_input().policy_evidence_indices(3)
        first = [{0: "VALUE: Alpha", 1: "VALUE: Beta", 2: "NONE"}[hand[0]] for hand in hands]
        engine = FakeEngine([first, ["VALUE: Alpha", "VALUE: Alpha"], ["ANSWER: Gamma"]])
        row = run_item(engine, item, 3, closed=True)
        queries = engine.batches[1]
        self.assertEqual(len(queries), 2)
        self.assertTrue(all("Board:" not in query.text for query in queries))
        self.assertNotEqual(queries[0].seed, queries[1].seed)
        self.assertEqual({write["triggers"][0]: write["check"] for write in row["waves"][1]["readers"]},
                         {"Alpha": "duplicate_value", "Beta": "posted"})
