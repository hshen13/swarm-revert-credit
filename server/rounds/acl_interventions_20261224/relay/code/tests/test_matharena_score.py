"""CPU comparisons against the confined, pinned MathArena checker."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from swarm.matharena_score import SANDBOX, Comparison, compare, score_answer


class MathArenaScoreTests(unittest.TestCase):
    def test_timeout_counts_as_wrong_with_sparse_counts(self):
        problem = SimpleNamespace(id="arxivmath_training:example", split="dev", answers=("1",))
        counts = {"answers": 0}
        exclusions = {"sets": {"arxivmath_training/dev": {"scorable": True, "excluded_ids": []}}}
        with (patch("swarm.matharena_score.require_gold"),
              patch("swarm.matharena_score.t2_exclusions", return_value=exclusions),
              patch("swarm.matharena_score.compare", return_value=Comparison(failure="timeout"))):
            result = score_answer("2", problem, counts)
            score_answer("3", problem, counts)
        self.assertFalse(result.equal)
        self.assertEqual(counts, {"answers": 2, "timeout": 2})

    def test_equivalent_latex_and_decimal(self):
        result = compare(r"\frac{1}{2}", "0.5")
        self.assertTrue(result.parsed)
        self.assertTrue(result.equal)
        self.assertIsNone(result.failure)

    def test_unequal_pairs(self):
        pairs = [("0", "1"), ("-1", "1"), ("2.5", "2.05"), (r"\frac{1}{2}", r"\frac{2}{3}"),
                 ("x+1", "x-1"), (r"\sqrt{2}", r"\sqrt{3}"), ("(1,2)", "(1,3)"),
                 ("[0,1]", "[0,1)"), ("2^3", "2^4"), ("3.141", r"\pi")]
        for answer, gold in pairs:
            with self.subTest(answer=answer, gold=gold):
                result = compare(answer, gold)
                self.assertTrue(result.parsed)
                self.assertFalse(result.equal)
                self.assertIsNone(result.failure)

    def test_python_statements_and_large_expression_score_incorrect(self):
        SANDBOX.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=SANDBOX) as directory:
            sentinel = Path(directory) / "sentinel.txt"
            sentinel.write_text("7")
            sentinel.parent.chmod(0o711)
            sentinel.chmod(0o666)
            inputs = (f"import os\nwith open({str(sentinel)!r}, 'w') as stream:\n    stream.write('8')",
                      f"with open({str(sentinel)!r}) as stream:\n    print(stream.read())",
                      "import socket\nsocket.socket()", "while True:\n    pass", "2^1000000000")
            for answer in inputs:
                with self.subTest(answer=answer):
                    self.assertFalse(compare(answer, "7").equal)
            self.assertEqual(sentinel.read_text(), "7")
