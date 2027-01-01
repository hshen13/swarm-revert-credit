"""Offline tests. Negative cases mutate private in-memory copies of anonymous counts only."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch
import importlib.util


spec = importlib.util.spec_from_file_location("_mu62", Path(__file__).with_name("check.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def test_complete_anonymous_release(self):
        result = audit.check(["R0-s1"])
        r = result["runs"]["R0-s1"]
        self.assertFalse(result["first_update"]["1"]["compared"])
        self.assertEqual(r["updates"], 8)
        self.assertEqual(r["rollouts"], 512)
        self.assertEqual(r["pins"], audit.ANCHOR)
        self.assertGreaterEqual(r["joint_either_replay"], r["joint_RD_insertion"])
        self.assertEqual(r["static_credit"]["binary"], 0)

    def test_reject_damage(self):
        pristine = audit._load("R0-s1")
        for case in ("subset", "checkpoint", "review", "union", "header", "hash", "denominator",
                     "flags", "sign", "partition", "board", "saved", "joint", "delta", "counter",
                     "order", "step", "scope", "initial", "support", "totals", "extra"):
            docs, pins = deepcopy(pristine)
            rec, decomp, rescue = (docs[k] for k in ("receipt", "decomposition", "rescue"))
            a, b = decomp["steps"][0]["counts"], rescue["steps"][0]["counts"]
            if case == "subset": rescue["steps"].pop()
            if case == "checkpoint": rec["checkpoint"]["adapter_model.safetensors"] = "0"*64
            if case == "review": rec["review"] = ["test"]
            if case == "union": docs["1"]["union_sha256"] = "0"*64
            if case == "header": rescue["partial"] = True
            if case == "hash": pins["4"] = "0"*64
            if case == "denominator": rec["optimizer_steps"] -= 1
            if case == "flags": a["binary"] = 1
            if case == "sign": a["positive"] = 1
            if case == "partition": rescue["baseline"]["self_only"] += 1
            if case == "board": rescue["board_and_root"]["roots"] = 0
            if case == "saved": b["saved_direct"] = 10000
            if case == "joint": b["joint"] = 10000
            if case == "delta": docs["2"]["contrasts"]["interaction"]["sum_signed"] += 1
            if case == "counter": a["inserted"] = True
            if case == "order": decomp["steps"].reverse()
            if case == "step": docs["8"]["step"] = 7
            if case == "scope": docs["3"]["training_only"] = False
            if case == "initial": rec["initial"] = "f"*64
            if case == "support": docs["1"]["contrasts"]["RD_vs_R0"]["affected_questions"] = 17
            if case == "totals": decomp["totals"]["nonbinary"] += 1
            if case == "extra": rescue["totals"]["extra"] = 1
            with self.subTest(case), self.assertRaises(ValueError):
                audit._run("R0-s1", docs, pins)

    def test_only_approved_heads(self):
        for names in ([], ["S-s1", "S-s1"], ["S-s0"], ["RD-s6"], ["F-GS-s1"], ["../R0-s1"]):
            with self.subTest(names), self.assertRaises(ValueError):
                audit.check(names)

    def test_matching_within_seed_only(self):
        # Stub the checked first-step summary, without creating any receipts.
        with patch.object(audit, "_load", return_value=()), patch.object(
            audit, "_run", side_effect=lambda name: ({}, (name[-1], 7))
        ):
            heads = [f"{a}-s{s}" for s in "12345" for a in ("F-CS", "S", "RD", "R0")]
            result = audit.check(heads)
            self.assertTrue(all(x["complete_four_arms"] for x in result["first_update"].values()))
        with patch.object(audit, "_load", return_value=()), patch.object(
            audit, "_run", side_effect=lambda name: ({}, ("same", int(name == "RD-s1")))
        ), self.assertRaisesRegex(ValueError, "first-step drift"):
            audit.check(["R0-s1", "RD-s1"])


if __name__ == "__main__":
    unittest.main()
