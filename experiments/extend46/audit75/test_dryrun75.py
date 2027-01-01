"""Failure injection on disposable SCRIPTED archives only, no labels or GPU."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import shutil
import unittest

import dryrun75 as d


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = TemporaryDirectory(prefix="test-sim75-")
        cls.addClassCleanup(scratch.cleanup)
        cls.home = Path(scratch.name).resolve()
        cls.root = cls.home/"baseline"
        cls.job = d._capture(cls.root)
        cls.meta = d._handoff(cls.root, cls.job)

    def test_complete_matches_previous_fixture(self):
        result = d._project(self.meta)
        self.assertIs(result["simulation"], True)
        self.assertNotIn("scores", result)
        self.assertEqual(result["counts"], dict(blocks=8, assigned=224, posted=8,
            unposted=60, uncalled=156, calls=386, base_calls=382, new=4, reused=12))
        self.assertEqual(result["packet"], d.PACKET)
        self.assertEqual(result["review"], d.REVIEW)

    def test_simulation_cannot_enter_live_interfaces(self):
        sheet, _, items = self.job["work"][0]
        key, positions = items[0]
        engine = d._engine()
        with self.assertRaisesRegex(ValueError, "LoRA role or handle differs"):
            d.b.run_live(engine, dict(root=self.root, mode="reader", adapter_id=1),
                         sheet, key["policy"], self.job["args"][1][0],
                         positions, key["protocol"], key["index"])
        self.assertFalse(engine.calls)
        with self.assertRaisesRegex(ValueError, "profile kind"):
            d.m.compile_plan(*self.job["args"], **self.job["kwargs"], simulation=False)
        with self.assertRaisesRegex(ValueError, "simulation boundary"):
            d.stream._stage(**self.meta, simulation=False)

    def test_existing_attempt_rejected_before_calls(self):
        with patch.object(d, "_engine", side_effect=AssertionError("repeated request")):
            with self.assertRaises(FileExistsError):
                d._capture(self.root)

    def test_partial_write_retained_without_ticket_or_resume(self):
        root = self.home/"interrupted"
        write = d.archive._put

        def fail(p, data):
            if p.name == "supplement.json.gz" and p.parent.name == "block-0000000001":
                raise OSError("scripted interruption")
            write(p, data)

        with patch.object(d.archive, "_put", fail):
            with self.assertRaisesRegex(OSError, "scripted interruption"):
                d._capture(root)
        raw = root/"raw"
        self.assertTrue((raw/"block-0000000000/commit.json").is_file())
        partial = raw/"block-0000000001"
        self.assertEqual([p.name for p in partial.iterdir()], ["outer.json.gz"])
        with self.assertRaises(FileExistsError):
            d._capture(root)
        with self.assertRaisesRegex(ValueError, "directory entries"):
            d._handoff(root, self.job)
        self.assertFalse((root/"out").exists())

    def test_missing_final_block_cannot_start_export(self):
        root = self.home/"missing"
        root.mkdir(mode=0o700)
        shutil.copytree(self.root/"raw", root/"raw",
                        ignore=shutil.ignore_patterns("block-0000000007"))
        with self.assertRaisesRegex(ValueError, "directory entries"):
            d._handoff(root, self.job)
        self.assertFalse((root/"out").exists())

    def test_reordered_or_incomplete_receipts_rejected(self):
        for substitute in (self.job["seals"][:-1], self.job["seals"][::-1]):
            with self.subTest(size=len(substitute)), self.assertRaisesRegex(ValueError, "changed rehearsal"):
                d._handoff(self.root, dict(self.job, seals=substitute))
        wrong = dict(self.job, tickets=self.job["tickets"][::-1])
        with self.assertRaises(ValueError):
            d._handoff(self.root, wrong)

    def test_export_interruption_is_not_recoverable_in_place(self):
        root = self.home/"interrupted-export"
        root.mkdir(mode=0o700)
        shutil.copytree(self.root/"raw", root/"raw")
        emit = d.packet.Writer.emit

        def interrupt(writer, i, block):
            if i == 1:
                raise OSError("scripted export failure")
            emit(writer, i, block)

        with patch.object(d.packet.Writer, "emit", interrupt):
            with self.assertRaisesRegex(OSError, "scripted export failure"):
                d._handoff(root, self.job)
        self.assertEqual([p.name for p in (root/"out").iterdir()], [d.packet.name(0)])
        with self.assertRaises(FileExistsError):
            d._handoff(root, self.job)
        self.assertFalse((root/"out"/d.packet.COMMIT).exists())

    def test_reassigned_protocol_order(self):
        altered = deepcopy(self.meta)
        plans = altered["plans"]
        plans["fixed"].reverse()
        altered["pins"]["plans"] = d.digest(plans)
        with self.assertRaises(ValueError):
            d._project(altered)

    def test_damaged_last_member_fails_before_projection(self):
        root = self.home/"bad-export"
        shutil.copytree(self.root/"out", root)
        last = root/d.packet.name(7)
        last.write_bytes(last.read_bytes()[:-1])
        with patch.object(d.stream, "_project", side_effect=AssertionError("accepted incomplete packet")):
            with self.assertRaisesRegex(ValueError, "file type or length"):
                d._project(dict(self.meta, root=root))

    def test_new_activation_pin_changes_planned_identity(self):
        # Tests binding only. A digest is not proof of an effective adapter.
        changed = deepcopy(self.job["args"])
        changed[2][0]["activation"] = "f"*64
        altered, _ = d.m.compile_plan(*changed, **self.job["kwargs"], simulation=True)
        self.assertNotEqual(d.digest(altered), d.PLAN)
        with self.assertRaisesRegex(ValueError, "changed rehearsal"):
            d._handoff(self.root, dict(self.job, plan=altered))


if __name__ == "__main__":
    unittest.main()
