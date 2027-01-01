"""Temporary synthetic CPU archives only. No model, private inputs, scorer or labels."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys
import unittest
import weakref

import custody69 as c
from custody69 import archive, digest

sys.path.insert(0, str(c.D.parent/"audit67"))
import test_export67 as scripted


class Custody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u, cls.review, cls.packet = scripted._example()

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.plan, self.refs = deepcopy((self.u["plan"], self.u["seals"]))
        self.tickets = [digest(archive.save(self.root, i, ref["key"], *pair, simulation=True))
                        for i,(ref,pair) in enumerate(zip(self.refs, self.u["data"], strict=True))]
        self.pins = dict(plan_pin=digest(self.plan), manifest_pin=digest(self.refs),
                         tickets_pin=digest(self.tickets), simulation=True)

    def open(self, **kwargs):
        return c.reader(self.root, self.plan, self.refs, self.tickets, **dict(self.pins, **kwargs))

    def test_replay_scripted(self):
        load = self.open()
        self.assertEqual(len(load), 8)
        self.assertEqual(load.verify_all(), 8)
        for i in (7, 0, 2, 0):
            self.assertEqual(load(i), self.u["data"][i])
        # Same two-pass loader interface as export67.export. Real entry rejects fixture identities.
        packet = scripted.x.scripted(dict(self.u,data=load), **scripted._pins(self.u,self.review))
        self.assertEqual(packet, self.packet)
        self.assertEqual(load.verify_all(), 8)
        with self.assertRaises(ValueError):
            scripted.x.export(*self.u["args"],self.refs,**self.u["kwargs"],
                              **scripted._pins(self.u,self.review),load=load,
                              context=lambda pin:self.fail("scripted identity reached live verification"))

    def test_one_pair_at_a_time(self):
        class Tracked(dict):
            pass
        original = archive.read
        previous, seen = [], []
        def check(*args, **kwargs):
            self.assertTrue(all(ref() is None for ref in previous))
            pair = tuple(Tracked(obj) for obj in original(*args, **kwargs))
            previous[:] = [weakref.ref(obj) for obj in pair]
            seen.append(args[1])
            return pair
        with patch.object(archive, "read", new=check):
            load = self.open()
            self.assertEqual(seen, list(range(len(load))))
            self.assertTrue(all(ref() is None for ref in previous))
            load(0)
            load(0)
            self.assertEqual(seen[-2:], [0,0])

    def test_external_pins_and_snapshots(self):
        for k in ("plan_pin","manifest_pin","tickets_pin"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.open(**{k:"0"*64})
        for mode in (False,1,None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.open(simulation=mode)
        load = self.open()
        for index in (-1, True, 0.0, "0", len(load)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                load(index)
        self.plan["keys"].clear()
        self.refs.clear()
        self.tickets.clear()
        first = load(0)
        first[0]["block"].clear()
        self.assertEqual(load[0],self.u["data"][0])
        self.assertEqual(load.verify_all(),8)

    def test_consistent_but_invalid_metadata(self):
        for fault in ("swap_ticket","duplicate_ticket","wrong_digest","swap_manifest","reused_blob",
                      "reordered","duplicate_policy","mode","wrong_source","missing","bad_width","index"):
            plan, refs, tickets = deepcopy((self.plan,self.refs,self.tickets))
            if fault == "swap_ticket": tickets[0], tickets[1] = tickets[1], tickets[0]
            if fault == "duplicate_ticket": tickets[0] = tickets[-1]
            if fault == "wrong_digest": tickets[0] = "f"*64
            if fault == "swap_manifest": refs.reverse()
            if fault == "reused_blob": refs[1]["blob"] = refs[0]["blob"]
            if fault == "reordered":
                plan["keys"].reverse()
                refs.reverse()
                tickets.reverse()
            if fault == "duplicate_policy": plan["policies"][-1] = plan["policies"][0]
            if fault == "mode": plan["simulation"] = False
            if fault == "wrong_source": plan["source"] = "a"*64
            if fault == "missing":
                tickets.pop()
                refs.pop()
                plan["keys"].pop()
            if fault == "bad_width": plan["upper"]["assigned"] += 1
            if fault == "index": refs[0]["key"]["index"] = False
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                c.reader(self.root,plan,refs,tickets,plan_pin=digest(plan),manifest_pin=digest(refs),
                         tickets_pin=digest(tickets),simulation=fault != "mode")

    def test_reject_directory_extras(self):
        load = self.open()
        stray = self.root/"block-0000000008"
        stray.mkdir()
        with self.assertRaises(ValueError):
            self.open()
        with self.assertRaises(ValueError):
            load.verify_all()
        self.assertTrue(stray.is_dir())

    def test_keep_incomplete_block(self):
        folder = archive._path(self.root,7)
        file = folder/"commit.json"
        file.rename(folder/"interrupted.json")
        with self.assertRaises((ValueError,OSError)):
            self.open()
        self.assertFalse(file.exists())
        self.assertEqual({p.name for p in folder.iterdir()},
                         {"outer.json.gz","supplement.json.gz","interrupted.json"})

    def test_read_damage_is_fatal(self):
        load = self.open()
        file = archive._path(self.root,7)/"supplement.json.gz"
        raw = file.read_bytes()
        damaged = raw[:8]+bytes([raw[8]^1])+raw[9:]
        file.write_bytes(damaged)
        with self.assertRaises(ValueError):
            load(7)
        with self.assertRaises(ValueError):
            load(0)
        with self.assertRaises(ValueError):
            self.open()
        self.assertEqual(file.read_bytes(),damaged)

    def test_sidecar(self):
        path = archive._path(self.root,2)/"unexpected"
        path.write_bytes(b"interrupted")
        with self.assertRaises(ValueError):
            self.open()
        self.assertEqual(path.read_bytes(),b"interrupted")

    @unittest.skipUnless(os.name=="posix", "POSIX permissions")
    def test_insecure_directory(self):
        archive._path(self.root,1).chmod(0o755)
        with self.assertRaises(ValueError):
            self.open()


if __name__ == "__main__":
    unittest.main()
