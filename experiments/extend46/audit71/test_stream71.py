"""CPU-only fixtures, ephemeral private directories and synthetic labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess
import sys
import unittest

import stream71 as s
from stream71 import packet70 as disk, digest

sys.path.insert(0, str(s.J/"audit67"))
from test_postseal67 import demonstration


class Adapter(unittest.TestCase):
    def setUp(self):
        self.data, self.c, self.y = demonstration()
        self.blocks = self.data["packet"]["blocks"]
        self.events = []

    def write(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        packet, review = self.data["packet"], self.data["review"]
        pins = self.data["pins"]
        packet["review"] = pins["review"] = digest(review)
        pins["packet"] = digest(packet)
        writer = disk.Writer(root, self.data["plan"], self.data["seals"], plan_pin=pins["plan"],
                             seals_pin=pins["manifest"], review_pin=pins["review"], simulation=True)
        for i, block in enumerate(self.blocks):
            writer.emit(i, block)
        header = {k:v for k,v in packet.items() if k != "blocks"}
        commit = writer.finish(dict(header=header, count=len(self.blocks),
                                    packet=pins["packet"], source=disk.STREAM))
        args = {k:v for k,v in self.data.items() if k != "packet"}
        args.update(root=root, pins=dict(pins, commit=commit, stream_source=s.source()))
        return args

    def legacy(self):
        return s.old._compute(**self.data, simulation=True, load_clusters=lambda:self.c,
                              load_labels=lambda:self.y)

    def get(self, name, value):
        self.events.append(name)
        return value

    def evaluate(self, args, real=False):
        f = s.score if real else s.scripted
        return f(**args, load_clusters=lambda:self.get("clusters", self.c),
                 load_labels=lambda:self.get("labels", self.y))

    def blocked(self, args, real=False):
        with self.assertRaises(ValueError):
            self.evaluate(args, real=real)
        self.assertFalse(self.events)

    def test_clean_process(self):
        code = """import sys, stream71 as s
bad = {'inventory66','one_wave','test_export67','swarm','torch','export67','export70',
       'transformers','vllm','replay_edges','test_postseal67'}
if bad.intersection(sys.modules): raise RuntimeError('generation import')
print(s.source())"""
        got = subprocess.check_output([sys.executable, "-B", "-c", code], cwd=Path(s.__file__).parent)
        self.assertEqual(got.decode().strip(), s.source())

    def test_legacy_equivalence_and_handoff(self):
        args = self.write()
        legacy = self.legacy()
        read, verify = disk.Reader.__call__, disk.Reader.verify_all
        def member(reader, i):
            self.events.append(i)
            return read(reader, i)
        def full(reader):
            n = verify(reader)
            self.events.append("verified")
            return n
        with patch.object(disk.Reader, "__call__", member), patch.object(disk.Reader, "verify_all", full):
            got = self.evaluate(args)
        self.assertEqual(self.events, ["verified", *range(len(self.blocks)), "verified", "clusters", "labels"])
        self.assertEqual(got["schema"], "simulation67")
        self.assertEqual(digest(got), digest(legacy))
        self.assertEqual(got, legacy)

    def test_normalized_empty_and_unparsed(self):
        self.y[0][1] = ["The!", "a"]
        self.data["pins"]["labels"] = digest(self.y)
        # These are new synthetic rows and pins, never a modified real release.
        for i, block in enumerate(self.blocks):
            for row in block["rows"]:
                row["answers"]["repeat"] = None if i < 2 else "an!"
        for receipt in self.data["review"]["policies"]:
            refs = {p: [] for p in s.old.SCHEDULES}
            for block, seal in zip(self.blocks, self.data["seals"], strict=True):
                key = block["key"]
                if key["policy"] == receipt["policy"]:
                    refs[key["protocol"]].append(dict(archive=seal["archive"], plan=key["plan"],
                        policy=key["policy"], rows=digest(block["rows"])))
            receipt["base"] = digest(refs)
        args = self.write()
        self.assertEqual(digest(self.evaluate(args)), digest(self.legacy()))

    def test_external_pins_and_roster(self):
        args = self.write()
        self.blocked(args, real=True)
        self.blocked(dict(args, arms=args["arms"][::-1]))
        for key in args["pins"].keys() - {"clusters","labels"}:
            with self.subTest(key=key):
                self.blocked(dict(args, pins=dict(args["pins"], **{key:"0"*64})))
        without = dict(args["pins"])
        del without["commit"]
        self.blocked(dict(args, pins=without))

    def test_table_pins(self):
        args = self.write()
        for key in ("clusters","labels"):
            self.events.clear()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.evaluate(dict(args, pins=dict(args["pins"], **{key:"1"*64})))
            self.assertEqual(self.events, ["clusters"] if key == "clusters" else ["clusters","labels"])

    def test_last_member_corrupt(self):
        args = self.write()
        last = args["root"]/disk.name(len(self.blocks)-1)
        last.write_bytes(last.read_bytes()[:-1])
        self.blocked(args)

    def test_reordering(self):
        args = self.write()
        read = disk.Reader.__call__
        with patch.object(disk.Reader, "__call__", lambda r,i:read(r, len(r)-i-1)):
            self.blocked(args)
        args = self.write()
        a, b = (args["root"]/disk.name(i) for i in (0,1))
        x, y = a.read_bytes(), b.read_bytes()
        a.write_bytes(y)
        b.write_bytes(x)
        self.blocked(args)

    def test_bad_one_even_with_fresh_commit(self):
        one = next(item for item in self.blocks[-1]["one"] if item)
        del one["H1"]
        self.blocked(self.write())

    def test_semantic_failure_even_with_fresh_commit(self):
        self.data["review"]["policies"][-1]["base"] = "0"*64
        self.blocked(self.write())

    def test_budget_even_with_fresh_commit(self):
        self.data["review"]["totals"]["assigned"] += 1
        self.blocked(self.write())

    def test_final_check_catches_late_edit(self):
        args = self.write()
        read = disk.Reader.__call__
        def corrupt(reader, i):
            block = read(reader, i)
            if i == len(reader)-1:
                first = args["root"]/disk.name(0)
                first.write_bytes(first.read_bytes()[:-1])
            return block
        with patch.object(disk.Reader, "__call__", corrupt):
            self.blocked(args)

    def test_loader_cannot_change_projection(self):
        args = self.write()
        expected = digest(self.legacy())
        def clusters():
            args["pins"].clear()
            args["plans"]["natural"].clear()
            args["arms"].clear()
            args["review"].clear()
            args["seals"].clear()
            return self.c
        got = s.scripted(**args, load_clusters=clusters, load_labels=lambda:self.y)
        self.assertEqual(digest(got), expected)


if __name__ == "__main__":
    unittest.main()
