"""Synthetic CPU exercise in temporary directories. No real inputs, labels or model."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys
import unittest
import weakref

import bundle72 as b
from bundle72 import a, digest, wire

sys.path.insert(0, str(b.HERE.parents[1]/"audit70"))
import export70 as x
import test_export67 as f


def fixture(parent):
    u, review, packet = f._example()
    root, path = parent/"raw", parent/"private.bin"
    root.mkdir(mode=0o700)
    plan, refs = deepcopy((u["plan"], u["seals"]))
    tickets = [digest(a.save(root, i, ref["key"], *pair, simulation=True))
               for i, (ref, pair) in enumerate(zip(refs, u["data"], strict=True))]
    pins = dict(plan_pin=digest(plan), manifest_pin=digest(refs),
                tickets_pin=digest(tickets), simulation=True)
    return root, (path, plan, refs, tickets), pins, (u, review, packet)


def exercise():
    """Report byte counts and a hypothetical 4096-byte file allocation, no filesystem claims."""
    with TemporaryDirectory() as folder:
        root, args, pins, (u, review, packet) = fixture(Path(folder).resolve())
        index = b.pack(root, *args, **pins)
        load = b.reader(*args, index=index, index_pin=digest(index), **pins)
        seen = []
        def emit(i, block):
            b.need(i == len(seen) and block == packet["blocks"][i], "wrong exported block")
            seen.append(i)
        receipt = x.scripted(dict(u, data=load), emit=emit, **f._pins(u, review))
        b.need(receipt["packet"] == digest(packet) and load.verify_all() == len(seen) == len(load),
               "different legacy packet or incomplete export")
        sizes = [p.stat().st_size for p in root.glob("*/*")]
        logical = sum(sizes)
        meta = len(wire(index))
        b.need(logical == index["size"] == args[0].stat().st_size, "non-lossless packing")
        def alloc(n):
            return ((n+4095)//4096)*4096
        return dict(simulation=True, blocks=len(load), input_files=len(sizes), input_bytes=logical,
                    packed_bytes=index["size"], external_index_bytes=meta, packet=receipt["packet"],
                    estimated_4096=dict(input_files=sum(map(alloc, sizes)), packed=alloc(logical),
                                        index_if_own_file=alloc(meta)),
                    source=b.source(), scope="Synthetic file sizes only. No directory, custody or backup costs.")


class Bundle(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.args, self.pins, examples = fixture(Path(tmp.name).resolve())
        self.path, self.plan, self.refs, self.tickets = self.args
        self.u, self.review, self.packet = examples

    def pack(self):
        return b.pack(self.root, *self.args, **self.pins)

    def load(self, index, **kwargs):
        opts = dict(self.pins, index=index, index_pin=digest(index))
        return b.reader(*self.args, **dict(opts, **kwargs))

    def test_pipeline(self):
        stats = exercise()
        self.assertEqual(stats["blocks"], 8)
        self.assertEqual(stats["input_files"], 24)
        self.assertEqual(stats["packet"], "36047025d3b7190e870ede4f53bca0b604555727b3d414141bcf2b0c7a1e2e5b")

    def test_exact_bytes_and_random_access(self):
        index = self.pack()
        data = b"".join((a._path(self.root,i)/name).read_bytes() for i in range(8)
                        for name in ("commit.json","outer.json.gz","supplement.json.gz"))
        self.assertEqual(self.path.read_bytes(), data)
        self.assertEqual(a.sha(data), index["sha256"])
        self.assertEqual(set(self.root.parent.iterdir()), {self.root,self.path})
        read = self.load(index)
        index["sizes"].clear()
        self.refs.clear()
        self.plan.clear()
        self.tickets.clear()
        for i in (7,0,4,4,1):
            pair = read(i)
            self.assertEqual(pair, self.u["data"][i])
            pair[0].clear()
            pair[1].clear()
            self.assertEqual(read[i], self.u["data"][i])
        self.assertEqual(read.verify_all(), 8)
        for bad in (-1, 8, True, 1.0, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read(bad)

    def test_only_one_pair(self):
        class Mark(dict):
            pass
        index = self.pack()
        refs, counts = [], []
        prior = b._Reader._read
        def track(*args, **kwargs):
            self.assertTrue(all(ref() is None for ref in refs))
            pair = tuple(Mark(obj) for obj in prior(*args, **kwargs))
            refs[:] = [weakref.ref(obj) for obj in pair]
            counts.append(args[2])
            return pair
        with patch.object(b._Reader, "_read", track):
            read = self.load(index)
            self.assertEqual(counts, list(range(8)))
            self.assertEqual(read.verify_all(), 8)
            self.assertTrue(all(ref() is None for ref in refs))

    def test_independent_pins(self):
        index = self.pack()
        for field in ("plan_pin","manifest_pin","tickets_pin","index_pin"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load(index, **{field:"0"*64})
        for field in ("source","sha256","tickets","manifest","plan"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load(dict(index, **{field:"f"*64}))
        wrong = deepcopy(index)
        wrong["sizes"][2][1] -= 1
        wrong["sizes"][2][2] += 1
        with self.assertRaises(ValueError):
            self.load(wrong)
        wrong = deepcopy(index)
        wrong["sizes"][-1][0] = True
        with self.assertRaises(ValueError):
            self.load(wrong)

    def test_mode(self):
        for mode in (False, 1, None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                b.pack(self.root, *self.args, **dict(self.pins, simulation=mode))
        self.assertFalse(self.path.exists())
        index = self.pack()
        with self.assertRaises(ValueError):
            self.load(dict(index, simulation=False))
        self.plan["simulation"] = False
        plan_pin = digest(self.plan)
        # Relabeling both the plan and index cannot promote the actual scripted tickets.
        with self.assertRaisesRegex(ValueError, "ticket"):
            self.load(dict(index, simulation=False, plan=plan_pin), simulation=False, plan_pin=plan_pin)

    def test_block_swap_even_with_fresh_index(self):
        index = self.pack()
        raw = self.path.read_bytes()
        n, m = map(sum,index["sizes"][:2])
        changed = raw[n:n+m] + raw[:n] + raw[n+m:]
        self.path.write_bytes(changed)
        index["sizes"][:2] = index["sizes"][:2][::-1]
        index["sha256"] = a.sha(changed)
        with self.assertRaisesRegex(ValueError, "ticket"):
            self.load(index)
        self.tickets[:2] = self.tickets[:2][::-1]
        index["tickets"] = digest(self.tickets)
        with self.assertRaisesRegex(ValueError, "ticket"):
            self.load(index, tickets_pin=index["tickets"])

    def test_member_damage_and_reader_poison(self):
        index = self.pack()
        read = self.load(index)
        original = self.path.read_bytes()
        damaged = original[:-1]+bytes([original[-1]^1])
        self.path.write_bytes(damaged)
        with self.assertRaises(ValueError):
            read(7)
        with self.assertRaisesRegex(ValueError, "previous"):
            read(0)
        with self.assertRaises(ValueError):
            self.load(dict(index, sha256=a.sha(damaged)))
        for data in (original[:-1],original+b"x"):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                self.load(index)
            self.assertEqual(self.path.read_bytes(), data)

    def test_bad_input_before_first_write(self):
        end = a._path(self.root,7)/"supplement.json.gz"
        end.write_bytes(end.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.pack()
        self.assertFalse(self.path.exists())

    def test_exclusive_create_and_forbid_nested_destination(self):
        nested = self.root/"nested.bin"
        with self.assertRaises(ValueError):
            b.pack(self.root, nested, *self.args[1:], **self.pins)
        self.assertFalse(nested.exists())
        self.path.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.pack()
        self.assertEqual(self.path.read_bytes(), b"keep")

    def test_interrupted_write_preserves_prefix(self):
        append = b._append
        def interrupted(out, h, data):
            if out.tell():
                raise OSError("synthetic write interruption")
            return append(out, h, data)
        with patch.object(b, "_append", interrupted), self.assertRaises(OSError):
            self.pack()
        first = (a._path(self.root,0)/"commit.json").read_bytes()
        self.assertEqual(self.path.read_bytes(), first)
        with self.assertRaises(FileExistsError):
            self.pack()
        self.assertEqual(self.path.read_bytes(), first)

    def test_failed_write_verification_keeps_file(self):
        original = b.reader
        def corrupt(path, *args, **kwargs):
            path.write_bytes(path.read_bytes()[:-1])
            return original(path, *args, **kwargs)
        with patch.object(b, "reader", corrupt), self.assertRaises(ValueError):
            self.pack()
        self.assertTrue(self.path.exists())
        self.assertGreater(self.path.stat().st_size, 0)

    def test_final_source_verification(self):
        copy = b._copy
        def mutate(*args, **kwargs):
            sizes = copy(*args, **kwargs)
            if args[1] == 7:
                first = a._path(self.root,0)/"commit.json"
                first.write_bytes(first.read_bytes()[:-1])
            return sizes
        with patch.object(b, "_copy", mutate), self.assertRaises(ValueError):
            self.pack()
        self.assertTrue(self.path.exists())

    @unittest.skipUnless(os.name=="posix", "POSIX permissions")
    def test_public_file(self):
        index = self.pack()
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            self.load(index)


if __name__ == "__main__":
    unittest.main()
