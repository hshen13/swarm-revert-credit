"""Synthetic replay only. No live policy, external inputs, labels or score modules."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest
import weakref

import export70 as x
import test_export67 as fixture


class Tape:
    """Observe streaming reads without exposing an iterable or allowing a bulk copy."""
    def __init__(self, pairs, replace_at=None):
        self.pairs = pairs
        self.replace_at = replace_at
        self.reads = []

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise AssertionError("unexpected block access")
        self.reads.append(index)
        if self.replace_at == len(self.reads)-1:
            index = (index+1) % len(self)
        return self.pairs[index]

    def __iter__(self):
        raise AssertionError("bulk access to input archives")

    def __deepcopy__(self, memo):
        raise AssertionError("copied the archive collection")


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u, cls.review, cls.old = fixture._example()
        cls.pins = fixture._pins(cls.u,cls.review)
        cls.n = len(cls.old["blocks"])

    def test_match_and_mutable_callback(self):
        class Marker:
            pass
        calls, markers = [], []
        tape = Tape(self.u["data"])
        def emit(n, block):
            self.assertEqual(n, len(calls))
            self.assertEqual(tape.reads, list(range(self.n))+list(range(n+1)))
            self.assertEqual(block, self.old["blocks"][n])
            self.assertTrue(all(item() is None for item in markers))
            calls.append(x.digest(block))
            block["rows"][0]["boards"]["factual"].clear()
            block["one"].clear()
            block["key"].clear()
            block["seal"] = None
            block["marker"] = Marker()
            markers.append(weakref.ref(block["marker"]))
        receipt = x.scripted(dict(self.u,data=tape), **self.pins, emit=emit)
        self.assertTrue(all(item() is None for item in markers))
        self.assertEqual(tape.reads, 2*list(range(self.n)))
        self.assertEqual(calls, list(map(x.digest,self.old["blocks"])))
        expected = json.dumps(self.old,sort_keys=True,ensure_ascii=False,allow_nan=False,
                              separators=(",",":")).encode()
        self.assertEqual(receipt,dict(header={k:v for k,v in self.old.items() if k!="blocks"},
                                      count=self.n, packet=sha256(expected).hexdigest(),source=x.source()))
        self.assertEqual(receipt["header"]["schema"], "scripted67")
        self.assertEqual(receipt["header"]["source"],x.old.source())
        self.assertNotEqual(receipt["source"],receipt["header"]["source"])
        self.assertEqual(self.pins, fixture._pins(self.u,self.review))

    def test_emitter_failure_stops_without_receipt(self):
        written, results = [], []
        tape = Tape(self.u["data"])
        def emit(i, block):
            if i == 2:
                raise OSError("write interrupted")
            written.append((i,x.digest(block)))
        with self.assertRaisesRegex(OSError, "write interrupted"):
            results.append(x.scripted(dict(self.u,data=tape), **self.pins, emit=emit))
        self.assertEqual(results,[])
        self.assertEqual(written,[(i,x.digest(b)) for i,b in enumerate(self.old["blocks"][:2])])
        self.assertEqual(tape.reads,list(range(self.n))+[0,1,2])

    def test_archive_order_both_passes(self):
        for bad, emitted in ((self.n-1,0),(self.n,0),(self.n+3,3)):
            tape = Tape(self.u["data"],replace_at=bad)
            seen = []
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                x.scripted(dict(self.u,data=tape), **self.pins, emit=lambda i,z:seen.append(i))
            self.assertEqual(seen,list(range(emitted)))
            self.assertEqual(len(tape.reads),bad+1)
        seals = deepcopy(self.u["seals"])
        seals[0],seals[1] = seals[1],seals[0]
        with self.assertRaises(ValueError):
            x.scripted(dict(self.u,seals=seals), **dict(self.pins,seals_pin=x.digest(seals)),
                       emit=lambda *args:self.fail("reassigned manifest"))

    def test_no_unverified_emission(self):
        def reject(*args):
            self.fail("unexpected replay or emission")
        for name in self.pins:
            with self.subTest(pin=name),self.assertRaises(ValueError):
                x.scripted(self.u,**dict(self.pins,**{name:"0"*64}),emit=reject)
        with self.assertRaises(ValueError):
            x.export(*self.u["args"],self.u["seals"],**self.u["kwargs"],**self.pins,
                     emit=reject,load=reject,context=reject)
        with self.assertRaises(ValueError):
            x.scripted(self.u,**self.pins,emit=None)

    def test_empty_and_damaged_supplement(self):
        u = fixture.rehearsal.build(width=2,n=1,seeds=(1,),arms=("RD",))
        review = fixture.rehearsal.check(u)
        pins = fixture._pins(u,review)
        self.assertEqual(review["totals"]["posted"],0)
        old = x.old.scripted(u,**pins)
        blocks = []
        receipt = x.scripted(u,**pins,emit=lambda i,z:blocks.append(z))
        self.assertEqual(dict(receipt["header"],blocks=blocks),old)
        self.assertTrue(all(entry == {} for block in blocks for entry in block["one"]))
        self.assertEqual(receipt["packet"], x.digest(old))
        u["data"][-1][1]["records"].pop()
        with self.assertRaises(ValueError):
            x.scripted(u,**pins,emit=lambda *args:self.fail("damaged supplement"))


if __name__ == "__main__":
    unittest.main()
