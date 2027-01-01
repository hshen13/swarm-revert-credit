"""Small in-memory CPU exercise. Only synthetic A13 fixtures, no scoring or model."""
from copy import deepcopy
from functools import lru_cache
import json
import unittest

import export67 as x
from export67 import digest
import test_inventory66 as rehearsal


def _pins(u, review):
    return dict(plan_pin=digest(u["plan"]), seals_pin=digest(u["seals"]), review_pin=digest(review))


@lru_cache(maxsize=1)
def _example():
    u = rehearsal.build(width=8, seeds=(1,2), arms=("S","RD"), n=1)
    review = rehearsal.check(u)
    packet = x.scripted(u, **_pins(u, review))
    return u, review, packet


def fixture():
    """Fresh copies of the plan, manifest, review, protocol plans and scripted export."""
    u, review, packet = _example()
    return deepcopy((u["plan"], u["seals"], review, u["args"][0]["plans"], packet))


class Export(unittest.TestCase):
    def test_complete(self):
        plan, seals, review, plans, packet = fixture()
        u = _example()[0]
        self.assertEqual(packet, json.loads(json.dumps(packet, allow_nan=False)))
        self.assertEqual(set(packet), {"schema","plan","manifest","review","source","blocks"})
        self.assertEqual(packet["schema"], "scripted67")
        self.assertEqual(packet["source"], x.source())
        self.assertEqual(packet["plan"], digest(plan))
        self.assertEqual(packet["manifest"], digest(seals))
        self.assertEqual(packet["review"], digest(review))
        self.assertEqual([z["key"] for z in packet["blocks"]], plan["keys"])
        self.assertEqual(len(packet["blocks"]), 8)
        self.assertEqual(set(plans), {"natural","fixed"})
        self.assertEqual({p["seed"] for p in plans["natural"]}, {1,2})
        self.assertEqual({p["arm"] for p in plan["policies"]}, {"S","RD"})
        n = posted = 0
        for block, ref, (base, extra) in zip(packet["blocks"], seals, u["data"], strict=True):
            self.assertEqual(set(block), {"key","seal","rows","one"})
            self.assertEqual(block["key"], ref["key"])
            self.assertEqual(block["seal"], digest(ref))
            self.assertEqual(digest(block["rows"]), base["block"]["records_sha256"])
            for row, one, control in zip(block["rows"], block["one"], extra["records"], strict=True):
                n += 1
                if row["status"] == "posted":
                    posted += 1
                    self.assertEqual(set(one), {"H1","R1"})
                    self.assertEqual(one, {k:control["controls"][k]["probe"]["answer"] for k in one})
                    self.assertTrue(all(v is None or type(v) is str for v in one.values()))
                else:
                    self.assertEqual(one, {})
        self.assertEqual((n,posted), (review["totals"]["assigned"],review["totals"]["posted"]))
        for k in ("new","reused","posted","unposted","uncalled"):
            self.assertGreater(review["totals"][k], 0)
        packet["blocks"][0]["rows"].clear()
        self.assertTrue(fixture()[-1]["blocks"][0]["rows"])

    def test_reject_real(self):
        u, review, _ = _example()
        def reject(*args):
            self.fail("real entry accepted a fixture")
        with self.assertRaises(ValueError):
            x.export(*u["args"], u["seals"], **u["kwargs"], **_pins(u,review), load=reject, context=reject)

    def test_review_and_pins(self):
        u, review, _ = _example()
        for k in ("plan_pin","seals_pin","review_pin"):
            pins = _pins(u, review)
            pins[k] = "0"*64
            with self.subTest(k=k), self.assertRaises(ValueError):
                x.scripted(u, **pins)
        for k in ("drop","order","supplement","identity","row"):
            data = list(u["data"])
            base, extra = data[0] = deepcopy(data[0])
            if k == "drop": data.pop()
            if k == "order": data.reverse()
            if k == "identity": base["fixture"] = "0"*64
            if k == "supplement": extra["records"].pop()
            if k == "row": base["block"]["records_sha256"] = "f"*64
            with self.subTest(k=k), self.assertRaises(ValueError):
                x.scripted(dict(u,data=data), **_pins(u,review))

    def test_reject_changed_second_pass(self):
        u, review, _ = _example()
        for k in ("switched","ledger"):
            changed = deepcopy(review)
            load = u["data"].__getitem__
            if k == "switched":
                load = lambda i:u["data"][1 if not i else i]
            else:
                changed["ledger"] = "0"*64
            with self.subTest(k=k), self.assertRaises(ValueError):
                x._packet(u["plan"],u["work"],u["args"][1],u["seals"],changed,
                          **_pins(u,changed),load=load,context=u["context"])


if __name__ == "__main__":
    unittest.main()
