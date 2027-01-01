"""CPU fixture checks. No scoring or real labels."""
from copy import deepcopy
import gzip
import json
import unittest
from unittest.mock import patch

import capacity68 as c


def wire(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def lengths(objects):
    raw = [wire(z) for z in objects]
    streams = [gzip.compress(z, mtime=0, compresslevel=9) for z in raw]
    for plain, compressed in zip(raw, streams, strict=True):
        if gzip.decompress(compressed) != plain or compressed[4:8] != bytes(4):
            raise ValueError("bad gzip member")
    return dict(json_bytes=sum(map(len,raw)), gzip_bytes=sum(map(len,streams)))


class Capacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = c.measure()
        cls.fixture = c.fixture._example()

    def test_canonical_and_repeatable(self):
        sample = {"z":False,"a":"审阅"}
        self.assertEqual(c.canonical(sample),'{"a":"审阅","z":false}'.encode())
        with self.assertRaises(ValueError):
            c.canonical({"x":float("nan")})
        self.assertEqual(self.report, c.measure())
        self.assertEqual(self.report, json.loads(wire(self.report)))

    def test_exact_storage(self):
        u, review, packet = self.fixture
        r = self.report
        self.assertEqual((r["shape"]["blocks"],r["shape"]["assigned"],r["shape"]["posted"]),(8,224,8))
        all_archives = []
        shard_header = dict(packet, blocks=[])
        for i, (row, pair, block) in enumerate(zip(r["blocks"],u["data"],packet["blocks"],strict=True)):
            self.assertEqual((row["index"],row["protocol"]), (i,block["key"]["protocol"]))
            for name, record in zip(("outer","supplement","export"), (*pair,block),strict=True):
                self.assertEqual(row[name], lengths([record]))
            all_archives.extend(pair)
        meta = [u["args"][0], u["args"][2], u["plan"], u["seals"], review]
        retained = all_archives + meta
        sharded = [shard_header] + packet["blocks"]
        self.assertEqual(r["totals"]["archives"], lengths(all_archives))
        self.assertEqual(r["totals"]["metadata"], lengths(meta))
        self.assertEqual(r["totals"]["retained"], lengths(retained))
        self.assertEqual(r["totals"]["temporary_export"], lengths(sharded))
        self.assertEqual(r["totals"]["retained_plus_temporary"], lengths(retained+sharded))
        self.assertEqual(r["alternative_whole_packet"]["retained_plus_temporary"], lengths(retained+[packet]))
        self.assertEqual(r["alternative_whole_packet"]["temporary_export"]["json_bytes"],
                         r["totals"]["temporary_export"]["json_bytes"]+len(packet["blocks"])-1)
        self.assertEqual(r["packet_sha256"], c.digest(dict(shard_header, blocks=sharded[1:])))

    def test_scale(self):
        r = self.report
        original = {k:r["shape"][k] for k in c.SCALE}
        self.assertEqual(c.estimate(r,**original)["totals"], r["totals"])
        for k in c.SCALE:
            scaled = c.estimate(r,**dict(original,**{k:original[k]*2}))
            self.assertEqual(scaled["shape"]["assigned"], 448)
            self.assertEqual(scaled["components"]["export_header"], r["components"]["export_header"])
            for field in c.FIELDS:
                self.assertEqual(scaled["totals"]["archives"][field],2*r["totals"]["archives"][field])
                for name, scale in (("design", k!="arms"), ("roster", k in ("arms","seeds"))):
                    self.assertEqual(scaled["metadata"][name][field], (1+scale)*r["metadata"][name][field])
            for bad in (0, True, -1, 2.2):
                with self.assertRaises(ValueError):
                    c.estimate(r,**dict(original,**{k:bad}))

    def test_reject_mixed_or_moved_records(self):
        for fault in ("real","moved","extra","missing"):
            u, review, packet = deepcopy(self.fixture)
            if fault == "real":
                packet["schema"] = "replay67"
            if fault == "moved":
                u["data"].reverse()
            if fault == "extra":
                u["data"][0][1]["counts"]["new"] += 1
            if fault == "missing":
                packet["blocks"].pop()
            with self.subTest(fault=fault), patch.object(c.fixture,"_example",return_value=(u,review,packet)):
                with self.assertRaises(ValueError):
                    c.measure()


if __name__ == "__main__":
    unittest.main()
