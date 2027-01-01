"""Pure in-memory storage tests. No private files, real reservations or writes."""
from copy import deepcopy
from io import BytesIO
from math import ceil
import unittest

import disk73 as d


def pool(name="one", **kw):
    return dict(dict(id=name, unit=4096, free=1048576, floor=65536, prior=32768,
                     other=16384, persistent=True), **kw)


def fake_files(volumes, opts, files, *, interrupt=False):
    """BytesIO stand-ins for three source files, stage, copy and detached index."""
    report = d.require_capacity(volumes, **opts)
    if not report["simulation"]:
        raise RuntimeError("scripted fixture only")
    spec = opts["limits"]
    for _ in range(opts.get("concurrent",1)+opts.get("failures",0)):
        pieces = []
        for sizes in spec["sizes"]:
            for n in sizes:
                f = BytesIO(b"x"*n)
                pieces.append(f)
                files.append(("raw",f))
        if interrupt:
            raise OSError("scripted interruption")
        packed = BytesIO()
        for obj in pieces:
            packed.write(obj.getvalue())
        files.extend([("bundle",packed), ("target",BytesIO(packed.getvalue())),
                      ("index",BytesIO(b"p"*spec["index"]))])
    return report


class Preflight(unittest.TestCase):
    def setUp(self):
        limits = d.fixture()
        self.v = {role:pool() for role in d.ROLES}
        self.kw = dict(blocks=8, limits=limits, bounds_pin=d.digest(limits), simulation=True)
        self.files = []

    def check_memory(self):
        report = fake_files(self.v,self.kw,self.files)
        for name, line in report["pools"].items():
            used = 0
            for role, f in self.files:
                v = self.v[role]
                if v["id"] == name:
                    used += ceil(f.getbuffer().nbytes/v["unit"])*v["unit"]
            self.assertEqual(used, line["concurrent_bytes"] + line["failure_bytes"])
            self.assertEqual(used + line["reserved"], line["required_free"])
        self.assertFalse(report["authorized"])
        return report

    def test_same_pool_once(self):
        out = self.check_memory()
        self.assertEqual(len(self.files),27)
        self.assertEqual(len(out["pools"]),1)
        row = out["pools"]["one"]
        self.assertEqual(row["per_batch"], dict(raw=131072,bundle=69632,target=69632,index=4096))
        self.assertEqual(row["reserved"],114688)
        self.assertEqual(row["required_free"],389120)
        self.assertEqual(out["status"],"simulation_only")

    def test_split_units(self):
        self.v["raw"] = self.v["bundle"] = pool("scratch",unit=1024,persistent=False)
        self.v["index"] = pool("trust",unit=8192)
        self.kw.update(concurrent=2, failures=1)
        report = self.check_memory()
        self.assertEqual(len(report["pools"]),3)
        self.assertEqual(report["pools"]["trust"]["failure_bytes"],8192)
        self.assertEqual(len(self.files),81)

    def test_exact_floor_or_one_byte_short(self):
        self.kw.update(concurrent=2, failures=1)
        for v in self.v.values():
            v["free"] = 937983
        self.assertEqual(d.assess(self.v,**self.kw)["pools"]["one"]["shortfall"],1)
        with self.assertRaises(ValueError):
            fake_files(self.v,self.kw,self.files)
        self.assertFalse(self.files)
        for v in self.v.values():
            v["free"] += 1
        self.assertEqual(self.check_memory()["pools"]["one"]["margin"],0)

    def test_no_pool_subsidy(self):
        self.v["index"] = pool("trust",free=114688)
        self.assertEqual(d.assess(self.v,**self.kw)["status"],"blocked")
        with self.assertRaises(ValueError):
            fake_files(self.v,self.kw,self.files)
        self.assertFalse(self.files)

    def test_attempt_preserved_and_recharged(self):
        for v in self.v.values():
            v["free"] = 389120
        with self.assertRaises(OSError):
            fake_files(self.v,self.kw,self.files,interrupt=True)
        self.assertEqual(len(self.files),24)
        # The new snapshot already reflects the failed raw files. Do not count them twice.
        for v in self.v.values():
            v["free"] -= 131072
        self.assertEqual(d.assess(self.v,**self.kw)["pools"]["one"]["shortfall"],131072)
        with self.assertRaises(ValueError):
            fake_files(self.v,self.kw,self.files)
        self.assertEqual(len(self.files),24)

    def test_unknown_never_opens(self):
        for changes in (dict(bounds_pin=None),dict(limits=None),dict(simulation=False)):
            opts = dict(self.kw,**changes)
            self.assertEqual(d.assess(self.v,**opts)["status"], "unknown")
            with self.assertRaises(ValueError):
                fake_files(self.v,opts,self.files)
        self.assertFalse(self.files)
        for field in d.FIELDS:
            v = deepcopy(self.v)
            v["target"][field] = None
            self.assertEqual(d.assess(v,**self.kw)["status"],"unknown")
        self.assertEqual(d.assess(self.v,blocks=5120)["pools"]["one"]["per_batch"]["raw"],62914560)

    def test_corrupt_or_incomplete_limits(self):
        for key in ("ticket","index","missing","pin"):
            opts = deepcopy(self.kw)
            limit = opts["limits"]
            if key == "ticket":limit["sizes"][-1][0] = 16384
            if key == "index":limit["index"] -= 1
            if key == "missing":limit["sizes"].pop()
            opts["bounds_pin"] = d.digest(limit)
            if key == "pin":limit["sizes"][0][1] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                fake_files(self.v,opts,self.files)
        self.assertFalse(self.files)

    def test_alias_and_count_rejection(self):
        self.v["bundle"]["free"] += 1
        with self.assertRaises(ValueError):
            d.assess(self.v,**self.kw)
        self.v["bundle"] = pool()
        for kw in (dict(failures=-1),dict(concurrent=False),dict(simulation=1),dict(blocks=0)):
            with self.assertRaises(ValueError):
                d.assess(self.v,**dict(self.kw,**kw))

    def test_durable_copies(self):
        for role in ("target","index"):
            v = deepcopy(self.v)
            v[role] = pool("volatile",persistent=False)
            self.assertEqual(d.assess(v,**self.kw)["status"],"blocked")
            with self.assertRaises(ValueError):
                fake_files(v,self.kw,self.files)
        self.assertFalse(self.files)

    def test_mock_bounded_contract_never_authorizes(self):
        # Arbitrary envelopes, no deployment assertion.
        limit = dict(schema="bounded73", sizes=[[1024,16000,8000] for _ in range(8)], index=4096)
        out = d.require_capacity(self.v,blocks=8,limits=limit,bounds_pin=d.digest(limit))
        self.assertEqual(out["status"], "within_declared_bounds")
        self.assertFalse(out["authorized"])


if __name__ == "__main__":
    unittest.main()
