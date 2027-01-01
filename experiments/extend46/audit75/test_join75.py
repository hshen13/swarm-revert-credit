"""CPU-only round trips and position, model and run swap tests."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import join75 as j

A = dict(snapshot=0, run_id=j.h(j.wire(["join75-smoke", 0])))
B = dict(snapshot=1, run_id=A["run_id"])
C = dict(snapshot=0, run_id=j.h(b"separate-attempt"))
D = dict(snapshot=0, run_id=A["run_id"], mode="reader")


def records(raw):
    return json.loads(raw)["archive"]["groups"]


def slots(checked):
    return [row["slot"] for group in checked["index"] for row in group["entries"]]


class Joined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.pin = j.capture(**A)
        cls.b, cls.c = j.capture(**B)[0], j.capture(**C)[0]
        cls.a0 = records(cls.a)[0][0]
        cls.other = next(i for i, pair in enumerate(records(cls.a))
                         if i and pair[0]["request"] == cls.a0["request"])

    def reject_even_if_resealed(self, box, reason=None):
        # Defeat trivial checksums to exercise the replay and index checks.
        archive = box["archive"]
        archive["sha256"] = j.engine.digest({k:v for k,v in archive.items() if k != "sha256"})
        raw = j.wire(box)
        with self.assertRaisesRegex(ValueError, reason or "."):
            j.verify(raw, sha256_hex=j.h(raw), **A)

    def test_native_requests_and_replay_without_generation(self):
        self.assertEqual(self.pin, "896d27335591d2a2b4340a01d1969b8770cba2a375cd61cd379aec7b23ed8c71")
        with patch.object(j._Sim, "generate", side_effect=AssertionError):
            check = j.verify(self.a, sha256_hex=self.pin, **A)
        self.assertIs(check["simulation_only"], True)
        self.assertEqual((check["groups"], check["calls"]), (864, 1728))
        self.assertEqual((check["mock_prompt_tokens"], check["mock_completion_tokens"]), (384048,3456))
        self.assertEqual(len(set(slots(check))), 1728)
        old, pairs = j._frozen()
        self.assertEqual(j.h(old), j.PLAN)
        distribution = Counter()
        for i, (pair, calls) in enumerate(zip(pairs, records(self.a), strict=True)):
            for p, (req, call) in enumerate(zip(pair, calls, strict=True)):
                self.assertEqual(call["request"], j.engine.digest(asdict(req)))
                self.assertEqual((call["group"],call["position"]), (i,p))
                self.assertEqual(call["seed"], j.engine.stable_seed(req.episode,req.action))
                self.assertEqual((call["completion_ids"], call["text"]), ([1,0],"!"))
                self.assertEqual(check["index"][i]["entries"][p]["log_id"], f"r74-{2*i+p:04d}")
                self.assertFalse(set(asdict(req)) & {"group","position","log_id","answer","run","slot"})
                distribution[call["request"]] += 1
        self.assertEqual(Counter(distribution.values()), {2:27,6:90,18:63})
        for key in (b'"target"', b'"answer"', b'Your evidence', b'Problem:'):
            self.assertNotIn(key, self.a)

    def test_namespace_when_native_ids_repeat(self):
        used = set()
        for opts, raw in ((A,self.a),(B,self.b),(C,self.c),(D,j.capture(**D)[0])):
            self.assertEqual(records(raw)[0][0]["request_id"], self.a0["request_id"]
                             if opts != D else j.engine.digest(["reader",0,0,self.a0["request"]]))
            entry = j.verify(raw, sha256_hex=j.h(raw), **opts)
            self.assertEqual(entry["mock_prompt_tokens"], [384048,376272][opts["snapshot"]])
            self.assertTrue(used.isdisjoint(slots(entry)))
            used.update(slots(entry))
        self.assertEqual(len(used), 4*1728)

    def test_detached_scope_and_canonical_bytes(self):
        for opts in (B,C,D):
            with self.assertRaisesRegex(ValueError, "unexpected run"):
                j.verify(self.a, sha256_hex=self.pin, **opts)
        with self.assertRaisesRegex(ValueError, "wrong detached"):
            j.verify(self.a, sha256_hex="0"*64, **A)
        for raw in (self.a+b"\n", b'{"index":[],'+self.a[1:]):
            with self.assertRaisesRegex(ValueError, "noncanonical"):
                j.verify(raw, sha256_hex=j.h(raw), **A)
        for change in (dict(run_id="a"), dict(snapshot=True), dict(snapshot=2), dict(mode="real")):
            with self.assertRaises(ValueError):
                j.capture(**(A|change))

    def test_same_input_different_group(self):
        box = json.loads(self.a)
        groups = box["archive"]["groups"]
        other = groups[self.other][0]
        self.assertEqual(self.a0["seed"], other["seed"])
        self.assertEqual(self.a0["input_hash"], other["input_hash"])
        self.assertEqual(self.a0["completion_hash"], other["completion_hash"])
        self.assertNotEqual(self.a0["request_id"], other["request_id"])
        groups[0][0], groups[self.other][0] = other, groups[0][0]
        self.reject_even_if_resealed(box)
        # Even with the destination's native coordinates copied back.
        for row, original in ((groups[0][0],self.a0),(groups[self.other][0],records(self.a)[self.other][0])):
            row.update({k:original[k] for k in ("group","position","request_id")})
        self.reject_even_if_resealed(box, "wrong simulated event")

    def test_run_or_model_raw_transplant(self):
        # Use a final row so an implementation checking only prefixes fails.
        for source in (self.b,self.c):
            box = json.loads(self.a)
            box["archive"]["groups"][-1][1] = records(source)[-1][1]
            self.reject_even_if_resealed(box)

    def test_ledger_transplant_and_reordered_groups(self):
        for source, index in ((self.b,0), (self.c,0), (self.a,self.other)):
            box = json.loads(self.a)
            box["index"][0]["entries"][0] = json.loads(source)["index"][index]["entries"][0]
            box["index"][0]["seal"] = j.h(j.wire([box["run"],0,box["index"][0]["entries"]]))
            self.reject_even_if_resealed(box, "index or archive")
        box = json.loads(self.a)
        box["index"][-2:] = reversed(box["index"][-2:])
        self.reject_even_if_resealed(box, "index or archive")

    def test_incomplete_extra_reordered_or_unaccounted(self):
        for change in (lambda a:a["groups"].pop(),
                       lambda a:a["groups"].append(a["groups"][0]),
                       lambda a:a["groups"][0].pop(),
                       lambda a:a["groups"][0].reverse(),
                       lambda a:a["stats"].update(calls=1),
                       lambda a:a["groups"][0][0].update(seed=0),
                       lambda a:a["groups"][0][1].update(position=True)):
            box = json.loads(self.a)
            change(box["archive"])
            self.reject_even_if_resealed(box)


if __name__ == "__main__":
    unittest.main()
