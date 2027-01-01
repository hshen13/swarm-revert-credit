"""Software-only acceptance and tampering tests for the synthetic request plan."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import requests74 as plan


PIN = "9996ef05c75c85a4033086da4aff98ad1304e5d839f6048fb1438d2b08624cc3"


class TestPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.stream = plan.build()
        cls.raw = plan.wire(cls.manifest)

    def test_detached_pin_and_independent_reconstruction(self):
        self.assertEqual(sha256(self.raw).hexdigest(), PIN)
        with patch.object(plan, "build", side_effect=AssertionError), \
             patch.object(plan, "_generate", side_effect=AssertionError):
            checked, recovered = plan.verify(self.raw, sha256_hex=PIN)
        self.assertEqual(checked, self.manifest)
        self.assertEqual(recovered, self.stream)
        self.assertNotIn(b"Problem:", self.raw)
        self.assertNotIn(b"Your evidence", self.raw)
        self.assertNotIn(b'"answer"', self.raw)
        self.assertNotIn(b'"target"', self.raw)

    def test_collisions_are_not_merged(self):
        pairs = plan.submission_groups(self.manifest, self.stream)
        self.assertEqual(len(pairs), 864)
        streams = defaultdict(Counter)
        log_ids, positions, engine_ids = set(), set(), set()
        for group,pair in enumerate(pairs):
            self.assertEqual(len({(q.episode,q.action) for q in pair}), 2)
            for position,q in enumerate(pair):
                row = self.manifest["entries"][group*2 + position]
                self.assertEqual((row["group"],row["position"]), (group,position))
                key = plan.engine53.digest(asdict(q))
                self.assertEqual(row["request"], key)
                streams[q.problem,q.episode,q.action,q.seed][q.text] += 1
                log_ids.add(row["log_id"])
                positions.add((group,position))
                engine_ids.add(plan.engine53.digest(["reader",group,position,key]))
                self.assertFalse(set(asdict(q)) & {"group","position","log_id","arm","target","answer"})
        self.assertEqual([len(t) for t in (log_ids,positions,engine_ids)], [1728]*3)
        self.assertEqual([(len(x),sum(x.values())) for x in streams.values()], [(72,864),(108,864)])
        self.assertEqual(Counter(i for x in streams.values() for i in x.values()), {2:27,6:90,18:63})

    def test_full_cost_from_accepted_wave_lengths(self):
        old = json.loads((plan.J/"audit73/render.json").read_bytes())
        for s in self.manifest["snapshots"]:
            dist = old["snapshots"][s["revision"]]["by_wave"]
            n = 12*sum(int(k)*v for m in dist.values() for k,v in m.items())
            self.assertEqual(s["prompt_tokens"], n)
            self.assertEqual(s["max_completion_tokens"], 1728*32)
            self.assertEqual(s["max_total_tokens"], n + 1728*32)
        self.assertEqual(self.manifest["both_snapshots_once"],
            dict(calls=3456,prompt_tokens=760320,max_completion_tokens=110592,max_total_tokens=870912))

    def test_bad_seal_and_resealed_collision(self):
        with self.assertRaisesRegex(ValueError, "detached seal"):
            plan.verify(self.raw + b" ", sha256_hex=PIN)
        forged = json.loads(self.raw)
        a, b = forged["entries"][0], forged["entries"][2]
        self.assertEqual(a["identity"], b["identity"])
        self.assertEqual(a["chat_tokens"], b["chat_tokens"])
        self.assertNotEqual(a["request"], b["request"])
        a["request"], b["request"] = b["request"], a["request"]
        raw = plan.wire(forged)
        with self.assertRaisesRegex(ValueError, "independent reconstruction"):
            plan.verify(raw, sha256_hex=sha256(raw).hexdigest())

    def test_stream_tampering(self):
        q = self.stream[0]
        for bad in (self.stream[2], replace(q,seed=q.seed+1), replace(q,cap=64),
                    replace(q,adapter=False), replace(q,text=q.text+"\narm=1"),
                    replace(q,problem="other"), replace(q,system="other")):
            with self.assertRaises(ValueError):
                plan.submission_groups(self.manifest, (bad,) + self.stream[1:])
        for stream in (self.stream[:-1], self.stream + (q,)):
            with self.assertRaises(ValueError):
                plan.verify_requests(self.manifest, stream)
        for field in ("group","position","log_id"):
            forged = json.loads(self.raw)
            forged["entries"][0][field] = forged["entries"][3][field]
            with self.assertRaises(ValueError):
                plan.verify_requests(forged, self.stream)


if __name__ == "__main__":
    unittest.main()
