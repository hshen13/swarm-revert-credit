"""Synthetic assignment tests only. No task text, labels, model calls or output data."""
from collections import Counter
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import sys
import unittest

# Check interfaces in place, without generating any tasks or executing a scorer.
BASE = Path(__file__).resolve().parents[1]
paths = sys.path.copy()
try:
    sys.path[:0] = [str(BASE / "answer56"), str(BASE)]
    from answer57 import design as d
    from answer55 import errors
    from answer56 import paired, score
finally:
    sys.path[:] = paths


def case():
    # Arbitrary toy indices, not a proposed experimental budget or salt.
    frame = [dict(question=17, cluster=6), dict(question=8, cluster=6),
             dict(question=12, cluster=0)]
    return frame, dict(salt="12"*32, seeds=[3, 0], ordinals=[4, 1], readers_per_wave=3)


def pin(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def positions(bundle):
    return [tuple(r[k] for k in errors.DRAW) for r in bundle["plans"]["natural"]]


class AssignmentTest(unittest.TestCase):
    def test_order_independence_and_external_audit(self):
        f, kw = case()
        saved = deepcopy([f, kw])
        a = d.design(f, **kw)
        self.assertEqual(saved, [f, kw])
        b = d.design(f[::-1], **dict(kw, seeds=[0, 3], ordinals=[1, 4]))
        self.assertEqual(a, b)
        self.assertEqual(a, json.loads(json.dumps(a, allow_nan=False)))
        self.assertEqual(a["commitment_sha256"], pin(a["metadata"]))
        self.assertEqual(a["metadata"]["frame_sha256"], pin(sorted(f, key=lambda x:x["question"])))
        self.assertEqual(a["metadata"]["salt_sha256"], pin(kw["salt"]))
        self.assertNotIn(kw["salt"], json.dumps(a))
        self.assertEqual(positions(a), sorted(set(positions(a))))
        self.assertEqual(a["plans"]["fixed"], [r for r in a["plans"]["natural"] if r["wave"] <= 3])
        self.assertIsNot(a["plans"]["fixed"][0], a["plans"]["natural"][0])

    def test_permutation_stability_and_rejection(self):
        f, kw = case()
        single = d.design(f[:1], **dict(kw, seeds=[3], ordinals=[4]))
        self.assertEqual([r["reader"] for r in single["plans"]["natural"]],
                         [5, 7, 14, 1, 3, 15, 2, 6, 7, 2, 4, 13])
        self.assertEqual(single["metadata"]["plan_sha256"]["natural"],
                         "9eb1cedd85736ed6ad9663398735a23d44a38ebd8c52423d2c9828bc0d371cc9")
        # n=15 must skip 255. A modulo-only sampler would consume the wrong bytes.
        self.assertEqual(d._permutation(iter([0, 255, 3] + [0]*13)),
                         d._permutation(iter([0, 3] + [0]*13)))
        full = d.design(f, **kw)
        self.assertTrue(set(positions(single)) <= set(positions(full)))
        self.assertNotEqual(positions(full), positions(d.design(f, **dict(kw, salt="e4"*32))))
        # Cluster annotations do not enter the position RNG.
        f[1]["cluster"] = 2
        relabeled = d.design(f, **kw)
        self.assertEqual(positions(full), positions(relabeled))
        self.assertNotEqual(full["commitment_sha256"], relabeled["commitment_sha256"])

    def test_all_budgets_and_exact_probabilities(self):
        f, kw = case()
        previous = set()
        for m in range(1, 17):
            a = d.design(f, **dict(kw, readers_per_wave=m))
            meta = a["metadata"]
            self.assertEqual(meta["boards"], 12)
            self.assertEqual(meta["support_clusters"], 2)
            self.assertEqual(meta["census"], m == 16)
            p = meta["inclusion"]
            self.assertEqual(p["single"], [m, 16])
            self.assertEqual(p["distinct_pair_same_board_wave"], [m*(m-1), 240])
            self.assertEqual(p["same_slot_across_arms_or_common_waves"], [m, 16])
            self.assertEqual(p["wave_four_fixed"], [0, 1])
            for protocol, nw in [("natural", 4), ("fixed", 3)]:
                rows = a["plans"][protocol]
                self.assertEqual(meta["possible_positions"][protocol], 12*nw*16)
                self.assertEqual(meta["assigned_positions"][protocol], 12*nw*m)
                self.assertEqual(len(rows), 12*nw*m)
                self.assertEqual(len({errors.key(r, errors.DRAW) for r in rows}), len(rows))
                counts = Counter(errors.key(r, (*errors.BOARD, "wave")) for r in rows)
                self.assertEqual(len(counts), 12*nw)
                self.assertEqual(set(counts.values()), {m})
                self.assertTrue(all(set(r) == errors.SCHEMA and 0 <= r["reader"] < 16
                                    and 1 <= r["wave"] <= nw and r["draw"] == 0 for r in rows))
            now = set(positions(a))
            self.assertTrue(previous < now)
            previous = now
        other = d.design(f, **dict(kw, salt="ef"*32, readers_per_wave=16))
        self.assertEqual(a["plans"], other["plans"])
        self.assertNotEqual(a["commitment_sha256"], other["commitment_sha256"])

    def test_paired_and_score_interfaces(self):
        f, kw = case()
        for m in (1, 3, 16):
            a = d.design(f, **dict(kw, readers_per_wave=m))
            external = a["commitment_sha256"]
            for protocol, rows in a["plans"].items():
                chunks = d.blocks(a, protocol, commitment_sha256=external)
                self.assertEqual(len(chunks), 12)
                self.assertEqual([row for chunk in chunks for row in chunk], rows)
                for chunk in chunks:
                    paired.validate(chunk, protocol)
                self.assertEqual(tuple(paired.KEYS), tuple(score.DRAW))
                self.assertTrue(all(set(row) == set(score.DRAW) | {"cluster"} for row in rows))
                plan_hash = a["metadata"]["plan_sha256"][protocol]
                self.assertEqual(plan_hash, score.digest(rows))
                self.assertEqual(plan_hash, paired.digest(rows))
                # Schema compatibility only. This dummy seal authenticates no run.
                seal = dict(plan_sha256=plan_hash, archive_sha256="0"*64,
                            protocol=protocol, complete=True, n_rows=len(rows))
                self.assertEqual(errors.sealed(rows, seal), ({17: 6, 8: 6, 12: 0}, [0]))
                chunks[0][0]["reader"] = -1
                self.assertEqual(pin(rows), plan_hash)

    def test_reject_untrusted_fields_and_bad_indices(self):
        f, kw = case()
        self.assertEqual(set(inspect.signature(d.design).parameters),
                         {"frame", "salt", "seeds", "ordinals", "readers_per_wave"})
        for extra in ("arm", "status", "protocol", "answer", "score", "label", "text", "board"):
            with self.subTest(extra), self.assertRaises(ValueError):
                d.design([dict(f[0], **{extra: 0})], **kw)
            with self.subTest(extra), self.assertRaises(TypeError):
                d.design(f, **dict(kw, **{extra: 0}))
        bad = [None, [], {}, [1], [f[0], f[0]], [f[0], dict(f[0], cluster=2)],
               [{"question": 7}], [dict(f[0], question=True)], [dict(f[0], cluster=False)],
               [dict(f[0], question=-1)], [dict(f[0], cluster=-1)],
               [dict(f[0], question="7")], [dict(f[0], question=2.0)]]
        for frame in bad:
            with self.subTest(frame), self.assertRaises(ValueError):
                d.design(frame, **kw)
        for field in ("seeds", "ordinals", "salt", "readers_per_wave"):
            invalid = [None, [], 0, True, -1, 1.0, [1, 1], [False], [1.0], ["0"], [-1], {}, ""]
            if field == "salt":
                invalid.extend(["A"*64, "g"*64, "3"*63, "0"*65, "x\n", b"0"*64])
            if field == "readers_per_wave":
                invalid.extend([17, "1"])
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    d.design(f, **dict(kw, **{field: value}))

    def test_no_partial_or_reordered_plan_release(self):
        f, kw = case()
        for change in ("natural", "fixed", "metadata", "digest", "renamed", "arm", "reordered",
                       "new_design", "wrong_protocol"):
            a = d.design(f, **kw)
            external = a["commitment_sha256"]
            target = "natural"
            if change in ("natural", "fixed"):
                a["plans"][change].pop()
            if change == "metadata":
                a["metadata"]["seeds"].append(99)
            if change == "digest":
                a["commitment_sha256"] = "0"*64
            if change == "renamed":
                a["plans"]["subset"] = a["plans"].pop("fixed")
            if change == "arm":
                a["arm"] = 1
            if change == "reordered":
                a["plans"]["fixed"].reverse()
            if change == "new_design":
                a = d.design(f, **dict(kw, ordinals=[1]))
            if change == "wrong_protocol":
                target = "other"
            with self.subTest(change), self.assertRaises(ValueError):
                d.blocks(a, target, commitment_sha256=external)


if __name__ == "__main__":
    unittest.main()
