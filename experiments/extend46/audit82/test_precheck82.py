"""In-memory fragment tests only. No worker, future receipt or eight-arm execution."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precheck82 as p


def group_row(ref):
    t = ref["totals"]
    return dict(receipt=ref["receipt"], cost={k:v for k,v in t.items() if k not in p.EXTRA_FIELDS},
                zero_gradient_steps=deepcopy(ref["zero_steps"]),
                audit=dict(correct=t["train_em"], action_seeds_checked=t["policy_calls"]))


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pins, cls.extra, h = p.archive()
        cls.refs = {a:p.load_cost(h, pins, a) for a in p.FROZEN}
        key = "evidence/audit81/paired-SHUFFLE-s1.json"
        cls.pair = h.decode(h.s.raw(p.ROOT/key, pins[key]))["records"]

    def test_archive_only(self):
        result = p.audit()
        self.assertFalse(result["eight_checked"])
        self.assertEqual(result["archived_references"], 6)
        self.assertNotEqual(self.refs["R0"]["receipt"], self.refs["RD"]["receipt"])
        with self.assertRaisesRegex(ValueError, "provide scan"):
            p.audit(report="f"*64)

    def test_receipts_and_cost_schema(self):
        for arm, ref in self.refs.items():
            with self.subTest(arm=arm):
                row = group_row(ref)
                p.bind_cost(row, ref, ref["first_union"])
                row["cost"].pop("teacher_padding")
                with self.assertRaisesRegex(ValueError, "run_cost"):
                    p.bind_cost(row, ref, ref["first_union"])

    def test_twice_old_cost_insufficient(self):
        # The altered token count still meets the original range and 2x checks.
        ref = self.refs["S"]
        row = group_row(ref)
        v = row["cost"]
        z = self.pair["S"]["counts"]
        c = dict(posted_nonzero=z["ewr_active_readers"], unposted_nonzero=0, posted=z["posts"],
                 unposted=v["reader_calls"]-z["posts"], answerer=z["answerers"],
                 answerer_nonzero=z["active_answers"])
        v["old_policy_prompt_tokens"] += 1
        v["optimizer_prompt_tokens"] += 2
        self.extra.replay(c, v, [64,32])
        with self.assertRaisesRegex(ValueError, "run_cost"):
            p.bind_cost(row, ref, ref["first_union"])

    def test_event_details(self):
        ref = self.refs["SHUFFLE"]
        row = group_row(ref)
        row["zero_gradient_steps"][0]["batch"] += 1
        self.assertEqual(row["cost"]["zero_gradient_steps"], len(row["zero_gradient_steps"]))
        with self.assertRaisesRegex(ValueError, "zero-step"):
            p.bind_cost(row, ref, ref["first_union"])

    def test_typed_zero_and_receipt(self):
        ref = self.refs["MATCH"]
        row = group_row(ref)
        row["cost"]["zero_gradient_steps"] = False
        with self.assertRaisesRegex(ValueError, "run_cost"):
            p.bind_cost(row, ref, ref["first_union"])
        with self.assertRaisesRegex(ValueError, "receipt"):
            p.bind_cost(group_row(self.refs["S"]), ref, ref["first_union"])

    def test_shifted_is_not_nonzero(self):
        # Single SHUFFLE update: 315 active posts but 314 changed weights.
        old = self.pair["SHUFFLE"]
        prior = dict(old, steps=old["steps"][2:3])
        first = prior["steps"][0]
        z = first["counts"]
        counts = dict(posted=z["posts"], answerer=z["answerers"], posted_nonzero=315,
                      posted_negative=z.get("hit_negative", 0)+z["other_negative"], answerer_nonzero=z["active_answers"])
        audit = dict(correct=first["em"], action_seeds_checked=first["calls"], empty=z["empty"],
                     changed_assignments=314, changed_rollouts=z["changed_by_shuffle"], permutable_rollouts=z["moved"])
        row = dict(receipt=old["receipt"], steps=[dict(summary=first["summary"], counts=counts, audit=audit)])
        p.bind_steps("SHUFFLE", row, prior)
        audit["changed_assignments"] = 315
        with self.assertRaisesRegex(ValueError, "permutation"):
            p.bind_steps("SHUFFLE", row, prior)


if __name__ == "__main__":
    unittest.main()
