"""Synthetic anonymous events only. No data loading or model imports."""
from copy import deepcopy
import unittest
if __package__:
    from . import paired_events as p
else:
    import paired_events as p


def fixture(protocol="natural"):
    # q0 has three versions. q0,q1 share a table and q1,q2 a codebook.
    frame = []
    for q, (table, codebook) in enumerate([(0, 0), (0, 1), (1, 1), (2, 2)]):
        for k in p.KINDS:
            for v in range(3 if q == 0 else 1):
                frame.append(dict(question=q, table=table, codebook=codebook, variant=v, kind=k,
                                  primary=1+v, backup=6, mediator=8, terminal=9))
    plan = dict(protocol=protocol, seeds=[1, 2], assignments=frame)
    rows = []
    for seed in plan["seeds"]:
        for a in frame:
            q = a["question"]
            main = a["primary"]
            first = [main] if q != 3 else []
            masks = dict(drop_primary=[main], drop_backup=[6], drop_first_accepted=first,
                         drop_both=[main, 6])
            actual, edits = {}, {}
            for branch in p.BRANCHES:
                deleted = main in masks.get(branch, [])
                terminal = "correct"
                if deleted and q != 1:
                    terminal = "uncalled"
                if q == 3:
                    terminal = "rejected"
                if q == 0 and branch in ("rerun", "drop_first_accepted"):
                    terminal = "other"
                actual[branch] = dict(suppressed=masks.get(branch, []),
                                      early_stop=terminal == "uncalled" and protocol == "natural",
                                      terminal=terminal, mediator="correct")
                if branch in p.SINGLE:
                    edits[branch] = {}
                    for method in p.METHODS:
                        keep = q != 3 and not (deleted and method in ("hard", "RD"))
                        edits[branch][method] = dict(terminal=dict(correct=keep, retained=keep),
                                                     mediator=dict(correct=True, retained=True))
            rows.append(dict(a, seed=seed, protocol=protocol, posted=[q != 3, False],
                             actual=actual, static=edits))
    return plan, rows


def run(plan, rows, draws=128):
    return p.summarize(plan, rows, plan_pin=p.digest(plan), rows_pin=p.digest(rows),
                       draws=draws, rng_seed=13)


class TestPairedEvents(unittest.TestCase):
    def test_equal_questions_paired_errors_and_joint_clusters(self):
        for protocol in p.PROTOCOLS:
            plan, rows = fixture(protocol)
            before = p.digest([plan, rows])
            out = run(plan, rows)
            self.assertEqual(before, p.digest([plan, rows]))
            self.assertEqual(set(out["by_kind"]), set(p.KINDS))
            for kind in p.KINDS:
                group = out["by_kind"][kind]
                pooled = group["pooled"]
                self.assertEqual(pooled["clusters"], 2)
                self.assertEqual(pooled["questions"], 4)
                self.assertEqual(pooled["assigned"], 12)
                self.assertEqual(group["by_seed"]["1"]["assigned"], 6)
                self.assertEqual(group["by_seed"]["2"]["rates"], pooled["rates"])
                r = pooled["rates"]
                prefix = "terminal.drop_primary."
                self.assertEqual(r[prefix + "one.false_keep"], .5)
                self.assertEqual(r[prefix + "hard.false_loss"], .25)
                self.assertEqual(r[prefix + "one_vs_hard.gain"], .25)
                self.assertEqual(r[prefix + "one_vs_hard.disagreement"], .75)
                self.assertEqual(r[prefix + "rejected"], .25)
                self.assertEqual(r[prefix + "uncalled"], .5)
                self.assertEqual(r["drop_primary.early_stop"], .5 if protocol == "natural" else 0)
                self.assertEqual(r["terminal.repeat.rerun.disagreement"], .25)
                self.assertEqual(r["drop_backup.eligible"], 0)
                self.assertEqual(pooled["ci95"][prefix + "one_vs_hard.gain"], [0, 1/3])
                self.assertIn("mediator.drop_primary.one_vs_hard", pooled["no_discrimination"])
                for k, v in r.items():
                    if k.endswith(".wrong"):
                        self.assertAlmostEqual(v, r[k[:-6]+".false_keep"]+r[k[:-6]+".false_loss"])

    def test_one_family_no_interval_and_seed_pairing(self):
        plan, rows = fixture()
        for r in [*plan["assignments"], *rows]:
            r["table"] = 0
        for r in rows:
            if r["seed"] == 2 and r["question"] == 1:
                r["actual"]["drop_primary"]["terminal"] = "other"
        group = run(plan, rows)["by_kind"]["exclusive"]
        k = "terminal.drop_primary.one_vs_hard.gain"
        self.assertEqual(group["by_seed"]["1"]["rates"][k], .25)
        self.assertEqual(group["by_seed"]["2"]["rates"][k], .75)
        self.assertEqual(group["pooled"]["rates"][k], .5)
        self.assertIsNone(group["pooled"]["ci95"][k])
        self.assertEqual(group["pooled"]["rates"]["terminal.repeat.same_mask.disagreement"], .125)

    def test_reject_unmatched_or_filtered_data(self):
        for change in ("missing", "duplicate", "order", "seed", "repeat", "role", "swap", "slot",
                       "kind", "group", "protocol", "field", "method", "status", "branch", "mask",
                       "first", "nodelete", "same", "early", "wave", "frame", "integer"):
            plan, rows = fixture()
            a = plan["assignments"]
            r = rows[0]
            if change == "missing": rows.pop()
            if change == "duplicate": rows.append(deepcopy(r))
            if change == "order": rows.reverse()
            if change == "seed": rows[-1]["seed"] = 1
            if change == "repeat": plan["seeds"] = [1, 1]
            if change == "role": a[0]["terminal"] = a[0]["mediator"]
            if change == "swap": r["primary"], r["backup"] = r["backup"], r["primary"]
            if change == "slot": a[0]["terminal"] = 16
            if change == "kind": a[0]["kind"] = "omitted"
            if change == "group": a[0]["table"] = 55
            if change == "protocol": r["protocol"] = "fixed_readout_w4"
            if change == "field": r["labels"] = []
            if change == "method": del r["static"]["drop_primary"]["one"]
            if change == "status": r["actual"]["drop_primary"]["terminal"] = None
            if change == "branch": del r["actual"]["drop_both"]
            if change == "mask": r["actual"]["drop_primary"]["suppressed"] = []
            if change == "first": r["actual"]["drop_first_accepted"]["suppressed"] = [6]
            if change == "nodelete": r["static"]["drop_backup"]["hard"]["terminal"] = dict(correct=False, retained=False)
            if change == "same": r["static"]["drop_primary"]["RD"]["terminal"] = dict(correct=True, retained=True)
            if change == "early": r["actual"]["factual"]["early_stop"] = True
            if change == "wave": r["static"]["drop_primary"]["one"]["terminal"] = dict(correct=False, retained=False)
            if change == "frame": a[1] = deepcopy(a[0])
            if change == "integer": r["static"]["drop_primary"]["card"]["terminal"]["correct"] = 1
            with self.subTest(change), self.assertRaises(ValueError):
                run(plan, rows)

    def test_original_commitments_required(self):
        plan, rows = fixture()
        pin = p.digest(rows)
        rows[-1]["actual"]["rerun"]["terminal"] = "other"
        with self.assertRaises(ValueError):
            p.summarize(plan, rows, plan_pin=p.digest(plan), rows_pin=pin, draws=12, rng_seed=1)


if __name__ == "__main__":
    unittest.main()
