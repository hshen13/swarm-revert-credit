"""Only synthetic A13 fixtures. Run python -B audit63/test_edge_summary.py."""
from collections import Counter
from copy import deepcopy
import json
import unittest

import edge_summary as summary
from edge_summary import b, bridge, digest
import test_bound as fixture


def cases(width=16):
    f = fixture.Bound()
    f.setUp()
    pack = b.design.design(f.frame, salt="d"*64, seeds=[1, 2], ordinals=[0], readers_per_wave=width)
    sheets, reports = [], []
    pins = dict(design_pin=pack["commitment_sha256"], source_pin=bridge.sources())
    for seed in pack["metadata"]["seeds"]:
        profile = dict(f.profile, run=f"RD-s{seed}")
        sheet, blocks = b.sheet(profile, pack, f.views, design_pin=pins["design_pin"],
                                seed=seed, activation_pin="c"*64, split_pin="e"*64)
        policy = digest(sheet)
        by = {}
        for p, plans in blocks.items():
            by[p] = []
            for i, plan in enumerate(plans):
                view = f.views[plan[0]["question"]]
                args = (f.api, fixture.Tokenizer(), sheet, policy, profile, view, plan, p, i)
                engine = fixture.Live("reader", predict=fixture.Scripted().predict)
                rows, arc, bill = b._block(*args, engine=engine)
                seal = digest(arc)
                assert (rows, arc, bill) == b._block(*args, old=deepcopy(arc), seal=seal)
                positions = bridge._events(f.api, view, plan, p, rows, arc)
                by[p].append(dict(schema=1, source=pins["source_pin"], policy=policy, archive=seal,
                                  protocol=p, plan=digest(plan), rows=digest(rows), bill=digest(bill),
                                  positions=positions))
        sheets.append(sheet)
        reports.append(by)
    pins["release_pin"] = summary.release_digest(sheets, reports)
    return pack, sheets, reports, pins


def cell(observed, sham=True):
    # A deep descendant survives the one-wave edit and RD but not hard recursion.
    c = Counter(n=1, one_keep=1, hard_keep=0, rd_keep=1, one_hard_disagree=1, hard_rd_disagree=1,
                one_rd_disagree=0, sham_noise=int(not sham), both_same=int(sham and observed),
                both_lost=int(not sham and not observed), sham_same_actual_lost=int(sham and not observed),
                sham_lost_actual_same=int(observed and not sham))
    for name, state in (("sham", sham), ("actual", observed)):
        c[name+("_same" if state else "_uncalled")] = 1
        for rule in summary.RULES:
            pred = rule != "hard"
            prefix = rule + "_" + name + "_"
            c[prefix+"error"] = int(pred != state)
            c[prefix+"false_keep"] = int(pred and not state)
            c[prefix+"false_drop"] = int(not pred and state)
    return c


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = cases()

    def test_full_release(self):
        pack, sheets, reports, pins = self.sample
        z = summary.summarize(pack, sheets, reports, **pins)
        self.assertEqual(summary.release_digest(sheets, reports), pins["release_pin"])
        self.assertNotIn("opaque", json.dumps(z, allow_nan=False))
        for name, waves in (("natural_all", 4), ("natural_common", 3), ("fixed_common", 3), ("natural_wave4", 1)):
            d, g = z[name]["coverage"], z[name]["strata"]["all"]
            self.assertEqual((d["questions"], d["blocks"], d["assigned"]), (3, 6, 96*waves))
            self.assertEqual(d["assigned"], sum(d[s] for s in summary.STATUS))
            self.assertEqual(d["posted"], g["posts"]+d["leaf_posts"])
            self.assertEqual(g["questions"]+d["questions_without_children"], 3)
            self.assertEqual(g["blocks"]+d["blocks_without_children"], 6)
            for k in ("per_child", "per_post", "per_block", "per_question"):
                if g["children"]:
                    self.assertEqual(g[k]["sham_noise"], 0)
                    self.assertAlmostEqual(g[k]["hard_gain_over_one"], g[k]["one_mismatch"]-g[k]["hard_mismatch"])
                else:
                    self.assertIsNone(g[k])
        c = z["natural_all"]["coverage"]
        self.assertTrue(all(c[k] > 0 for k in (*summary.STATUS, "leaf_posts")))
        self.assertGreater(z["fixed_minus_natural"]["posts"], 0)
        self.assertIsNone(z["natural_wave4"]["strata"]["all"]["per_child"])

    def test_no_posts_preserves_assignments(self):
        pack, sheets, reports, pins = cases(1)
        z = summary.summarize(pack, sheets, reports, **pins)
        for name in ("natural_common", "fixed_common"):
            d = z[name]["coverage"]
            self.assertEqual((d["assigned"], d["posted"], d["leaf_posts"]), (18, 0, 0))
            self.assertEqual(d["uncalled"]+d["unposted"], 18)
            self.assertEqual(d["questions_without_children"], 3)
            self.assertIsNone(z[name]["strata"]["all"]["per_post"])
        self.assertIsNone(z["fixed_minus_natural"]["per_question"])

    def test_weights_noise_and_pairs(self):
        x = {}
        for key, positives, negatives in [((0,1,0,1,1,0), 3, 0), ((0,1,0,1,2,0), 0, 1),
                                          ((0,1,0,1,3,0), 0, 1),
                                          ((0,2,0,1,1,0), 0, 1), ((1,1,0,1,1,0), 1, 0)]:
            cells = [cell(True)]*positives + [cell(False, False)]*negatives
            x[key] = dict(counts=dict(children={"all":sum(cells, Counter())}))
        s = summary._stratum(x, "all")
        self.assertEqual([s[k] for k in ("children", "posts", "blocks", "questions")], [7, 5, 3, 2])
        for k, p in [("per_child", 4/7), ("per_post", 2/5), ("per_block", 4/9), ("per_question", 7/12)]:
            self.assertAlmostEqual(s[k]["hard_mismatch"], p)
            self.assertAlmostEqual(s[k]["sham_noise"], 1-p)
            self.assertAlmostEqual(s[k]["rd_gain_over_hard"], 2*p-1)
        pair = s["paired"]["rd_over_hard"]
        self.assertEqual((pair["wins"], pair["losses"], pair["ties"]), (4, 3, 0))
        self.assertIsNone(s["paired"]["rd_over_one"]["gain_when_different"])
        self.assertIsNone(summary._stratum(x, "missing")["per_question"])

    def test_reject_damaged_or_incomplete(self):
        for fault in ("release", "source", "sheet", "seed", "protocol", "order", "archive", "index",
                      "positions", "inactive", "weight", "noise", "strata", "denominator"):
            pack, sheets, reports, pins = deepcopy(self.sample)
            by = reports[0]
            doc = by["natural"][0]
            slots = doc["positions"]
            active = next(s["counts"] for s in slots if s["counts"].get("children"))
            if fault == "release": pins["release_pin"] = "b"*64
            if fault == "source": pins["source_pin"] = "b"*64
            if fault == "sheet": sheets.reverse()
            if fault == "seed": sheets.pop(); reports.pop()
            if fault == "protocol": del by["fixed"]
            if fault == "order": by["natural"].reverse()
            if fault == "archive": doc["archive"] = by["fixed"][0]["archive"]
            if fault == "index": slots[0]["index"] = 1
            if fault == "positions": slots.pop()
            if fault == "inactive": next(s for s in slots if not s["counts"])["counts"] = {"wrong":1}
            if fault == "weight": active["children"]["all"]["one_actual_error"] += 1
            if fault == "noise": active["children"]["all"]["sham_noise"] += 1
            if fault == "strata": del active["children"]["next"]
            if fault == "denominator": active["summary"]["children"] += 1
            if fault != "release":
                pins["release_pin"] = summary.release_digest(sheets, reports)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                summary.summarize(pack, sheets, reports, **pins)


if __name__ == "__main__":
    unittest.main()
