"""No data, models, or network. Exercise invented examples through frozen A13."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "answer56"), str(HERE.parent / "relay51")]
import edges
import live
import static
from test_fixture import ROOT, Scripted, as_item, frozen


API = frozen(ROOT)


class Answers(Scripted):
    def __init__(self, proposals, stop=4):
        self.proposals = proposals
        self.stop = stop

    def predict(self, req):
        _, w, role, *reader = req.action.split(":")
        if role == "answerer":
            return "MORE" if int(w) < self.stop else "ANSWER: withheld"
        value = self.proposals.get((int(w), int(reader[0])))
        return "VALUE: " + value if value else "NONE"


def trial(docs, calls, *, protocol="natural", same=(), root=(1, 0), sham=None, actual=None,
          stop=4, raw=False):
    evidence = [f"Archive {0 if i in same else i}\n{doc}." for i, doc in enumerate(docs)]
    evidence.extend(f"Ledger {i}\nEmpty." for i in range(len(evidence), 16))
    item = as_item(dict(question="Which record closes this route?", evidence=evidence),
                   "opaque", task_type=API.TaskInput)
    f = live.factual(API, Answers(calls), item, 5, protocol)
    r = static.edits(API, item, f, *root)["RD"]
    s = live.resume(API, Answers({**calls, **(sham or {})}), item, f, *root, protocol, suppress=False)
    a = live.resume(API, Answers({**calls, **(actual or {})}, stop), item, f, *root, protocol, suppress=True)
    args = dict(factual=f, sham=s, actual=a, rd=r, wave=root[0], slot=root[1])
    if raw:
        return args
    before = deepcopy(args)
    z = edges.audit(**args)
    assert before == args
    assert all(w not in json.dumps(z) for w in ("Alpha", "Bravo", "opaque", "VALUE:", "withheld"))
    for unit in ("edges", "children"):
        table = z[unit]
        assert table.get("all", {}).get("n", 0) == z["summary"][unit]
        for cell in table.values():
            assert all(type(k) is str and type(n) is int and n >= 0 for k, n in cell.items())
            for name in ("actual", "sham"):
                assert sum(cell.get(name + "_" + state, 0)
                           for state in ("same", "changed", "rejected", "uncalled")) == cell["n"]
                for rule in ("one", "hard", "rd"):
                    prefix = rule + "_" + name + "_"
                    assert cell[prefix + "error"] == cell[prefix + "false_keep"] + cell[prefix + "false_drop"]
    return z


TIMELY = (["Alpha", "Alpha", "Alpha Bravo Echo", "Bravo Charlie"],
          {(1, 0): "Alpha", (1, 1): "Alpha", (2, 2): "Bravo", (3, 3): "Charlie"})


class TestEdges(unittest.TestCase):
    def test_timely_and_indirect(self):
        for protocol in ("natural", "fixed"):
            z = trial(*TIMELY, same=(0, 1), protocol=protocol)
            self.assertEqual(z["summary"]["hard_lost"], 2)
            self.assertEqual(z["summary"]["one_lost"], 1)
            self.assertEqual(z["summary"]["rd_saved"], 2)
            self.assertEqual(z["children"]["rd_indirect"]["n"], 1)
            first = z["edges"]["rd_root_value_third_timely"]
            self.assertEqual(first["actual_third_edge"], 1)
            self.assertEqual(first["sham_original_edge"], 1)
            self.assertEqual(first["actual_same"], 1)
            deep = z["children"]["deep"]
            self.assertEqual((deep["one_actual_error"], deep["hard_actual_error"], deep["rd_actual_error"]),
                             (0, 1, 0))

    def test_self_and_third_same_source(self):
        z = trial(["Alpha", "Alpha Bravo", "Alpha Charlie"],
                  {(1, 0): "Alpha", (1, 1): "Alpha", (2, 1): "Bravo", (2, 2): "Charlie"}, same=(0, 1))
        self.assertEqual(z["children"]["all"]["n"], 2)
        self.assertEqual(z["edges"]["rd_self_only"]["actual_uncalled"], 1)
        self.assertEqual(z["edges"]["rd_third_timely"]["actual_replacement_edge"], 1)
        self.assertEqual(z["summary"]["rd_saved"], 1)

    def test_late_copy(self):
        z = trial(["Alpha", "Bravo", "Alpha Bravo", "Alpha Charlie", "Charlie Delta"],
                  {(1, 0): "Alpha", (1, 1): "Bravo", (2, 2): "Alpha", (2, 3): "Charlie", (3, 4): "Delta"})
        self.assertEqual(z["summary"]["rd_saved"], 0)
        r = z["edges"]["rd_late_only"]
        self.assertEqual((r["actual_uncalled"], r["actual_late"], r["actual_replacement_edge"]), (1, 1, 0))

    def test_new_trigger_can_call_without_exact_replacement(self):
        z = trial(["Alpha", "Alpha", "Alpha Charlie"],
                  {(1, 0): "Alpha", (1, 1): "ALPHA", (2, 2): "Charlie"}, same=(0, 1))
        r = z["edges"]["rd_no_candidate"]
        self.assertEqual(r["actual_new_trigger"], 1)
        self.assertEqual((r["actual_only_other_trigger"], r["rd_actual_false_drop"]), (1, 1))

    def test_multiple_parents_do_not_duplicate_child(self):
        z = trial(["Alpha", "Alpha Bravo", "Alpha Charlie", "Bravo Charlie Delta"],
                  {(1, 0): "Alpha", (2, 1): "Bravo", (2, 2): "Charlie", (3, 3): "Delta"})
        self.assertEqual((z["summary"]["edges"], z["summary"]["children"]), (4, 3))
        self.assertEqual(z["children"]["deep"]["one_actual_false_keep"], 1)
        self.assertEqual(z["edges"]["deep"]["one_actual_false_keep"], 2)
        self.assertEqual(z["children"]["all"]["actual_uncalled_empty_frontier"], 3)
        self.assertEqual(z["summary"]["actual_early_stop"], 0)

    def test_shared_survivor(self):
        z = trial(["Alpha", "Bravo", "Alpha Bravo Charlie", "Alpha Delta"],
                  {(1, 0): "Alpha", (1, 1): "Bravo", (2, 2): "Charlie", (2, 3): "Delta"})
        self.assertEqual(z["edges"]["shared"]["actual_only_other_trigger"], 1)
        self.assertEqual(z["edges"]["shared"]["hard_keep"], 1)
        self.assertEqual(z["edges"]["exclusive"]["hard_keep"], 0)

    def test_changes_rejections_and_noise(self):
        z = trial(*TIMELY, same=(0, 1), sham={(2, 2): "Echo"}, actual={(2, 2): None})
        r = z["children"]["next"]
        self.assertEqual((r["actual_rejected"], r["actual_abstained"], r["sham_noise"]), (1, 1, 1))
        self.assertEqual(r["sham_changed"], 1)
        z = trial(*TIMELY, same=(0, 1), actual={(2, 2): "Echo"})
        self.assertEqual(z["children"]["next"]["actual_changed"], 1)
        self.assertEqual(z["children"]["next"]["rd_actual_false_keep"], 1)
        self.assertEqual(z["children"]["all"]["sham_noise"], 0)
        z = trial(*TIMELY, same=(0, 1), actual={(2, 2): "Unknown"})
        self.assertEqual(z["children"]["next"]["actual_rejected"], 1)
        self.assertEqual(z["children"]["next"]["actual_abstained"], 0)

    def test_voluntary_stop_vs_forced_readout(self):
        z = trial(*TIMELY, same=(0, 1), stop=3)
        self.assertEqual(z["children"]["deep"]["actual_uncalled_early_stop"], 1)
        self.assertEqual(z["summary"]["actual_early_stop"], 1)
        z = trial(*TIMELY, same=(0, 1), stop=3, protocol="fixed")
        self.assertEqual(z["children"]["deep"]["actual_same"], 1)
        self.assertEqual(z["summary"]["actual_early_stop"], 0)

    def test_later_and_leaf_sources(self):
        z = trial(*TIMELY, same=(0, 1), root=(2, 2))
        self.assertEqual(z["summary"]["one_lost"], 1)
        z = trial(*TIMELY, same=(0, 1), root=(3, 3))
        self.assertEqual(z["summary"]["leaf"], 1)
        self.assertEqual(z["edges"], {})

    def test_reject_invalid_inputs(self):
        args = trial(*TIMELY, same=(0, 1), raw=True)
        for field in ("seed", "root", "rd", "sham", "label", "trigger", "branch"):
            a = deepcopy(args)
            if field == "seed":
                a["actual"]["waves"][1]["readers"][0]["call"]["seed"] += 1
            elif field == "root":
                a["slot"] = 2
            elif field == "rd":
                a["rd"].pop()
            elif field == "sham":
                a["sham"]["waves"][0]["readers"][0]["call"]["text"] = "NONE"
            elif field == "label":
                a["factual"]["em"] = 0
            elif field == "trigger":
                a["actual"]["waves"][1]["readers"][0]["triggers"] = ["unseen"]
            else:
                a["sham"] = a["actual"]
            with self.assertRaises(ValueError, msg=field):
                edges.audit(**a)


if __name__ == "__main__":
    unittest.main()
