"""Synthetic source, interference and one-hop diagnostics. No external inputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay82 as r


class Relay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = r.audit()
        cls.b = cls.report["paired_counts"]
        cls.data = list(r.inputs())

    def test_exact_schedule_and_overlap(self):
        a = self.report
        self.assertEqual((a["assignments"],a["worlds"],a["unique_table_pairs"],a["shared_table_components"]),
                         (864,27,9,1))
        self.assertEqual(a["variants"], dict(exclusive=4, same_title=8, distinct_titles=8,
                                             misleading=8, unrelated=4))
        self.assertEqual(sum(row["unique"] for row in a["visible"].values()), 648)
        self.assertEqual(a["model_calls"],0)

    def test_link_components_transitive(self):
        self.assertEqual(r.components({1:("a","b"),2:("c","d"),3:("b","d"),4:("e","f")}),2)

    def test_no_keys_in_visible_lookup(self):
        view, _, key = self.data[0]
        with self.assertRaisesRegex(ValueError, "visible inputs only"):
            r.Lookup(dict(view,kind=key["kind"]))

    def test_tamper_in_sample(self):
        views,pairs,keys = map(list,zip(*self.data))
        pairs = deepcopy(pairs)
        pairs[0]["pair"].reverse()
        with patch.object(r.prepare,"development",return_value=(views,pairs,keys,{})):
            with self.assertRaisesRegex(ValueError, "changed synthetic inputs"):
                list(r.inputs())

    def test_no_message_and_both_removed(self):
        for kind, out in self.report["lookup_correct"].items():
            self.assertEqual(set(out),set(r.branches.BRANCHES))
            self.assertEqual(out["drop_both"],0)
            self.assertEqual(out["factual"],self.b["drop_primary"][kind]["n"])
            self.assertEqual(out["factual"],out["sham"])
            self.assertEqual(out["factual"],out["rerun"])
            self.assertEqual(out["factual"],out["drop_backup"])

    def test_same_text_assigned_different_slots(self):
        x = self.report["visible"]
        self.assertEqual(x["same_title"],dict(unique=108,primary_switch=108,primary_active_switch=108))
        self.assertEqual(x["distinct_titles"],dict(unique=108,primary_switch=108,primary_active_switch=0))
        self.assertEqual(self.b["drop_primary"]["same_title"]["active"],108)
        self.assertEqual(self.b["drop_first_accepted"]["same_title"]["active"],216)

    def test_deep_cut_unique(self):
        a = self.b["drop_primary"]["exclusive"]
        self.assertEqual(a["n"],108)
        for method in ("H1","R1"):
            self.assertEqual(a[method+"_orphan"],108)
            self.assertEqual(a[method+"_error"],108)
        for method in ("EWR","RD"):
            self.assertEqual(a[method+"_orphan"],0)
            self.assertEqual(a[method+"_error"],0)
            self.assertEqual(a[method+"_depth_gain"],108)

    def test_replacement_without_deep_cut(self):
        a = self.b["drop_first_accepted"]["same_title"]
        self.assertEqual(a["readmitted"],216)
        self.assertEqual(a["R1_link_gain"],216)
        self.assertEqual(a["H1_error"],0)
        self.assertEqual(a["H1_orphan"],216)
        self.assertEqual(a["EWR_error"],216)
        for k in ("R0","R1","RD"):
            self.assertEqual(a[k+"_linked"],216)
            self.assertEqual(a[k+"_error"],0)

    def test_no_joint_opportunity_in_current_grid(self):
        for by_kind in self.b.values():
            self.assertEqual(sum(v["n"] for v in by_kind.values()),864)
            for v in by_kind.values():
                self.assertEqual(v["RD_link_disagree"],0)
                self.assertEqual(v["EWR_link_disagree"],0)
                self.assertEqual(v["readmitted_and_RD_depth_diff"],0)
                self.assertEqual(v["readmitted_and_R0_RD_diff"],0)
                self.assertEqual(v["RD_depth_gain"],v["RD_board_changed"])

    def test_shared_route_and_misleading_route_are_not_exchangeable(self):
        s = self.b["drop_primary"]
        for kind in ("distinct_titles","misleading"):
            self.assertEqual(s[kind]["eligible"],216)
            self.assertEqual(s[kind]["readmitted"],0)
        self.assertEqual(s["distinct_titles"]["eligible_but_wrong"],0)
        self.assertEqual(s["misleading"]["eligible_but_wrong"],216)
        for method in r.METHODS:
            self.assertEqual(s["misleading"][method+"_error"],216)
            self.assertEqual(s["distinct_titles"][method+"_error"],0)
        self.assertEqual(self.b["drop_first_accepted"]["misleading"]["eligible_but_wrong"],108)

    def test_weighting_can_flip_the_sign(self):
        rows = self.b["drop_first_accepted"]
        gains = {k:t["EWR_depth_gain"] for k,t in rows.items()}
        self.assertEqual(gains,dict(exclusive=108,same_title=-216,distinct_titles=0,misleading=0,unrelated=54))
        self.assertEqual(r.weights(rows,"EWR_depth_gain"),dict(per_rendering="-1/16",per_condition="1/10"))
        self.assertEqual(r.weights(rows,"RD_depth_gain"),dict(per_rendering="3/16",per_condition="3/10"))
        self.assertEqual(r.weights(self.b["drop_primary"],"EWR_depth_gain"),
                         dict(per_rendering="1/8",per_condition="3/10"))

    def test_reject_broken_terminal_edge(self):
        view,pair,key = next(row for row in self.data if row[2]["kind"] == "exclusive")
        task = r.Lookup(view)
        path, trace = task.trace()
        trace["waves"][2]["readers"][0]["triggers"] = []
        with self.assertRaisesRegex(ValueError, "changed factual routing"):
            r.evaluate(task,pair["pair"],"drop_primary",path,trace)


if __name__ == "__main__":
    unittest.main()
