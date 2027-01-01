"""Only released seed-one anonymous summaries and in-memory negative cases."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import check_depth68 as d
else:
    import check_depth68 as d


class CheckDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.heads = d.heads_for(1)
        cls.doc = d.base.load(d.base.file(cls.heads))
        cls.prior = d.base.load(d.base.file(cls.heads[:3]))
        cls.paired = d.base.pair63.audit("musique",1)
        cls.first = cls.doc["runs"][cls.heads[0]]["steps"][0]

    def test_seed_one_exact_legacy_results(self):
        old,new = d.base.verify(),d.verify(1)
        for k in ("status","missing","sha256","unchanged_prior_runs","runs","pooled","timing"):
            self.assertEqual(new[k],old[k])
        self.assertEqual(new["paired_sha256"],d.base.PAIR)
        self.assertEqual(list(new["prior_sha256"].values()),[d.base.OLD])
        self.assertEqual(new["pooled"]["hard"]["matched"],0)
        self.assertEqual(new["pooled"]["hard"]["change_bounds"],[0,13])
        self.assertEqual(new["pooled"]["rd"]["change_bounds"],[0,11])

    def test_preflight_no_evidence_reads(self):
        with patch.object(d.base,"digest",side_effect=AssertionError), \
             patch.object(d.base,"load",side_effect=AssertionError):
            self.assertEqual(d.verify(1,preflight=True)["status"],"files_present_only")
            with patch.object(d.Path,"is_file",return_value=False):
                for args in (["2"],["--seed","2","--preflight"]):
                    out = io.StringIO()
                    with redirect_stdout(out):
                        self.assertEqual(d.cli(args),2)
                    z = json.loads(out.getvalue())
                    self.assertEqual(z["status"],"incomplete")
                    self.assertIn("audit50/paired-musique-s2.json",z["missing"])
                    self.assertIn("audit63/depth-musique-R0-s2+RD-s2+F-CS-s2+S-s2.json",z["missing"])
                    self.assertNotIn("pooled",z)

    def test_inventory_has_no_seed_one_dependency_for_later_seeds(self):
        with patch.object(d.Path,"is_file",return_value=False):
            for seed in (2,3,4,5):
                heads,old,paths = d.inventory(seed)
                self.assertEqual(old,[])
                self.assertEqual(len(paths),58)
                self.assertTrue(all("-s"+str(seed) in p.name for p in paths))
                for h in heads:
                    self.assertIn(d.E/f"audit62/cost-musique-{h}.json",paths)
                    self.assertIn(d.E/f"audit63/timing-musique-{h}.json",paths)
                self.assertIn(d.base.file(heads),paths)
            heads,prior,paths = d.inventory(1)
            self.assertEqual(prior,[heads[:3]])
            self.assertIn(d.E/"audit62/cost-musique-2-s1.json",paths)
            self.assertIn(d.base.file(heads[:3]),paths)
        for bad in (0,6,True,"1",None):
            with self.assertRaises(ValueError):
                d.verify(bad)

    def test_optional_other_triple(self):
        triple = d.heads_for(3)[1:]
        expected = d.base.file(triple)
        with patch.object(d.Path,"is_file",lambda self:self==expected):
            _,old,paths = d.inventory(3)
            self.assertEqual(old,[triple])
            self.assertIn(expected,paths)

    def test_three_arm_snapshot_drift(self):
        for name in ("receipt","signal","steps"):
            changed = deepcopy(self.prior)
            run = changed["runs"][self.heads[1]]
            if name=="steps":
                run["steps"][1]["roots"] += 1
            else:
                run[name] = "0"*64
            with self.subTest(name=name),self.assertRaises(ValueError):
                d.compare_prior(self.doc,changed,self.heads[:3])
        changed = deepcopy(self.doc)
        changed["pooled"]["hard"]["deep"]["questions"]["roots"] = 6
        with self.assertRaises(ValueError):
            d.compare_prior(changed,self.prior,self.heads[:3])

    def test_depth_corruption(self):
        for path,value in (
            ("dataset","wiki"),("training_only",False),("definitions.comparison","changed"),
            ("pooled.runs",3),("pooled.questions",129),("pooled.training_rollouts",2047),
            ("pooled.hard.deep.counts.missing",0),("pooled.rd.deep.counts.exact",1),
            ("pooled.hard_to_rd.none__deep.roots",1),("pooled.hard_to_rd.deep__deep.questions",0),
            ("runs.S-s1.summary.hard.all.counts.lost",999),
            ("runs.S-s1.summary.rd.deep.counts.one_gate_off",False),
            ("runs.S-s1.summary.rd.all.counts.roots",0),("runs.S-s1.steps",[])):
            bad = deepcopy(self.doc)
            row = bad
            *fields,key = path.split(".")
            for name in fields:
                row = row[name]
            row[key] = value
            with self.subTest(path=path),self.assertRaises(ValueError):
                d.shape(bad,self.heads)
        with self.assertRaises(ValueError):
            d.shape(self.doc,d.heads_for(2))

    def test_first_update_release_binding(self):
        d.check_pair(1,self.paired,d.base.PAIR,self.first)
        bad = deepcopy(self.paired)
        bad["coverage"]["S"]["decomp"] = False
        with self.assertRaises(ValueError):
            d.check_pair(1,bad,d.base.PAIR,self.first)
        for seed in (1,2):
            bad = dict(self.paired,seed=seed,report_sha256="0"*64)
            with self.assertRaises(ValueError):
                d.check_pair(seed,bad,"0"*64,self.first)
        with self.assertRaises(ValueError):
            d.check_pair(1,self.paired,d.base.PAIR,dict(self.first,roots=0))

    def test_bad_pins_and_rejected_receipt(self):
        original = d.base.digest
        for file in (d.base.file(self.heads[:3]),d.base.file(self.heads),d.J/"audit63/depth63.py"):
            with self.subTest(path=file.name),patch.object(
                    d.base,"digest",side_effect=lambda f:"0"*64 if f==file else original(f)):
                with self.assertRaises(ValueError):
                    d.verify(1)
        with patch.object(d,"verify",side_effect=ValueError("synthetic")):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(d.cli(["1"]),1)
            self.assertEqual(json.loads(out.getvalue())["status"],"failed")


if __name__=="__main__":
    unittest.main()
