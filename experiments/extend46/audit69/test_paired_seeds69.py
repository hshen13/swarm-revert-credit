"""No raw examples. Released anonymous inputs and in-memory counterexamples only."""
from contextlib import redirect_stdout
from copy import deepcopy
from itertools import product
from unittest.mock import patch
import io
import unittest

if __package__:
    from . import paired_seeds69 as p
else:
    import paired_seeds69 as p


class PairedSeeds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = p.verify(2)["by_seed"]
        cls.doc = p.read(p.E/"audit50/paired-musique-s2.json")[0]

    def test_released_first_steps(self):
        for k,n,r,a,roots,hard,rd in (("1",1276,1209,67,321,39,38),("2",1303,1238,65,323,30,30)):
            out = self.series[k]
            inv = out["inventory"]
            self.assertEqual([inv[z] for z in ("actions","readers","answerers","roots")],[n,r,a,roots])
            self.assertEqual(out["paired_only_overlap"],[0,8])
            self.assertEqual(out["interaction"]["changed_root_overlap"],[8,8])
            for name,c in ((p.X,hard),(p.Y,rd)):
                d = out[name]
                self.assertEqual((d["changed"],d["other_actions"],d["other_changes"]),(8,n-c,0))
                self.assertEqual(d["teacher"]["matched_token_changes"],0)
        self.assertEqual(self.series["1"]["interaction"]["common_equal_nonzero"],[8,8])
        self.assertEqual(self.series["2"]["interaction"]["common_equal_nonzero"],[7,7])
        self.assertEqual(self.series["2"]["interaction"]["unique_delta_direction"],"X_positive_Y_negative")
        self.assertEqual(self.series["2"]["interaction"]["decomposition"]["negative"],1)

    def test_exhaustive_small_bounds(self):
        # Multiple possible overlap sizes survive identical marginal counts.
        cases = {}
        for values in product((-1,0,1),repeat=8):
            x,y = values[:4],values[4:]
            a,b = sum(map(bool,x)),sum(map(bool,y))
            c = sum(u!=v for u,v in zip(x,y))
            t = sum(bool(u) and bool(v) for u,v in zip(x,y))
            cases.setdefault((a,b,4,c),set()).add(t)
        for key,actual in cases.items():
            self.assertEqual(p.overlap(*key),[min(actual),max(actual)])
        self.assertEqual(p.overlap(8,8,30,2),[7,8])
        for bad in ((8,5,15,1),(5,5,5,6),(1,1,2,3),(1,2,2,-1)):
            self.assertRaises(ValueError,p.overlap,*bad)

    def test_inconsistent_interaction(self):
        out = self.series["2"]
        x,y = out[p.X],out[p.Y]
        z = out["interaction"]
        for changes in (dict(changed=0),dict(sum_signed=-z["sum_signed"]),
                        dict(affected_rollouts=0),dict(sum_abs=.001),dict(gt_1em3=2)):
            with self.assertRaises(ValueError):
                p.interaction(x,y,dict(z,**changes))
        bad = dict(z["decomposition"],nonbinary=1,positive=1,negative=0,gate_unchanged=1)
        self.assertRaises(ValueError,p.interaction,x,y,z,bad)
        inverted = p.interaction(y,x,dict(z,sum_signed=-z["sum_signed"]))
        self.assertEqual(inverted["unique_delta_direction"],"X_negative_Y_positive")

    def test_reject_marginal_corruptions(self):
        for field,value in (
            ("seed_index",1),("same_union",False),("violations",["bad"]),("after_readmission_cascades",31),
            ("cost.logical.P.sequences",653),("cost.physical.microbatches",1),
            ("F_CS_vs_S.teacher.edit_non_cascade.same_input_logp.changed",1),
            ("R0_vs_RD.teacher.all.same_input_token_logp.changed",1),
            ("F_CS_vs_S.teacher.factual.same_input_token_logp.n",755),
            ("R0_vs_RD.teacher.correction.different_input",1),
            ("R0_vs_RD.teacher.all.row_changed.same_input",1),
            ("R0_vs_RD.advantages.posted_non_cascade.sum_abs",.01),
            ("F_CS_vs_S.advantages.answerers.changed",1),
            ("R0_vs_RD.advantages.unposted.n",0),
            ("F_CS_vs_S.advantages.posted_cascade.sign_reversals",4),
            ("F_CS_vs_S.advantages.all.n",False)):
            d = deepcopy(self.doc)
            *parts,k = field.split(".")
            cell = d
            for f in parts:
                cell = cell[f]
            cell[k] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                p.paired(d,2)

    def test_prefix_and_missing_files(self):
        with patch.object(p.Path,"exists",return_value=False):
            release = p.verify(1)["by_seed"]
        self.assertEqual(set(release),{"1"})
        self.assertIsNone(release["1"]["interaction"])
        self.assertEqual(release["1"]["paired_only_overlap"],[0,8])
        with patch.object(p,"read",side_effect=FileNotFoundError),redirect_stdout(io.StringIO()):
            self.assertEqual(p.cli(["3"]),2)
        for bad in (-1,0,True,6):
            self.assertRaises(ValueError,p.verify,bad)

    def test_shadow_mismatch(self):
        s = p.read(p.E/"audit50/shadow-musique-RD-s2-1.json")[0]
        z = p.paired(self.doc,2)
        self.assertIsNone(p.attach(z,self.doc,s,None).get("decomposition"))
        s["contrasts"][p.X]["gt_1em3"]+=1
        self.assertRaises(ValueError,p.attach,z,self.doc,s,None)


if __name__=="__main__":
    unittest.main()
