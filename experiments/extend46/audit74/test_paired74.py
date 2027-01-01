"""Published anonymous first-update records and in-memory counterexamples only."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
from math import fsum
from unittest.mock import patch
import unittest

if __package__:
    from . import paired74 as p
else:
    import paired74 as p


class Paired74(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = p.verify(4)
        cls.doc = p.v.read(p.v.E/"audit50/paired-musique-s4.json")[0]

    def test_totals(self):
        t = self.original["pooled"]
        self.assertEqual(t["inventory"],dict(actions=5094,readers=4832,answerers=262,roots=1266,unposted=3566))
        self.assertEqual(t["interaction"]["changed_root_overlap"],[36,36])
        self.assertEqual(t["interaction"]["opposite_delta_bounds"],[1,1])
        for key,match,tokens,n in ((p.X,2192,16373,4971),(p.Y,2602,19321,4972)):
            d = t["contrasts"][key]
            self.assertEqual((d["other_actions"],d["other_changes"],d["changed"]),(n,0,36))
            z = d["teacher"]
            self.assertEqual((z["same_input"],z["matched_tokens"],z["matched_token_changes"]),(match,tokens,0))
            self.assertTrue(d["concentration"]["top_two_certified"])
            self.assertLess(d["concentration"]["remaining_signed_sum"],0)
            self.assertGreater(d["sum_signed"],0)

    def test_only_one_shadow_and_no_decomp(self):
        exists = p.Path.exists
        def available(path):
            return path.name.startswith("shadow-musique-R0-") and exists(path)
        with patch.object(p.Path,"exists",available):
            self.assertEqual(p.verify(4),self.original)

    def test_without_shadow(self):
        with patch.object(p.Path,"exists",return_value=False):
            out = p.verify(4)["pooled"]
        self.assertEqual(out["contrasts"],self.original["pooled"]["contrasts"])
        self.assertEqual(out["interaction"]["changed_root_overlap"],[0,36])
        self.assertNotIn("changed",out["interaction"])
        self.assertFalse(out["interaction"]["all_shadows_available"])

    def test_inconsistent_second_copy(self):
        read = p.v.read
        def bad(path):
            doc,digest = read(path)
            if path.name=="shadow-musique-S-s4-1.json":
                doc["counts"]["roots"] += 1
            return doc,digest
        with patch.object(p.v,"read",bad),self.assertRaises(ValueError):
            p.verify(4)

    def test_reject_layout_token_and_action_drift(self):
        for dotted in ("F_CS_vs_S.teacher.edit_non_cascade.same_input_token_logp.changed",
                       "R0_vs_RD.teacher.all.same_input_logp.changed",
                       "R0_vs_RD.teacher.correction.shape_changed.same_input",
                       "F_CS_vs_S.advantages.posted_non_cascade.changed",
                       "R0_vs_RD.advantages.answerers.changed","R0_vs_RD.advantages.unposted.changed"):
            with self.subTest(field=dotted),self.assertRaises(ValueError):
                doc = deepcopy(self.doc)
                node = doc
                *path,name = dotted.split(".")
                for k in path:
                    node = node[k]
                node[name] += 1
                p.v.paired(doc,4)

    def test_incompatible_peak_or_bins(self):
        row = dict(changed=2,gt_1e_6=2,gt_1e_3=2,gt_1e_2=1,sum_abs=.6,max_abs=.5,sum_signed=.6)
        self.assertRaises(ValueError,p.check_thresholds,row)
        self.assertRaises(ValueError,p.check_thresholds,dict(row,gt_1e_2=2,sum_signed=0))

    def test_missing_and_synthetic_fifth(self):
        with patch.object(p.v,"read",side_effect=FileNotFoundError),redirect_stdout(StringIO()):
            self.assertEqual(p.cli(["5"]),2)
        read = p.v.read
        def synthetic(path):
            if path.name=="paired-musique-s5.json":
                return dict(self.doc,seed_index=5),"1"*64
            return read(path)
        with patch.object(p.v,"read",synthetic),patch.object(p.Path,"exists",return_value=False):
            self.assertFalse(p.verify(5)["by_seed"]["5"]["pinned"])
            self.assertTrue(p.verify(5,pin5="1"*64)["by_seed"]["5"]["pinned"])
            self.assertRaises(ValueError,p.verify,5,pin5="2"*64)
        for k in (True,0,6,4.):
            self.assertRaises(ValueError,p.verify,k)

    def test_peak_certificates(self):
        # The largest two seed maxima can miss a larger runner-up in one
        # seed. No removal sign is reported unless the certificate holds.
        def stats(v):
            return dict(sum_abs=fsum(map(abs,v)),max_abs=max(map(abs,v)),sum_signed=fsum(v))
        z = p.leading([stats([3.,2.]),stats([1.])])
        self.assertFalse(z["top_two_certified"])
        self.assertIsNone(z["remaining_signed_sum"])
        passed = 0
        for values in product((-3.,-1.,0.,2.,4.),repeat=5):
            z = p.leading([stats(values[:2]),stats(values[2:4]),stats(values[4:])])
            if not z["top_two_certified"]:
                continue
            passed += 1
            ranked = sorted(values,key=abs,reverse=True)
            self.assertAlmostEqual(z["top_two_share_lower"],sum(map(abs,ranked[:2]))/sum(map(abs,ranked)))
            self.assertAlmostEqual(z["remaining_signed_sum"],fsum(ranked[2:]))
        self.assertGreater(passed,0)


if __name__=="__main__":
    unittest.main()

