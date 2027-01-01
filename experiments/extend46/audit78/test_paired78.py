"""Local, pinned anonymous records and in-memory perturbations."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
import json
from math import fsum
from unittest.mock import patch
import unittest

if __package__:
    from . import paired78 as p
else:
    import paired78 as p


def stats(x):
    return dict(sum_signed=fsum(x), sum_abs=fsum(map(abs,x)), max_abs=max(map(abs,x)))


class FirstUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checked = p.verify()
        folder = p.ROOT/"evidence/audit50"
        cls.doc = json.loads(p.pinned(folder/"paired-musique-s5.json", p.PAIRED[4]))
        cls.shadow = json.loads(p.pinned(folder/"shadow-musique-R0-s5-1.json", p.SHADOW[4]))

    def test_physical_vs_logical(self):
        t = self.checked["pooled"]
        self.assertEqual(list(self.checked["by_seed"]), list("12345"))
        self.assertEqual(t["physical_per_arm"], dict(completion_tokens=25077, microbatches=577,
                                                      prompt_tokens=1559639, sequences=3339))
        self.assertEqual(t["physical_four_arm_charges"]["sequences"], 13356)
        self.assertEqual([t["logical"][k]["sequences"] for k in "DHPG"], [3055,3055,3325,520])
        self.assertEqual((t["question_seed_pairs"], t["distinct_training_questions"]), (80,16))
        self.assertEqual(t["inventory"]["actions"], 6358)
        self.assertEqual(t["inventory"]["roots"], 1605)
        self.assertEqual(t["interaction"]["changed_root_overlap"], [48,48])
        self.assertEqual(t["interaction"]["opposite_delta_bounds"], [1,1])

    def test_changes_and_sensitivity(self):
        for key,c,hit,miss,tok in [(p.X,156,2783,272,20837), (p.Y,155,3325,0,24697)]:
            seeds = [x["contrasts"][key] for x in self.checked["by_seed"].values()]
            self.assertEqual([x["changed"] for x in seeds], [8,8,9,11,12])
            t = self.checked["pooled"]["contrasts"][key]
            self.assertEqual((t["cascades"], t["other_actions"], t["other_changes"]), (c,6358-c,0))
            self.assertEqual([t["teacher"][k] for k in ("same_input","different_input","matched_tokens")],
                             [hit,miss,tok])
            self.assertNotEqual(t["equal_seed_changed_per_cascade"], t["pooled_changed_per_cascade"])
            z = t["sensitivity"]
            self.assertGreater(min(z["leave_one_seed_signed"]), 0)
            curve = z["certified_removal_prefix"]
            self.assertEqual([x["seed"] for x in curve], [4,5,3])
            self.assertTrue(all(x["signed_peak"] > 0 for x in curve))
            self.assertGreater(curve[1]["remaining_signed"], 0)
            self.assertLess(curve[2]["remaining_signed"], 0)

    def test_refuse_missing_or_modified_fifth(self):
        real = p.pinned
        for name in ("paired-musique-s5.json", "shadow-musique-R0-s5-1.json"):
            for issue,code,status in [(FileNotFoundError,2,"incomplete"), (ValueError,1,"failed")]:
                def altered(path,pin):
                    if path.name == name:
                        raise issue("redacted")
                    return real(path,pin)
                with patch.object(p,"pinned",altered),redirect_stdout(StringIO()) as out:
                    self.assertEqual(p.cli(),code)
                    self.assertEqual(json.loads(out.getvalue()),dict(status=status))

    def test_actual_digest_check(self):
        with self.assertRaisesRegex(ValueError,"unrecognized"):
            p.pinned(p.ROOT/"evidence/audit50/paired-musique-s5.json",p.PAIRED[3])

    def test_drift_and_unpaired_sampling(self):
        for key in ("same_sampled_calls_and_final_boards","same_union","same_initial_weights",
                    "F_CS_vs_S.same_microbatch_indices","R0_vs_RD.teacher.factual.row_changed.same_input",
                    "F_CS_vs_S.teacher.all.ordered_batch_inputs_changed.any_token_changed",
                    "F_CS_vs_S.teacher.edit_non_cascade.shape_changed.logp_changed",
                    "R0_vs_RD.teacher.edit_cascade.same_input_logp.changed",
                    "R0_vs_RD.teacher.correction.same_input_token_logp.changed",
                    "R0_vs_RD.advantages.unposted.changed","F_CS_vs_S.advantages.answerers.sum_abs",
                    "F_CS_vs_S.advantages.posted_non_cascade.changed"):
            doc = deepcopy(self.doc)
            *parts, leaf = key.split(".")
            node = doc
            for part in parts:
                node = node[part]
            node[leaf] = False if node[leaf] is True else 1
            with self.subTest(field=key),self.assertRaises(ValueError):
                p.one(5,doc,self.shadow)

    def test_invalid_physical_union_and_packing(self):
        cost = deepcopy(self.doc["cost"])
        cost["physical"]["sequences"] = 1400
        cost["physical"]["microbatches"] = 300
        with self.assertRaisesRegex(ValueError,"projection"):
            p.layout(cost,66,456)
        # A mean width of eight replies per microbatch cannot also include
        # an oversized singleton in each microbatch.
        cost["physical"].update(sequences=720, microbatches=90)
        with self.assertRaisesRegex(ValueError,"capacity"):
            p.layout(cost,66,456)

    def test_shadow_provenance(self):
        with self.assertRaisesRegex(ValueError,"shadow"):
            p.one(5,self.doc,dict(self.shadow,head="R0-s4"))

    def test_greedy_seed_maxima_are_not_enough(self):
        z = p.sensitivity([stats([9,-7]), stats([6]), stats([5])])
        self.assertEqual(len(z["certified_removal_prefix"]),1)
        z = p.sensitivity([stats([9,-6,-4]), stats([3])])
        self.assertEqual(z["certified_removal_prefix"],[])

    def test_every_certified_prefix_matches_event_order(self):
        ranks = set()
        for seq in product((-4,-1,0,2,6),repeat=6):
            z = p.sensitivity([stats(seq[j:j+2]) for j in (0,2,4)])
            ordered = sorted(seq,key=abs,reverse=True)
            for r in z["certified_removal_prefix"]:
                k = r["rank"]
                ranks.add(k)
                self.assertEqual(r["signed_peak"],ordered[k-1])
                self.assertEqual(r["remaining_signed"],fsum(ordered[k:]))
                self.assertAlmostEqual(r["cumulative_abs_share"],fsum(map(abs,ordered[:k]))/z["full_abs"])
        self.assertEqual(ranks,{1,2,3})


if __name__ == "__main__":
    unittest.main()
