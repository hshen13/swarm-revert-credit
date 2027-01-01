"""CPU-only regression against anonymous 2Wiki releases, plus in-memory perturbations."""
import copy
from unittest import TestCase, main
from unittest.mock import patch
if __package__:
    from . import paired_local as mod
else:
    import paired_local as mod


class PairedTest(TestCase):
    def setUp(self):
        self.p, _ = mod.read(mod.E/"audit50"/"paired-wiki-s1.json")
        self.coverage, self.union, self.shadow = mod.references("wiki", 1)

    def verify(self, data=None):
        return mod.verify_report(self.p if data is None else data, "wiki", 1, self.union, self.shadow)

    def test_historical_releases(self):
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                a = mod.audit("wiki",seed)
                self.assertEqual(a["status"], "first_update_checked")
                self.assertTrue(a["receipts_present_for_all"])
                for branch in ("S_minus_F_CS", "RD_minus_R0"):
                    self.assertGreater(a["paired"][branch]["matched_tokens"], 0)
                    self.assertEqual(a["paired"][branch]["noncascade_changes"], 0)

    def test_missing_pair_does_not_pass(self):
        with patch.object(mod, "references", return_value=(self.coverage,self.union,self.shadow)), \
             patch.object(mod.Path, "exists", return_value=False):
            a = mod.audit("wiki",1)
        self.assertNotIn("paired", a)
        self.assertTrue(a["shadow_comparison_available"])
        self.assertEqual(a["status"], "waiting_for_four_arm_report")

    def test_no_unbound_pass(self):
        with patch.object(mod, "references", return_value=({},None,None)):
            self.assertEqual(mod.audit("wiki",1)["status"], "waiting_for_bound_reference")

    def test_invalid_seed(self):
        for args in (("wiki",4),("musique",6),("musique",False),("wiki",0)):
            self.assertRaises(ValueError,mod.audit,*args)

    def test_corruption(self):
        for path, value in (
            ("passed", 1), ("step",2), ("same_union",False), ("violations",["failed"]),
            ("same_initial_weights",False), ("union_sha256","0"*64),
            ("same_sampled_calls_and_final_boards", False), ("after_readmission_cascades",27),
            ("cost.logical.H.sequences",336), ("cost.physical.sequences",300),
            ("cost.logical.P.multi_alias_boards",1), ("cost.physical.microbatches",1),
            ("F_CS_vs_S.teacher.all.same_input_token_logp.changed",1),
            ("R0_vs_RD.teacher.all.ordered_batch_inputs_changed.same_input",1),
            ("F_CS_vs_S.advantages.unposted.n",0), ("F_CS_vs_S.advantages.answerers.changed",1),
            ("R0_vs_RD.advantages.posted_cascade.sign_reversals",2),
            ("R0_vs_RD.advantages.posted_non_cascade.sum_abs",.1),
            ("R0_vs_RD.teacher.factual.same_input_logp.n",63),
            ("R0_vs_RD.teacher.correction.sequences",29),
            ("F_CS_vs_S.teacher.edit_non_cascade.different_input",1),
            ("R0_vs_RD.noncascade_fraction_of_abs_delta",.1)):
            with self.subTest(field=path):
                p = copy.deepcopy(self.p)
                row = p
                keys = path.split(".")
                for k in keys[:-1]:
                    row = row[k]
                row[keys[-1]] = value
                self.assertRaises(ValueError,self.verify,p)

    def test_shadow_binding(self):
        self.shadow["contrasts"]["RD_vs_R0"]["sum_signed"] *= -1
        self.assertRaises(ValueError,self.verify)

    def test_double_alias_and_distinct_repaired_support(self):
        # Synthetic mutation. Remove one R0/RD correction and move that root to
        # the noncascade partition, preserving all observed nonzero changes.
        p, z = self.p, self.shadow["counts"]
        p["after_readmission_cascades"] -= 1
        z["repaired_cascades"] -= 1
        z["roots_with_rescue"] = z["saved_original_descendants"] = 1
        a = p["R0_vs_RD"]["advantages"]
        for k in ("posted_non_cascade", "posted_non_cascade_or_answerer", "all_except_cascades"):
            a[k]["n"] += 1
        a["posted_cascade"]["n"] -= 1
        t = p["R0_vs_RD"]["teacher"]
        for k, n in (("edit_cascade",-1), ("edit_non_cascade",1), ("correction",-1), ("all",-1)):
            for key in ("board_groups", "groups_all_inputs_same", "same_input", "sequences"):
                t[k][key] += n
            t[k]["same_input_logp"]["n"] += n
            t[k]["same_input_token_logp"]["n"] += 6*n
        path = p["cost"]["logical"]["P"]
        path["boards"] -= 1
        path["sequences"] -= 1
        path["completion_tokens"] -= 6
        for path in p["cost"]["logical"].values():
            path["multi_alias_boards"] = path["boards"]
            for key in ("sequences","completion_tokens","prompt_tokens"):
                path[key] *= 2
        for branch in ("F_CS_vs_S","R0_vs_RD"):
            for r in p[branch]["teacher"].values():
                for key in ("same_input","different_input","sequences"):
                    r[key] *= 2
                for key in ("same_input_logp","same_input_token_logp"):
                    r[key]["n"] *= 2
        out = self.verify()
        self.assertEqual(out["S_minus_F_CS"]["cascade"],out["RD_minus_R0"]["cascade"] + 1)
        self.assertEqual(out["S_minus_F_CS"]["matched_sequences"],614)


if __name__ == "__main__":
    main()
