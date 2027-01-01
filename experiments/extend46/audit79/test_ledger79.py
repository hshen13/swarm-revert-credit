"""Read-only checks for the MuSiQue training ledger."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("ledger79", Path(__file__).with_name("ledger79.py"))
ledger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ledger)


class CheckLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = ledger.archive()
        cls.data, cls.pins = ledger.read_run("S-s4", cls.manifest)
        cls.first = json.loads((ledger.ROOT/"evidence/audit78/initial78.json").read_bytes())["seeds"][3]
        cls.pair = ledger.paired(4, cls.manifest, cls.first)
        cls.row = cls.data["cost"]["runs"]["S-s4"]

    def test_reject_noncanonical_prefix(self):
        for k in (0, 3, 6, True, 4.0, "5"):
            with self.assertRaises(ValueError):
                ledger.run(k)

    def test_combined_cost_file_only_for_initial_R0_RD(self):
        for seed in (1,2,3,4):
            names = [ledger.names(f"{a}-s{seed}")["cost"] for a in ledger.ARMS]
            self.assertEqual(len(set(names)), 3 if seed == 1 else 4)
        h = ledger.read_run("R0-s1", self.manifest)[0]
        self.assertEqual(set(h["cost"]["runs"]), {"R0-s1","RD-s1"})

    def test_tampered_count_inside_plausible_bounds_is_still_rejected(self):
        original = Path.read_bytes
        def changed(path):
            raw = original(path)
            if path.name == "cost-musique-S-s4.json":
                obj = json.loads(raw)
                obj["runs"]["S-s4"]["totals"]["train_em"] += 1
                return json.dumps(obj).encode()
            return raw
        with patch.object(Path, "read_bytes", changed):
            with self.assertRaisesRegex(ValueError,"archived run"):
                ledger.read_run("S-s4", self.manifest)

    def test_initialization_timing_and_shadow_binding(self):
        for path in (("receipt","initial"), ("rescue","inputs"), ("receipt","caps"),
                     ("cost","runs","S-s4","first_union"), ("timing","rescue"),
                     ("timing","heads","S-s4","direct"), ("4","source"), ("6","physical")):
            with self.subTest(path=path):
                data = deepcopy(self.data)
                item = data
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = 999
                with self.assertRaises(ValueError):
                    ledger.trace("S-s4",data,self.pins,self.first,self.pair)

    def test_reject_irreconcilable_training_counters(self):
        for k in ("policy_calls", "optimizer_steps", "optimizer_completion_tokens",
                  "teacher_padded_positions", "scored_boards", "no_action_steps", "elapsed_this_attempt"):
            with self.subTest(field=k):
                v = deepcopy(self.row)
                v["totals"][k] += 1
                with self.assertRaises(ValueError):
                    ledger.charge("S",v,self.data["receipt"])
        for field, bad in (("policy_output",10**8), ("unparsable",513), ("empty",True),
                           ("credit_seconds",float("nan")), ("policy_cached_input",10**12),
                           ("final_cut",64), ("train_em",-1)):
            with self.subTest(field=field):
                v = deepcopy(self.row)
                v["totals"][field] = bad
                with self.assertRaises(ValueError):
                    ledger.charge("S",v,self.data["receipt"])

    def test_optimizer_exposures_count_both_epochs_exactly_once(self):
        r = deepcopy(self.row)
        valid = ledger.charge("S",r,self.data["receipt"])
        self.assertEqual((valid["optimizer_steps"],valid["nonzero_gradient_steps"]), (64,60))
        r["zero_steps"][1] = deepcopy(r["zero_steps"][0])
        with self.assertRaises(ValueError):
            ledger.charge("S",r,self.data["receipt"])

    def test_cell_and_alias_counts_are_separately_linked(self):
        args = ("S", self.pins["receipt"], self.row)
        cell, mask = ledger.auxiliaries(4,self.manifest)
        out = ledger.crosscheck(*args,cell,mask)
        self.assertEqual(out["train_em_with_alias"]+out["train_em_without_alias"],221)
        self.assertEqual(out["no_action_batches"],2)
        cell["runs"]["S"]["counts"]["em"] += 1
        with self.assertRaisesRegex(ValueError,"cell counts"):
            ledger.crosscheck(*args,cell,mask)
        cell, mask = ledger.auxiliaries(4,self.manifest)
        mask["runs"]["S"]["groups"]["no_alias"]["correct"] += 1
        with self.assertRaisesRegex(ValueError,"alias accounting"):
            ledger.crosscheck(*args,cell,mask)
        cell, mask = ledger.auxiliaries(4,self.manifest)
        cell["runs"]["S"]["empty"][0]["update"] += 3
        with self.assertRaisesRegex(ValueError,"batch mismatch"):
            ledger.crosscheck(*args,cell,mask)

    def test_signed_interaction_keeps_negative_values(self):
        z = {a: {"x": n} for a,n in zip(ledger.ARMS,(2,5,15,12),strict=True)}
        self.assertEqual(ledger.contrasts(z),{"X":{"x":3},"Y":{"x":-3},"I":{"x":-6}})
        del z["RD"]
        with self.assertRaises(ValueError):
            ledger.contrasts(z)

    def test_baseline_prefix_and_ratio_of_sums(self):
        obj = ledger.run(4)
        p = obj["prefixes"]["4"]
        self.assertEqual(len(obj["checked_releases"]),16)
        self.assertEqual([p["all_arms"][k] for k in ("policy_trajectories","policy_calls","train_em",
                                                       "optimizer_steps","zero_gradient_steps")],
                         [8192,185562,3681,1024,30])
        self.assertEqual([p["delta"][d]["train_em"] for d in ("X","Y","I")],[8,1,-7])
        for a in ledger.ARMS:
            samples = [s["arms"][a] for s in obj["by_seed"].values()]
            self.assertEqual(p["rates_pct"][a]["policy_cuts"],
                             100*sum(s["policy_cuts"] for s in samples)/sum(s["policy_calls"] for s in samples))

    def test_five_seeds_preserve_all_previous_rows(self):
        if not all((ledger.ROOT/p).is_file() for p in ledger.names("S-s5").values()):
            self.skipTest("Fifth S-s5 release not complete")
        four = ledger.run(4)
        five = ledger.run(5)
        self.assertEqual(five["prefixes"]["4"],four["prefixes"]["4"])
        self.assertEqual(five["prefixes"]["5"]["all_arms"]["policy_trajectories"],10240)
        self.assertEqual(len(five["checked_releases"]),20)
        for n, v in four["by_seed"].items():
            self.assertEqual(five["by_seed"][n],v)

    def test_wrong_fifth_release_rejected(self):
        if not all((ledger.ROOT/p).is_file() for p in ledger.names("S-s5").values()):
            self.skipTest("Fifth S-s5 release not complete")
        with patch.object(ledger,"S5_RELEASE","0"*64):
            with self.assertRaisesRegex(ValueError, "fifth S release"):
                ledger.run(5)


if __name__ == "__main__":
    unittest.main()
