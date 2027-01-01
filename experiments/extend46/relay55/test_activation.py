"""Deterministic metadata and numeric arrays only. No corpus or model access."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import activation as a


def fixture(signal=.006,noise=1e-5):
    # Deliberately independent of activation.enabled and the numerical checker.
    schedule = ("source","other","source","source","other","answerer","other","answerer")
    manifest = []
    runs = {x:[] for x in ("hf_off","hf_on","off","on","mix","inverse","readers",
                  "off_repeat","on_repeat","mix_repeat","inverse_repeat","readers_repeat")}
    for i in range(64):
        role = schedule[i%8]
        n = i//8
        slot = {"source":n,"other":(n+1)%8,"answerer":None}[role]
        row = dict(request_id=f"id-{i}",role=role,slot=slot,source_slots=[n,n+8],
                   prompt_tokens=2,completion_tokens=4,prompt_sha256=a.digest([64,i]),
                   completion_sha256=a.digest([40,70,i,1]))
        manifest.append(row)
        for name,records in runs.items():
            mode = name.removesuffix("_repeat")
            apply = role in {"hf_off":(),"hf_on":schedule,"off":(),"on":schedule,"mix":("source",),
                             "inverse":("other",),"readers":("source","other")}[mode]
            offset = noise if name.endswith("_repeat") else 0.
            logp = [-1.-i/100 + offset + (signal*s if apply else 0.) for s in (1,-1,-1,1)]
            records.append(dict(deepcopy(row),adapter=apply,logp=logp))
    return manifest,runs


def run(m,t):
    return a.audit(m,t,manifest_sha256=a.digest(m))


class TestActivation(unittest.TestCase):
    def test_all_and_both_masks(self):
        m,t = fixture()
        result = run(m,t)
        self.assertEqual(result["status"],"pass")
        self.assertTrue(result["passed"])
        self.assertEqual(result["runs_sha256"],a.digest(t))
        for role,n in (("source",24),("other",24),("answerer",16),("all",64)):
            g = result["groups"][role]
            self.assertEqual(g["witnesses"],n)
            self.assertEqual(g["tokens"],4*n)
            self.assertAlmostEqual(g["controls"]["signal"]["request_mae"],.006)
        self.assertEqual(a.policy()["active_roles"]["mix"],["source"])
        self.assertEqual(a.policy()["active_roles"]["inverse"],["other"])
        self.assertEqual(a.policy()["active_roles"]["readers"],["source","other"])
        self.assertIn("answerer",a.policy()["active_roles"]["on"])

    def test_natural_variation_cannot_qualify(self):
        for signal,noise in ((0,0),(1e-6,1e-8),(.003,.0006)):
            m,t = fixture(signal,noise)
            result = run(m,t)
            self.assertFalse(result["passed"])
            self.assertIn(result["status"],("inconclusive","fail"))
        m,t = fixture(1e-7,1e-9)
        self.assertEqual(run(m,t)["status"],"inconclusive")

    def test_silent_adapter_below_absolute_tolerance(self):
        m,t = fixture()
        for name in t:
            if name.startswith("hf_"):
                continue
            for i,row in enumerate(t[name]):
                if row["adapter"]:
                    row["logp"] = [x+1e-6 for x in t["off"][i]["logp"]]
        result = run(m,t)
        self.assertEqual(result["status"],"fail")
        self.assertIn("all.wrong_signed_activation",result["failures"])
        self.assertLess(result["groups"]["all"]["parity"]["on"]["token_mae"],a.PARITY)

    def test_signed_swap_without_mean_shift(self):
        m,t = fixture()
        for name in ("on","on_repeat"):
            for row in t[name]:
                seq = row["logp"]
                row["logp"] = seq[2:]+seq[:2]
        self.assertIn("all.wrong_signed_activation",run(m,t)["failures"])

    def test_one_wrong_route_or_leak_fails_even_with_correct_flag(self):
        for phase in ("mix","inverse","readers"):
            for i in (0,1,5):
                m,t = fixture()
                role = m[i]["role"]
                row = t[phase+"_repeat"][i]
                other = "off" if row["adapter"] else "on"
                row["logp"] = list(t[other][i]["logp"])
                result = run(m,t)
                self.assertFalse(result["passed"])
                self.assertIn(role+"."+phase+".wrong_endpoint",result["failures"])
                self.assertEqual(result["groups"][role]["routes"][phase]["failed_request_indices"],[i])

    def test_sparse_activation_not_representative(self):
        m,t = fixture(.1,0.)
        for i,row in enumerate(m):
            if row["role"]=="answerer" and i>7:
                for records in t.values():
                    records[i]["logp"] = list(t["hf_off"][i]["logp"])
        result = run(m,t)
        self.assertEqual(result["status"],"inconclusive")
        self.assertEqual(result["groups"]["answerer"]["witnesses"],2)

    def test_absolute_backend_drift_even_with_exact_contrast(self):
        m,t = fixture(.2,0.)
        for name,rows in t.items():
            if name.startswith("hf_"):
                continue
            for row in rows:
                row["logp"] = [v-.025 for v in row["logp"]]
        self.assertIn("all.off.hf_parity",run(m,t)["failures"])

    def test_missing_runs_bad_rows_or_order(self):
        for change in (
            lambda t:t.pop("mix_repeat"),
            lambda t:t["on"].pop(),
            lambda t:t["readers"].reverse(),
            lambda t:t["hf_off"][0].update(extra="unregistered"),
            lambda t:t["off"][0].update(prompt_sha256="e"*64),
            lambda t:t["off"][0].update(completion_sha256="f"*64),
            lambda t:t["on"][1].update(completion_tokens=6),
            lambda t:t["mix"][5].update(adapter=True),
            lambda t:t["mix"][5].update(adapter=0),
            lambda t:t["off"][1]["logp"].pop(),
            lambda t:t["off"][0]["logp"].__setitem__(3,True),
            lambda t:t["off"][0]["logp"].__setitem__(3,1e-7),
            lambda t:t["hf_on"][0]["logp"].__setitem__(3,float("nan")),
            lambda t:t["on"][0]["logp"].__setitem__(3,-float("inf"))):
            m,t = fixture()
            change(t)
            with self.assertRaises(ValueError):
                run(m,t)

    def test_pin_assignment_hash_shape_and_distinctness(self):
        m,t = fixture()
        with self.assertRaises(ValueError):
            a.audit(m,t,manifest_sha256="0"*64)
        for change in (
            lambda m:m[0].update(slot=2),
            lambda m:m[0].update(source_slots=[2,2]),
            lambda m:m[0].update(prompt_tokens=0),
            lambda m:m[0].update(prompt_sha256="not_a_hash"),
            lambda m:m[0].update(request_id=m[1]["request_id"]),
            lambda m:m[5].update(role="other"),
            lambda m:[row.update(prompt_sha256="a"*64,completion_sha256="b"*64) for row in m]):
            m,t = fixture()
            change(m)
            with self.assertRaises(ValueError):
                a.validate_manifest(m,a.digest(m))


if __name__=="__main__":
    unittest.main()
