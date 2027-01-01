"""In-memory regression suite. No model, checkpoint, data or label files."""
from copy import deepcopy
import json
import unittest

import supplement as s


def fixture(signal=.01):
    groups = ("source","other","answerer")
    eligibility = dict(hf_on=groups,hf_off=(),off=(),on=groups,mix=("source",),
                       inverse=("other",),readers=("source","other"))
    manifest,runs = [],{name:[] for name in s.RUNS}
    for i in range(64):
        role,slot = ("source",0) if i<24 else ("other",2) if i<48 else ("answerer",None)
        entry = dict(role=role,slot=slot,source_slots=[0,1],request_id=f"private-{i}",
                     prompt_tokens=2,completion_tokens=2,prompt_sha256=s.digest([i,5]),
                     completion_sha256=s.digest([6,7]))
        manifest.append(entry)
        for name,data in runs.items():
            flag = role in eligibility[name.removesuffix("_repeat")]
            data.append(dict(entry,adapter=flag,logp=[-1.+signal*flag,-1.-signal*flag]))
    return manifest,runs


def run(m,r):
    return s.audit(m,r,manifest_sha256=s.digest(m))


class Tests(unittest.TestCase):
    def test_pass_and_pin(self):
        m,r = fixture()
        before = deepcopy(r)
        out = run(m,r)
        self.assertEqual(out["policy_sha256"],s.digest(s.policy()))
        self.assertTrue(out["passed"])
        self.assertEqual(out["groups"]["all"]["eligible"],64)
        self.assertEqual(r,before)
        self.assertNotIn("private-",json.dumps(out,allow_nan=False))

    def test_quarter_silent(self):
        m,r = fixture()
        for k,rows in r.items():
            if not k.startswith("hf_"):
                for row in rows[::4]:
                    row["logp"] = [-1.,-1.]
        result = run(m,r)
        self.assertTrue(all(v["status"]=="pass" for v in result["legacy"].values()))
        self.assertEqual(result["status"],"fail")
        self.assertEqual(result["groups"]["all"]["eligible"],64)
        self.assertEqual(result["groups"]["all"]["failed_requests"],16)
        self.assertIn("all.signed_activation",result["failures"])

    def test_absent_or_weak_reference(self):
        for amount in (0.,1e-6):
            result = run(*fixture(amount))
            self.assertEqual(result["status"],"inconclusive")
            self.assertEqual(result["groups"]["all"]["weak_signal"],64)
        m,r = fixture()
        for name in ("hf_off_repeat","hf_on_repeat"):
            for row in r[name]:
                row["logp"] = [v+.003 for v in row["logp"]]
        result = run(m,r)
        self.assertEqual(result["status"],"inconclusive")
        self.assertEqual(result["groups"]["all"]["noisy_hf"],64)

    def test_route_or_endpoint_fault(self):
        for label,idx in (("mix",1),("inverse_repeat",30),("readers",52),("on_repeat",12)):
            m,r = fixture()
            row = r[label][idx]
            row["logp"] = [-1.,-1.] if row["adapter"] else [-.99,-1.01]
            out = run(m,r)
            self.assertEqual(out["status"],"fail")
            self.assertEqual(out["groups"]["all"]["failed_requests"],1)

    def test_uncovered_rows(self):
        m,r = fixture()
        for rows in r.values():
            rows[0]["logp"] = [-1.,-1.]
        result = run(m,r)
        self.assertTrue(result["passed"])
        self.assertEqual(result["groups"]["source"]["weak_hf"],1)
        for rows in r.values():
            for row in rows[:13]:
                row["logp"] = [-1.,-1.]
        self.assertIn("source.insufficient_hf_coverage",run(m,r)["inconclusive"])

    def test_order_and_drift(self):
        m,r = fixture()
        del r["hf_off_repeat"]
        with self.assertRaises(ValueError):
            run(m,r)
        for field,value in (("slot",7),("logp",[-1.,float("nan")]),("adapter",False)):
            m,r = fixture()
            r["hf_on_repeat"][0][field] = value
            with self.assertRaises(ValueError):
                run(m,r)
        m,r = fixture()
        with self.assertRaises(ValueError):
            s.audit(m,r,manifest_sha256="0"*64)


if __name__=="__main__":
    unittest.main()
