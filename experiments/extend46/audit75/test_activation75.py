"""Pure in-memory fail-closed tests. No trial, log or authorization is created."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import activation75 as a
if (a.h((a.D/"test_pilot.py").read_bytes()) != "a89d5d6ae427367a83df247785c93bf4b06c63123fd0b44014539cc36ab9be6c"
        or a.h((a.D/"test_verify.py").read_bytes()) != "2fc123b75f5994228537d5e808f4151fc6e5de4b8e2a5dbfe00eba5ccb78e6d6"):
    raise ValueError("unexpected test source")
from test_pilot import make
p = a.p


def reseal(files, **override):
    data = {name:a.h(raw) for name,raw in sorted(files.items()) if name != "seal.json"}
    logs = {name:a.h(b"synthetic") for name in sorted(("hf.log","hf_repeat.log","serve.log","ticket.log"))}
    s = dict(status="pass",exit=0,files=data,log_hashes=logs)
    files["seal.json"] = a._wire(s | override)
    return a.h(files["seal.json"])


@contextmanager
def mock_trial(signal=.01):
    # The old fixture uses S-s1. Never copy its records to a production trial.
    m, profile, records = make(signal)
    anchor = dict(synthetic=True, run=profile["run"])
    with patch.object(p.verify, "MANIFEST", p.digest(m)), \
         patch.object(a, "_references", return_value=(m,profile,anchor)):
        docs = {k+".json":obj for k,obj in records.items()}
        docs["start.json"] = anchor
        for j,stage in enumerate(p.STAGES):
            docs[stage+".begin.json"] = dict(pid=1+j,start_ns=10*j+1,stage=stage)
            docs[stage+".end.json"] = dict(pid=1+j,end_ns=10*j+5,stage=stage)
            docs[stage+".exit.json"] = dict(status=0,stage=stage)
        docs["result.json"] = p.validate(m,profile,records)
        yield docs


def encode(docs):
    return {k:a._wire(x) for k,x in docs.items()}


class LocalChecks(unittest.TestCase):
    def test_public_path_reads_seal_first_and_rejects_fixture(self):
        with mock_trial() as docs:
            files = encode(docs)
            pin = reseal(files)
        # No files are written. Keep the actual production references and
        # replace only the trial directory listing and its file reads.
        base = Path(__file__).resolve().parent
        reads = []
        original = a._read
        def mirror(path, cap=None):
            if path.parent != base:
                return original(path, cap)
            reads.append(path.name)
            return files[path.name]
        with patch.object(Path,"iterdir",side_effect=lambda:iter(base/name for name in files)), \
             patch.object(a,"_read",side_effect=mirror):
            with self.assertRaisesRegex(ValueError,"review pin"):
                a.audit(base,reviewed_seal_sha256="0"*64)
            self.assertEqual(reads,["seal.json"])
            reads.clear()
            with self.assertRaisesRegex(ValueError,"start anchor"):
                a.audit(base,reviewed_seal_sha256=pin)
            self.assertCountEqual(reads,files.keys())

    def test_local_reference_is_not_fixture(self):
        m, profile, anchor = a._references()
        self.assertEqual(len(m),64)
        self.assertEqual((profile["run"],profile["model"],profile["dataset"]),("RD-s1","qwen","wiki"))
        self.assertEqual(a._wire(anchor),a._wire(json.loads(a._TRUST["relay58/prepared.json"])["anchor"]))
        with mock_trial() as docs:
            files = encode(docs)
            pin = reseal(files)
            with patch.object(p,"validate",wraps=p.validate) as fn:
                self.assertEqual(a._replay(files,pin),docs["result.json"]["records_sha256"])
                fn.assert_called_once()
        # After fixture teardown even this internally consistent record must fail.
        with self.assertRaisesRegex(ValueError, "start anchor"):
            a._replay(files,pin)
        files["start.json"] = a._wire(anchor)
        with self.assertRaisesRegex(ValueError, "preflight mismatch"):
            a._replay(files,reseal(files))

    def test_preflight_and_code_pins(self):
        for key in ("relay58/prepared.json","relay54/preflight-qwen.json","relay55/qwen.json",
                    "fit50/verified/wiki/RD-s1.json","relay58/pilot.py"):
            def corrupted(path, original=a._read):
                return original(path) + (b" " if path.as_posix().endswith(key) else b"")
            with self.subTest(key), patch.object(a,"_read",side_effect=corrupted), \
                 self.assertRaisesRegex(ValueError,"input drift"):
                a._references()

    def test_inventory_detached_pin_and_canonical_json(self):
        with mock_trial() as docs:
            files = encode(docs)
            pin = reseal(files)
            self.assertEqual(len(files),25)
            for bad in (None, "", "0"*64):
                with self.assertRaisesRegex(ValueError,"review pin"):
                    a._replay(files,bad)
            changed = dict(files,**{"serve.exit.json":b"{}\n"})
            with self.assertRaisesRegex(ValueError,"changed record"):
                a._replay(changed,pin)
            for change in ({"x.json":b"{}"}, {"hf.json":files["hf.json"]+b"\n"},
                           {"serve.exit.json":b'{"status":0,"status":0,"stage":"serve"}\n'}):
                changed = files | change
                with self.assertRaises(ValueError):
                    a._replay(changed,reseal(changed))
            del files["inverse_repeat.json"]
            with self.assertRaises(ValueError):
                a._replay(files,reseal(files))

    def test_reject_unreviewable_or_failed(self):
        with mock_trial() as docs:
            files = encode(docs)
            for status in ("fail","execution_error","inconclusive",True):
                with self.assertRaises(ValueError):
                    a._replay(files,reseal(files,status=status))
            for code in (1,124,False,0.0):
                with self.assertRaises(ValueError):
                    a._replay(files,reseal(files,exit=code))
            logs = json.loads(files["seal.json"])["log_hashes"]
            for name in logs:
                missing = {k:v for k,v in logs.items() if k != name}
                for change in (missing,logs | {name:"?"},logs | {"extra.log":a.h(b"")}):
                    with self.assertRaisesRegex(ValueError,"log commitments"):
                        a._replay(files,reseal(files,log_hashes=change))

    def test_independent_ordered_stages(self):
        with mock_trial() as docs:
            for edits in ({"hf_repeat.begin.json":{"pid":1},"hf_repeat.end.json":{"pid":1}},
                          {"hf.end.json":{"pid":True}}, {"hf.begin.json":{"start_ns":True}},
                          {"hf.end.json":{"end_ns":11}}, {"serve.begin.json":{"start_ns":8}},
                          {"serve.exit.json":{"status":False}}, {"hf_repeat.exit.json":{"status":9}},
                          {"hf_repeat.begin.json":{"stage":"hf"}},{"serve.end.json":{"end_ns":21}}):
                files = encode(docs | {name:docs[name] | change for name,change in edits.items()})
                with self.subTest(edits),self.assertRaises(ValueError):
                    a._replay(files,reseal(files))

    def test_wrong_identity_or_routing_and_reordered_rows(self):
        with mock_trial() as docs:
            for change in (lambda x:x["identity.json"].update(scripted=True),
                           lambda x:x["identity.json"].update(model="mini"),
                           lambda x:x["hf_repeat.json"].update(receipt_sha256="f"*64),
                           lambda x:x["hf.json"].update(runs=dict(reversed(list(x["hf.json"]["runs"].items())))),
                           lambda x:x["off.json"]["rows"].reverse(),
                           lambda x:x["mix.json"]["rows"][0].update(adapter=False),
                           lambda x:x["on.json"]["budget"].update(decoded=0),
                           lambda x:x["result.json"].update(passed=1),
                           lambda x:x["result.json"]["reports"]["hf"].update(status="fail")):
                candidate = deepcopy(docs)
                change(candidate)
                files = encode(candidate)
                with self.assertRaises(ValueError):
                    a._replay(files,reseal(files))

    def test_forged_pass_on_weak_or_missed_activation(self):
        for signal in (0,.01):
            with mock_trial(signal) as docs:
                m,profile,_ = a._references()
                if signal:
                    # Same role-balanced failure as test_pilot. The aggregate
                    # HF gates alone would miss this, so check the supplement.
                    for label in p.verify.SERVE:
                        for role in ("source","other","answerer"):
                            rows = [r for r in docs[label+".json"]["rows"] if r["role"] == role]
                            for r in rows[::4]:
                                r["logp"] = [-1.]*len(r["logp"])
                result = p.validate(m,profile,{k:docs[k+".json"] for k in p.LABELS})
                self.assertEqual(result["status"],"fail" if signal else "inconclusive")
                if signal:
                    self.assertTrue(all(result["reports"][name]["passed"] for name in ("hf","hf_repeat")))
                    self.assertEqual(result["reports"]["supplement"]["groups"]["all"]["failed_requests"],16)
                docs["result.json"] = result | dict(status="pass",passed=True)
                files = encode(docs)
                with self.assertRaisesRegex(ValueError,"numerical gate"):
                    a._replay(files,reseal(files))


if __name__ == "__main__":
    unittest.main()
