"""Only synthetic A13 inputs and simulated accounting. No GPU timing."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent/"answer56")]
import budget
import paired
from test_live import Live, STOPS, Tokenizer, ROOT, frozen, examples, Scripted


def run(protocol, mode="reader", silent=False, common=False):
    api = frozen(ROOT)
    item = examples(api)[1][2].policy_input()
    view = dict(id=item.id, question=item.question, evidence=list(item.evidence))
    plan = [dict(question=0,seed=1,rollout=0,wave=w,reader=r,draw=0,cluster=0)
            for w in range(1,paired.END[protocol]) for r in range(16)]
    read_wave = 5 if common else paired.END[protocol]
    pin = paired.digest(dict(schema=1,mode=mode,protocol=protocol,caps=[32,16],stops=STOPS,
                             plan=paired.digest(plan),view=paired.digest(view),read_wave=read_wave))
    engine = Live(mode,predict=(lambda q: "NONE") if silent else Scripted().predict)
    # Test-local forced readout only. The plan was constructed with the
    # original reader count and live._fixed still issues wave-4 answers.
    with patch.dict(paired.END,{protocol: read_wave}):
        rows, blob = paired.block(api,Tokenizer(),STOPS,mode,(32,16),view,plan,protocol,
                                  commitment=pin,engine=engine)
    if common:
        blob["meta"]["policy_pin"] = paired.digest(["synthetic-policy",mode])
    return plan, rows, blob


class Tests(unittest.TestCase):
    def test_bounds(self):
        upper = budget.upper
        self.assertEqual(upper("natural",[0]*4)["calls"],136)
        self.assertEqual(upper("fixed",[0]*3)["calls"],100)
        for protocol,counts in (("natural",[109,77,43,9]),("fixed",[73,41,9])):
            # At source wave 3 in natural, two remaining answer waves:
            # 2*16 reader + 2*2 native + 2 probes + 5 static.
            base = upper(protocol,[0]*len(counts))["calls"]
            for i,c in enumerate(counts):
                places = [int(i==j) for j in range(len(counts))]
                self.assertEqual(upper(protocol,places)["calls"],base+c)
                self.assertEqual(upper(protocol,places,(64,32))["completion_tokens"],
                                 2*upper(protocol,places)["completion_tokens"])
        for args in (("natural",[16]*3),("fixed",[17]*3),("fixed",[True]*3)):
            with self.assertRaises(ValueError):
                upper(*args)

    def test_archives(self):
        for protocol in paired.END:
            for silent in (False,True):
                plan, rows, blob = run(protocol,"base" if silent else "reader",silent)
                report = budget.audit(plan,rows,blob,seal=paired.digest(blob))
                obs = report["observed"]
                self.assertEqual(obs["calls"],blob["calls"]["stats"]["calls"])
                self.assertEqual(obs["groups"],len(blob["calls"]["groups"]))
                self.assertEqual(obs["completion_tokens"],sum(len(c["completion_ids"])
                                 for g in blob["calls"]["groups"] for c in g))
                if silent:
                    self.assertEqual(obs["calls"],36)
                    self.assertEqual(report["static_charged"],0)
                else:
                    self.assertGreater(report["static_reused"],0)
                    self.assertEqual(report["static_charged"]+report["static_reused"],
                                     5*sum(report["posted"]))

    def test_pinned_common_readout(self):
        for protocol in paired.END:
            plan,rows,b = run(protocol,common=True)
            bill = budget.audit(plan,rows,b,seal=paired.digest(b))
            self.assertTrue(bill["static_charged"])
            for off in b["proof"]["offsets"]:
                call, = b["calls"]["groups"][off["end"]-1]
                if "read:" in off["branch"]:
                    self.assertEqual(call["action"],"wave:5:answerer")
                elif protocol=="fixed":
                    self.assertEqual(call["action"],"wave:4:answerer")

    def test_exact_metadata(self):
        for common in (False,True):
            plan,rows,b = run("fixed",common=common)
            old = paired.digest(b)
            for delta in (dict(schema=True), dict(schema=2), dict(secret=1),
                          dict(read_wave=4 if common else 5),
                          dict(read_wave=5.0 if common else 4.0),
                          *(dict(policy_pin=pin) for pin in (None,True,"a"*63,"a"*65,"A"*64,"g"*64))):
                bad = dict(b,meta=dict(b["meta"],**delta))
                with self.assertRaises(ValueError):
                    budget.audit(plan,rows,bad,seal=paired.digest(bad))
            changed = dict(b,meta=dict(b["meta"],policy_pin="1"*64))
            with self.assertRaises(ValueError):
                budget.audit(plan,rows,changed,seal=old)
            if common:
                del changed["meta"]["policy_pin"]
            with self.assertRaises(ValueError):
                budget.audit(plan,rows,changed,seal=paired.digest(changed))

    def test_reject_probe_native_substitution(self):
        plan,rows,source = run("fixed",common=True)
        for fault in ("seed","native_as_probe","probe_as_native","request"):
            b = deepcopy(source)
            arc = b["calls"]
            offsets = b["proof"]["offsets"]
            native, = arc["groups"][offsets[0]["end"]-1]
            probe, = arc["groups"][offsets[2]["end"]-1]
            if fault=="seed":
                probe["seed"] = native["seed"]
            elif fault=="native_as_probe":
                probe.update(action=native["action"],seed=native["seed"])
            elif fault=="probe_as_native":
                native.update(action=probe["action"],seed=probe["seed"])
            else:
                # Preserve per-call ID consistency. A native request must
                # still be rejected if disguised as a separately billed probe.
                native["request"] = probe["request"]
                native["request_id"] = paired.digest([arc["mode"],native["group"],0,native["request"]])
            arc["sha256"] = paired.digest({k:v for k,v in arc.items() if k!="sha256"})
            with self.assertRaises(ValueError):
                budget.audit(plan,rows,b,seal=paired.digest(b))

    def test_invalid(self):
        plan, rows, blob = run("natural")
        for fault in ("offset","probe","stats","tokens","prefix"):
            b = deepcopy(blob)
            arc = b["calls"]
            offsets = b["proof"]["offsets"]
            if fault=="offset":
                offsets[1]["start"] -= 1
            elif fault=="probe":
                row = next(z for z in b["proof"]["rows"] if "RD" in z["probes"])
                row["probes"]["RD"]["request_id"] = "invalid"
            elif fault=="stats":
                arc["stats"]["calls"] += 1
            elif fault=="tokens":
                arc["groups"][0][0]["completion_tokens"] += 1
            else:
                arc["groups"][offsets[4]["start"]][0]["action"] = "wave:1:reader:0"
            arc["sha256"] = paired.digest({k:v for k,v in arc.items() if k!="sha256"})
            with self.assertRaises(ValueError):
                budget.audit(plan,rows,b,seal=paired.digest(b))


if __name__=="__main__":
    unittest.main()
