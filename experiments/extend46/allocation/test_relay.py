"""Mechanism and integrity tests. No calls to a learned policy or external data."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import task as t
import audit
import legacy_dev as dev


class Relay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = t.generate()
        cls.report = audit.audit()

    def test_splits_and_bounds(self):
        held = self.splits["held"]
        self.assertEqual([len(self.splits[s]) for s in t.SPLITS], [32,16,16])
        self.assertEqual(len({tuple(sorted(b[0].stock)) for d in self.splits.values() for b in d}),64)
        for block in held:
            self.assertEqual(len(set(block)),16)
            self.assertEqual(len({t.gold(w) for w in block}),4)
            self.assertTrue(all(9<=sum(w.stock)<=16 for w in block))
        for detail in self.report["splits"].values():
            self.assertEqual(len(detail["ceiling"]),16)
            self.assertEqual(detail["ceiling"]["stock_only"]["ceiling"],.25)
            for key,stat in detail["ceiling"].items():
                n = key.count("+")
                if n==2:
                    self.assertEqual(stat["ceiling"],.5)
                elif n==3:
                    self.assertEqual(stat["ceiling"],1.)

    def test_role_visibility(self):
        block=self.splits["held"][0]
        for side in (0,1):
            private = [t.private_inputs(w,side) for w in block]
            for obs in private:
                self.assertEqual(set(obs), {"router","ledger"})
                self.assertEqual(set(obs["router"]),{"side","requested","records"})
                self.assertEqual(set(obs["ledger"]),{"side","values"})
            for key in ("router","ledger"):
                # Each stand-alone role transcript is compatible with all four optimal splits.
                distinct={json.dumps(v[key],sort_keys=True) for v in private}
                self.assertEqual(len(distinct),2)
                for signal in distinct:
                    idx=[i for i,v in enumerate(private) if json.dumps(v[key],sort_keys=True)==signal]
                    self.assertEqual(len({t.gold(block[i]) for i in idx}),4)

    def test_mechanism(self):
        w=next(q for q in self.splits["held"][0] if q.route==(1,1))
        for mode in t.MODES:
            proposals=t.attempts_for(w,mode)
            board=t.rerun(proposals,w.ledgers)
            rerun=t.rerun(proposals,w.ledgers,"A-main")
            erased=t.edit(board,"A-main","ewr")
            card=t.edit(board,"A-main","card")
            self.assertEqual(card[1],board[1])
            self.assertEqual(board[1][-1],rerun[1][-1])
            if mode=="sole":
                self.assertEqual(rerun,erased)
                self.assertEqual(len(erased[1]),1)
            elif mode=="alternate":
                self.assertEqual(len(erased[1]),2)
                self.assertEqual(erased[1][0].valuation,rerun[1][0].valuation)
                self.assertEqual(len(t.edit(board,"A-main","any")[1]),1)
            elif mode=="duplicate":
                self.assertEqual(len(board[0]),2)
                self.assertEqual(rerun[0][0].author,"A-other")
                self.assertEqual(len(erased[1]),1)
                self.assertEqual(len(rerun[1]),2)
            elif mode=="adaptive":
                self.assertEqual(len(erased[1]),2)
                self.assertNotEqual(erased[1][0].valuation,rerun[1][0].valuation)

    def test_non_circular_credit(self):
        modes=self.report["splits"]["held"]["modes"]
        self.assertEqual(modes["sole"]["interventions"],512)
        # A missing report sometimes leaves the true optimum unchanged.
        self.assertTrue(0<modes["sole"]["rerun_nonzero"]<512)
        self.assertEqual(modes["sole"]["estimates"]["ewr"]["mse"],0.)
        self.assertGreater(modes["sole"]["estimates"]["card"]["mse"],0.)
        self.assertEqual(modes["alternate"]["estimates"]["ewr"]["mse"],0.)
        self.assertGreater(modes["alternate"]["estimates"]["any"]["mse"],0.)
        self.assertGreater(modes["duplicate"]["estimates"]["ewr"]["mse"],0.)
        self.assertEqual(modes["duplicate"]["estimates"]["card"]["mse"],0.)
        self.assertEqual(modes["adaptive"]["estimates"]["ewr"]["mse"],.5)
        for side in t.SIDES:
            static=modes["sole"]["proxy_gradient"][side]
            dynamic=modes["adaptive"]["proxy_gradient"][side]
            self.assertEqual(static["card"]["mean"],0.)
            for method in ("ewr","team_return","rerun"):
                self.assertEqual(static[method]["mean"],.125)
            self.assertEqual(dynamic["ewr"]["mean"],0.)
            self.assertEqual(dynamic["rerun"]["mean"],.125)

    def test_role_files(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/"test"
            t.materialize(output)
            manifest=json.loads((output/"manifest.json").read_bytes())
            self.assertEqual(len(manifest),18)
            for key,ref in manifest.items():
                self.assertEqual(ref,sha256((output/(key+".jsonl")).read_bytes()).hexdigest())
            for split in t.SPLITS:
                data=lambda role:[json.loads(x) for x in (output/split/(role+".jsonl")).read_bytes().splitlines()]
                public=data("stock")
                answers=data("sealed")
                views=[[data(side+"_router"),data(side+"_ledger")] for side in t.SIDES]
                for i,row in enumerate(public):
                    self.assertEqual(set(row),{"stock"})
                    values=[]
                    for routers,ledgers in views:
                        slot,= [r["slot"] for r in routers[i]["records"] if r["order"]==routers[i]["requested"]]
                        values.append(ledgers[i]["values"][slot])
                    self.assertEqual(values,answers[i]["values"])
                    self.assertEqual(t.solve(tuple(row["stock"]),*map(tuple,values)),(tuple(answers[i]["answer"]),1))
            with self.assertRaises(FileExistsError):
                t.materialize(output)

    def test_dev(self):
        info=dev.check_dev()
        self.assertEqual((info["cases"],info["max_hits_from_stock"]),(32,4))
        self.assertEqual(info["total_candidate_strings"],1192)
        for c,a,b,x in dev.calibration():
            self.assertEqual(sum(c),8)
            for v in a,b:
                self.assertEqual(sum(k*j for k,j in zip(c,v)),10)
            self.assertEqual(audit.reference(c,a,b),(x,1))
            scores={dev.completion(q):-1. for q in t.feasible(c)}
            self.assertEqual(dev.select(c,scores),(0,0,0))
            scores[dev.completion(x)]=float("nan")
            with self.assertRaises(ValueError):
                dev.select(c,scores)
            del scores[dev.completion(x)]
            with self.assertRaises(ValueError):
                dev.select(c,scores)


if __name__=="__main__":
    unittest.main()
