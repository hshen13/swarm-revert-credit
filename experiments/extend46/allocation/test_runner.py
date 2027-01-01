"""Independent CPU tests of visible text, paired interventions, and evidence integrity."""
from collections import Counter,defaultdict
from itertools import product
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import task as t
import relay46 as relay
import runner as run


def interpret(role, text):
    """Solve from the exact user-visible strings without reading Query.rule or a World."""
    if role=="router":
        out, = re.findall(r"Ticket ([LR]): current",text)
        return out
    if role=="clerk":
        signal = re.search("Received tickets: (.*)",text)[1].split(", ")
        matches = [letter for letter,s,a in re.findall(r"Row ([MN]): ticket ([LR]) or (\w+)",text)
                   if all(e in (s,a) for e in signal)]
        out, = matches
        return out
    observed = dict(re.findall(r"([AB]) values: (\(.+?\))",text))
    options = re.findall(r"([WXYZ]): A = (\(.+?\)) \| B = (\(.+?\))",text)
    assert len(options)==4
    return next(letter for letter,a,b in options if observed.get("A",a)==a and observed.get("B",b)==b)


class RelayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worlds = tuple(w for b in t.generate()["held"] for w in b)
        cls.one = cls.worlds[:16]
        cls.pred = {}
        cls.prompts = []
        for stage in relay.upstream(cls.worlds).values():
            cls.prompts.extend(stage.values())
            for k,q in stage.items():
                cls.pred[k] = interpret(q.role,q.text)
        stage = relay.downstream(cls.worlds,cls.pred)
        cls.prompts.extend(stage.values())
        for k,q in stage.items():
            cls.pred[k] = interpret(q.role,q.text)

    def test_prompts(self):
        self.assertEqual(Counter(q.role for q in self.prompts),
                         {"router":64,"clerk":384,"answerer":2064})
        for q in self.prompts:
            self.assertEqual(self.pred[q.key],q.rule)
            self.assertNotRegex(q.text,r"(?i)\b(id|held|dev|world|stock_id|answer|ewr|sole|alternate)\b")
            self.assertNotIn(q.key,q.text)
            if q.role=="router":
                self.assertNotIn("values",q.text)
                self.assertNotIn("Row",q.text)
            if q.role=="clerk":
                self.assertNotIn("current",q.text)
                self.assertNotIn("other",q.text)
            if q.role=="answerer":
                self.assertNotIn("current",q.text)
                self.assertNotIn("Row",q.text)
        with patch.dict("sys.modules",{"swarm.engine":SimpleNamespace(Request=SimpleNamespace)}):
            for q in self.prompts:
                req = run.request(q)
                self.assertEqual(req.text,q.text)
                self.assertEqual(req.system,relay.SYSTEM)
                self.assertEqual((req.problem,req.episode,req.seed),("relay","relay",20261126))
                self.assertEqual((req.adapter,req.thinking,req.temperature),(False,False,0.0))

    def test_visible_support(self):
        """Exhaust every conditioning class without relying on the runner's strata check."""
        groups = defaultdict(Counter)
        for w in self.worlds:
            a,b = (w.ledgers[s][w.route[s]] for s in (0,1))
            q = relay.values_only(w,a,b)
            correct = interpret(q.role,q.text)
            empty = relay.values_only(w,None,None).text
            only_a = relay.values_only(w,a,None).text
            only_b = relay.values_only(w,None,b).text
            for key in (("empty",empty),("slots",empty,w.route),("tables",empty,w.ledgers),
                        ("A",only_a),("B",only_b),("both",q.text)):
                groups[key][correct] += 1
            for side in (0,1):
                for mode in relay.SOURCES:
                    views = relay.pair(w,side,mode,self.pred)
                    groups[(mode,side,relay.readout(w,views["rerun"]).text)][correct] += 1
        for key,counts in groups.items():
            expected = {"empty":4,"slots":4,"tables":4,"A":2,"B":2,"both":1,"sole":2,"alternate":1}
            self.assertEqual(len(counts),expected[key[0]])
            self.assertEqual(len(set(counts.values())),1)

    def test_control_outcomes(self):
        score = relay.summarize(self.worlds,self.pred)["role_and_edit_scores"]
        controls = score["controls"]["mean"]
        for side in "AB":
            self.assertEqual(controls["router_"+side],1)
            for mode in ("both","primary","backup"):
                self.assertEqual(controls["clerk_"+side+"_"+mode],1)
        for channel in ("report_","ticket_"):
            for name,expected in zip(("both","empty","A_only","B_only","wrong_A","wrong_B","wrong_both"),
                                     (1,.25,.5,.5,0,0,0),strict=True):
                self.assertEqual(controls[channel+name],expected)
        for mode,card,any_ in (("sole",.5,0),("alternate",0,.5)):
            self.assertEqual(score[mode]["n"],512)
            x = score[mode]["mean"]
            self.assertEqual((x["ewr_mse"],x["card_mse"],x["any_mse"]),(0,card,any_))

    def test_rerun_real_change(self):
        # Replace only the clerk policy on backup-only views by an always-wrong clerk.
        pred = dict(self.pred)
        for q in self.prompts:
            if q.role=="clerk" and re.search(r"Received tickets: (Red|Blue)\n",q.text):
                pred[q.key] = "N" if pred[q.key]=="M" else "M"
        bank = relay.downstream(self.one,pred)
        pred.update({k:interpret(q.role,q.text) for k,q in bank.items()})
        for w,side in product(self.one,(0,1)):
            alt = relay.one_pair(w,side,"alternate",pred)
            self.assertEqual((alt["full"],alt["rerun"],alt["child_changed"]),(1,0,1))
            self.assertEqual((alt["ewr_mse"],alt["card_mse"]),(1,1))
            self.assertEqual(relay.one_pair(w,side,"sole",pred)["ewr_mse"],0)

    def test_malformed(self):
        for role in relay.ROLES:
            p = dict(self.pred)
            p.update({q.key:q.rule+"." for q in self.prompts if q.role==role})
            for k,q in relay.downstream(self.one,p).items():
                p.setdefault(k,"" if role=="answerer" else interpret(q.role,q.text))
            results = relay.summarize(self.one,p)["role_and_edit_scores"]
            for arm in relay.SOURCES:
                self.assertEqual(results[arm]["n"],32)
                if role=="answerer":
                    self.assertEqual(results[arm]["sum"]["bad_full"],32)
                    self.assertEqual(results[arm]["sum"]["full"],0)
                else:
                    self.assertEqual(results[arm]["sum"]["child_present"],0)
                    self.assertLessEqual(results[arm]["mean"]["full"],.25)

    def test_cpu_flow(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            d = Path(tmp)/"out"
            run.main(["prepare",str(d),"--split","dev","--clerk","rule",
                      "--router","rule","--answerer","rule"])
            for op in ("check","gpu","gpu"):
                run.main([op,str(d)])
            with self.assertRaises(FileNotFoundError):
                run.main(["score",str(d)])
            for op in ("seal","score","score"):
                run.main([op,str(d)])
            score = run.read(d/"summary.json")
            self.assertIsNone(score["base"])
            self.assertEqual(score["split"],"dev")
            self.assertEqual(len(score["block_sums"]),16)
            with self.assertRaises(ValueError):
                run.main(["gpu",str(d)])
            (d/"generated.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                run.main(["score",str(d)])
            (d/"views.json").write_bytes(b"[]")
            with self.assertRaises(ValueError):
                run.main(["check",str(d)])


if __name__=="__main__":
    unittest.main()

