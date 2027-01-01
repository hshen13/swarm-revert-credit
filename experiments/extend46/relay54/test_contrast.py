"""Synthetic CPU checks. Inputs, policy outputs and grading keys remain in memory."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

if __package__:
    from .contrast import contrast,extract,ARMS,BRANCHES,sc
else:
    from contrast import contrast,extract,ARMS,BRANCHES,sc

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    from relay52.test_score import assigned,script,sha
    from relay53.test_score53 import fixed_fixture
finally:
    sys.path.pop(0)


def design():
    keys = [assigned("exclusive",0,r) for r in (False,True,False)]
    # Two presentations of one question, one more question in the same
    # vocabulary, then a third question in a different family.
    keys[2]["p"] = [0,2,1]
    keys.append(assigned("exclusive",1,False))
    for kind in sc.KINDS[1:]:
        keys.append(assigned(kind,0,False))
    for i,key in enumerate(keys):
        key["id"] = sha(["presentation",i])[:24]
    return keys


def behavior(i,arm,seed):
    if i<4:
        if seed==2:
            return "default" if arm in ("S","R0") else "bad"
        if i<2:
            return "bad" if arm=="F-CS" else "default"
        if i==2:
            return "bad" if arm in ("S","R0") else "default"
        return "bad" if arm=="RD" else "default" if arm=="R0" else "early"
    if i==4 and arm=="S":
        return "rerun_change"
    if i==7 and arm=="F-CS":
        return "early"
    return "default"


def runs_for(keys,protocol):
    runs = {a:{} for a in ARMS}
    for a in ARMS:
        for s in (1,2):
            rows = {b:[] for b in BRANCHES}
            for i,k in enumerate(keys):
                for branch in BRANCHES:
                    source = None if branch=="factual" else rows["factual"][i]
                    rows[branch].append(script(k,branch,source,behavior(i,a,s)))
            runs[a][s] = fixed_fixture(rows) if protocol==sc.FIXED else rows
    return runs


class ContrastTest(unittest.TestCase):
    def test_exact_pairing(self):
        for protocol in (sc.NATURAL,sc.FIXED):
            keys = design()
            runs = runs_for(keys,protocol)
            before = sha([runs,keys])
            result = contrast(runs,keys,protocol=protocol)
            self.assertEqual(sha([runs,keys]),before)
            agg = json.dumps(result,allow_nan=False)
            for k in keys:
                self.assertNotIn(k["id"],agg)
                self.assertNotIn(k["answer"],agg)
            self.assertEqual(set(result["groups"]),set(sc.KINDS))
            self.assertEqual((result["n_assignments"],result["n_questions"],result["n_families"]),(8,3,2))
            g = result["groups"]["exclusive"]
            self.assertEqual([u["n_assignments"] for u in g["questions"]],[2,1,1])
            self.assertEqual([u["n_questions"] for u in g["families"]],[2,1])
            metric = "sham_minus_drop_both.terminal_correct"
            self.assertEqual(g["by_seed"]["1"]["D0"][metric],0)
            self.assertEqual(g["by_seed"]["2"]["D0"][metric],1)
            self.assertEqual(g["mean"]["D0"][metric],.5)
            self.assertEqual(g["mean"]["D1"][metric],-.5)
            self.assertEqual(g["mean"]["interaction"][metric],-1)
            j = result["columns"].index(metric)
            self.assertEqual([x["by_seed"]["1"]["D0"][j] for x in g["questions"]],[1,-1,0])
            self.assertEqual(g["families"][0]["by_seed"]["1"]["D1"][j],.5)
            for condition in result["groups"].values():
                for endpoint in result["columns"]:
                    y = condition["mean"]
                    self.assertAlmostEqual(y["D0"][endpoint],y["S"][endpoint]-y["F-CS"][endpoint])
                    self.assertAlmostEqual(y["D1"][endpoint],y["RD"][endpoint]-y["R0"][endpoint])
                    self.assertAlmostEqual(y["interaction"][endpoint],y["D1"][endpoint]-y["D0"][endpoint])
            repeat = result["groups"]["same_title"]["mean"]["S"]
            self.assertEqual(repeat["factual_vs_rerun.em_disagree"],1)
            self.assertEqual(repeat["factual_vs_rerun.any_matching_request_reply_changed"],1)
            self.assertEqual(repeat["factual_vs_sham.em_disagree"],0)
            # A larger gap can result entirely from poorer answers after a cut.
            artifact = result["groups"]["unrelated"]["mean"]["D0"]
            self.assertEqual(artifact["factual.em"],0)
            self.assertEqual(artifact["drop_both.em"],-1)
            self.assertEqual(artifact["factual_minus_drop_both.em"],1)

    def test_streaming(self):
        keys = design()
        runs = runs_for(keys,sc.NATURAL)
        packed = {a:{} for a in ARMS}
        for arm,records in runs.items():
            for seed,rows in records.items():
                packed[arm][seed] = []
                for sl in (slice(0,3),slice(3,None)):
                    batch = {b:w[sl] for b,w in rows.items()}
                    packed[arm][seed].extend(extract(batch,keys[sl],protocol=sc.NATURAL))
        self.assertEqual(contrast(packed,keys,protocol=sc.NATURAL),contrast(runs,keys,protocol=sc.NATURAL))
        supplied = contrast(packed,keys,protocol=sc.NATURAL,question_ids=[1,1,2,3,1,1,1,1],
                            family_ids=["a","a","a","b","a","a","a","a"])
        self.assertEqual(supplied["n_families"],2)
        self.assertEqual(supplied["n_questions"],3)

    def test_reject_incomplete_or_unpaired(self):
        keys = design()
        runs = runs_for(keys,sc.NATURAL)
        packed = {a:{s:extract(rows,keys,protocol=sc.NATURAL) for s,rows in v.items()}
                  for a,v in runs.items()}
        for error in ("seed","arm","order","initial","protocol","frozen","assignment","family","action","length"):
            trial = deepcopy(packed)
            data = deepcopy(keys)
            args = dict(protocol=sc.NATURAL)
            if error=="seed": del trial["R0"][2]
            if error=="arm": del trial["S"]
            if error=="order": trial["R0"][1].reverse()
            if error=="initial": trial["S"][1][0].initial = ()
            if error=="protocol": trial["RD"][1][0].protocol=sc.FIXED
            if error=="frozen": data[-1]["kind"]="exclusive"
            if error=="assignment": data[0]["id"]=data[1]["id"]
            if error=="family": args.update(question_ids=[0]*len(keys),family_ids=list(range(len(keys))))
            if error=="action": trial["R0"][2][0].calls["wave:1:reader:0"]=(999,99,False)
            if error=="length": trial["RD"][2].pop()
            with self.subTest(error),self.assertRaises(ValueError):
                contrast(trial,data,**args)


if __name__=="__main__":
    unittest.main()
