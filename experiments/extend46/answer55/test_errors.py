"""In-memory scoring examples. No datasets, model calls, candidate text or exports."""
import json
import unittest

if __package__:
    from .errors import BRANCHES,RULES,DRAW,digest,summarize
else:
    from errors import BRANCHES,RULES,DRAW,digest,summarize


def example():
    """Synthetic example, including two structural non-events.

    Replace the mock commitments with a previously pinned plan and verified
    archive from an isolated run. The annotations are attached only after sealing.
    """
    plan = [dict(question=q,cluster=q//2,seed=1,rollout=0,wave=1,reader=5,draw=d)
            for q in range(3) for d in range(2)]
    seal = dict(plan_sha256=digest(plan),archive_sha256=digest(["mock predictions",0]),
                n_rows=len(plan),protocol="fixed",complete=True)
    # The first assigned reader posts in its factual trajectory. Each outcome
    # below is a final EM score after the corresponding readout.
    scores = []
    for row in plan:
        q,d = row["question"],row["draw"]
        values = dict(factual=1,repeat=d,sham=d,actual=d,Card=1,EWR=0,Repair=0,R0=1,RD=d)
        if q:
            values = dict(factual=0,repeat=0)
        scores.append(dict({k:row[k] for k in DRAW},archive_sha256=seal["archive_sha256"],
                           protocol="fixed",status=("posted","unposted","uncalled")[q],
                           structure="exclusive" if q==0 else "no_root",
                           scores={k:{"em":v} for k,v in values.items()}))
    tags = [dict(question=q,seed=1,rollout=0,archive_sha256=seal["archive_sha256"],group=g)
            for q,g in enumerate(("no_alias","alias_present","binary"))]
    return plan,scores,dict(seal=seal,metric="em",strata=tags)


def from_rows(cases):
    # Every tuple gives question, seed, rollout, root, and the Card estimate.
    plan = [dict(question=q,cluster=0,seed=s,rollout=r,wave=1,reader=i,draw=0)
            for q,s,r,i,_ in cases]
    seal = dict(plan_sha256=digest(plan),archive_sha256=digest(["mock predictions",1]),
                n_rows=len(plan),protocol="natural",complete=True)
    scores = []
    for p,case in zip(plan,cases):
        values = {k:{"em":1} for k in BRANCHES}
        values["Card"]["em"] = 1-case[-1]
        scores.append(dict({k:p[k] for k in DRAW},archive_sha256=seal["archive_sha256"],
                           protocol="natural",status="posted",structure="other",scores=values))
    return plan,scores,dict(seal=seal,metric="em")


class ErrorTest(unittest.TestCase):
    def test_noise_estimands_and_coverage(self):
        plan,scores,options = example()
        before = digest([plan,scores,options])
        out = summarize(plan,scores,**options)
        self.assertEqual(before,digest([plan,scores,options]))
        serialized = json.dumps(out,allow_nan=False)
        self.assertNotIn(options["seal"]["archive_sha256"],serialized)
        overall = out["all"]
        self.assertEqual(overall["assigned"]["questions"],3)
        self.assertEqual(overall["applicable"]["questions"],1)
        self.assertEqual(overall["assigned"]["draw_rows"],6)
        self.assertEqual(overall["all_assigned"]["posted"],1/3)
        self.assertEqual(overall["all_assigned"]["level.factual"],1/3)
        self.assertEqual(overall["all_assigned"]["factual_minus_repeat.disagree"],1/6)
        self.assertIsNone(out["structures"]["no_root"]["posted_only"])
        self.assertEqual(out["structures"]["no_root"]["assigned"]["questions"],2)
        self.assertEqual(out["postseal_alias_groups"]["no_alias"]["applicable"]["draw_rows"],2)
        scored = overall["posted_only"]
        prefix = "factual_minus_actual."
        self.assertEqual(scored["draw_zero"][prefix+"Card.missed"],1)
        self.assertEqual(scored["draw_zero"][prefix+"EWR_minus_Card.mse"],-1)
        self.assertEqual(scored["draw_zero"]["sham_minus_actual.EWR.spurious"],1)
        self.assertEqual(scored["mean_draw_loss"][prefix+"Card.mse"],.5)
        avg = scored["loss_of_mean"]
        self.assertEqual(avg[prefix+"Card.mse"],.25)
        self.assertEqual(avg[prefix+"EWR.mse"],.25)
        self.assertEqual(avg[prefix+"RD.mse"],0)
        self.assertEqual(avg[prefix+"interaction.mse"],-.25)
        self.assertEqual(avg[prefix+"credit"],.5)
        self.assertEqual(avg["sham_minus_actual.credit"],0)
        self.assertEqual(avg[prefix+"EWR_minus_Card.tie"],1)
        self.assertEqual(overall["support_sums"]["rows"][0]["n_questions"],1)

    def test_no_applicable_sources_is_not_zero_error(self):
        p,s,o = example()
        for record in s[:2]:
            record.update(status="uncalled",structure="no_root")
            record["scores"] = {k:record["scores"][k] for k in ("factual","repeat")}
        out = summarize(p,s,**o)
        self.assertIsNone(out["all"]["posted_only"])
        self.assertEqual(out["all"]["applicable"]["assigned_sources"],0)
        self.assertEqual(out["all"]["assigned"]["questions"],3)
        self.assertEqual(out["all"]["all_assigned"]["uncalled"],2/3)
        self.assertEqual(out["all"]["all_assigned"]["level.factual"],1/3)
        self.assertNotIn("support_sums",out["all"])

    def test_unbalanced_draws_and_duplicate_assignments(self):
        for corrupt in ("different","duplicate","no_zero"):
            p,s,o = example()
            if corrupt=="different":
                p[-1]["draw"]=s[-1]["draw"]=2
            if corrupt=="duplicate":
                p[-1]["draw"]=s[-1]["draw"]=0
            if corrupt=="no_zero":
                for a,b in zip(p,s):
                    a["draw"]=b["draw"]=a["draw"]+1
            o["seal"]["plan_sha256"] = digest(p)
            with self.subTest(corrupt),self.assertRaises(ValueError):
                summarize(p,s,**o)

    def test_equal_questions_not_weighted_by_number_of_posts(self):
        # q0: seed 1 mean .5 from two rollouts, seed 2 mean 1. q1: both 0.
        cases = [(0,1,0,i,1) for i in range(7)]+[
            (0,1,1,0,0),(0,2,0,0,1),(1,1,0,0,0),(1,2,0,0,0)]
        p,s,o = from_rows(cases)
        result = summarize(p,s,**o)
        k = "factual_minus_actual.Card.direction_error"
        self.assertEqual(result["all"]["posted_only"]["draw_zero"][k],.375)
        self.assertEqual(result["by_seed"]["1"]["posted_only"]["draw_zero"][k],.25)
        self.assertEqual(result["by_seed"]["2"]["posted_only"]["draw_zero"][k],.5)
        self.assertEqual(result["all"]["assigned"]["support_clusters"],1)
        self.assertEqual(result["all"]["support_sums"]["rows"][0]["n_questions"],2)

    def test_opposite_directions_and_unit_separation(self):
        p,s,o = from_rows([(0,1,0,1,1)])
        o["metric"] = "teacher_sync"
        y = dict(factual=.5,repeat=.4,sham=.25,actual=.75,Card=.25,EWR=.75,Repair=.5,R0=.5,RD=.25)
        s[0]["scores"] = {k:{"teacher_sync":v} for k,v in y.items()}
        out = summarize(p,s,**o)
        d = out["all"]["posted_only"]["loss_of_mean"]
        pre = "factual_minus_actual."
        self.assertEqual(d[pre+"Card.opposite"],1)
        self.assertEqual(d[pre+"Card.bias"],.5)
        self.assertEqual(d[pre+"EWR.mse"],0)
        self.assertEqual(d[pre+"Repair.missed"],1)
        self.assertEqual(d[pre+"EWR_minus_Card.mae"],-.5)
        self.assertEqual(d[pre+"interaction.mae"],.75)
        for rule in RULES:
            self.assertEqual(d[pre+rule+".direction_error"],
                             sum(d[pre+rule+"."+k] for k in ("opposite","missed","spurious")))
        o["strata"] = [dict(question=0,seed=1,rollout=0,archive_sha256=o["seal"]["archive_sha256"],
                            group="no_alias")]
        with self.assertRaises(ValueError):
            summarize(p,s,**o)
        for k in ("factual","Card","EWR"):
            s[0]["scores"][k]["teacher_sync"] = 0
        out = summarize(p,s,**o)
        no_alias = out["postseal_alias_groups"]["no_alias"]["posted_only"]["draw_zero"]
        self.assertEqual(no_alias["estimate.Card"],0)
        self.assertEqual(no_alias["estimate.EWR"],0)
        self.assertEqual(no_alias["estimate.RD"],-.25)

    def test_reject_partial_or_misaligned_records(self):
        for change in ("partial","missing","extra","mixed","continuous","invalid","order","stale",
                       "digest","status","support","tag","tags","label","archive","schedule","rescore"):
            p,s,o = example()
            if change=="partial": s.pop()
            if change=="missing": del s[0]["scores"]["RD"]
            if change=="extra": s[-1]["scores"]["actual"]={"em":0}
            if change=="mixed": s[0]["scores"]["Card"]={"teacher_sync":0}
            if change=="continuous": s[0]["scores"]["actual"]={"em":.5}
            if change=="invalid": s[0]["scores"]["actual"]={"em":float("nan")}
            if change=="order": s.reverse()
            if change=="stale": o["seal"]["complete"]=False
            if change=="digest": o["seal"]["plan_sha256"]="0"*64
            if change=="status": s[-1]["status"]="unposted"
            if change=="support": p[-1]["cluster"]=0
            if change=="tag": o["strata"][0]["archive_sha256"]="0"*64
            if change=="tags": o["strata"].pop()
            if change=="label": p[0]["alias_present"]=True
            if change=="archive": s[0]["archive_sha256"]="0"*64
            if change=="schedule": s[0]["protocol"]="natural"
            if change=="rescore": s[0]["text"]="forbidden"
            with self.subTest(change),self.assertRaises(ValueError):
                summarize(p,s,**o)


if __name__=="__main__":
    unittest.main()
