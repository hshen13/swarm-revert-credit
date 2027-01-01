"""Synthetic EM only. Run python -B audit67/test_metrics67.py."""
from copy import deepcopy
from itertools import product
import json
from math import fsum
import unittest

if __package__:
    from . import metrics67 as m
else:
    import metrics67 as m


def pair(q=0,seed=1,rollout=0,wave=2,reader=0,draw=0,status="posted",**scores):
    p = dict(question=q,cluster=q//2,seed=seed,rollout=rollout,wave=wave,reader=reader,draw=draw)
    y = dict.fromkeys(m.BRANCHES if status=="posted" else m.INTACT,1)
    y.update(scores)
    return p,dict(status=status,scores=y)


def run(items,protocol="natural"):
    return m.summarize([p for p,_ in items],[r for _,r in items],protocol=protocol)


class MetricsTest(unittest.TestCase):
    def test_all_binary_pairs_and_anchors(self):
        # Independent integer enumeration of both anchor choices. Use the
        # same outcomes once per different synthetic question.
        for f,r,s,a,h,e in product((0,1),repeat=6):
            row = pair(factual=f,repeat=r,sham=s,actual=a,H1=h,EWR=e,R1=e,RD=h)
            post = run([row])["all"]["posted_only"]["draw_zero"]
            self.assertEqual(post["factual_minus_repeat.disagree"],int(f!=r))
            self.assertEqual(post["factual_minus_sham.disagree"],int(f!=s))
            self.assertEqual(post["repeat_minus_sham.disagree"],int(r!=s))
            for tag,ref in (("factual",f-a),("sham",s-a)):
                p = tag+"_minus_actual."
                err = (f-e)-ref
                other = (f-h)-ref
                self.assertEqual(post[p+"EWR.bias"],err)
                self.assertEqual(post[p+"EWR_minus_H1.mae"],abs(err)-abs(other))
                self.assertEqual(post[p+"RD_minus_R1.mae"],abs(other)-abs(err))
                self.assertEqual(post[p+"EWR_minus_H1.mse"],err**2-other**2)
                self.assertEqual(post[p+"EWR_minus_H1.disagree"],int(e!=h))
                self.assertEqual(post[p+"EWR.direction_error"],int(f-e!=ref))
                self.assertEqual(post[p+"EWR.opposite"],int((f-e)*ref<0))
                self.assertEqual(post[p+"EWR.direction_error"],sum(
                    post[p+"EWR."+k] for k in ("opposite","missed","spurious")))
                self.assertEqual(post[p+"depth_interaction.mae"],2*(abs(other)-abs(err)))

    def test_reversal_and_no_noise_subtraction(self):
        # Factual and sham disagree. The reference switch reverses the depth ranking.
        row = pair(factual=1,repeat=0,sham=0,actual=0,EWR=0,H1=1,RD=1,R1=0)
        g = run([row])["all"]
        y = g["posted_only"]["draw_zero"]
        self.assertEqual(g["all_assigned"]["factual_minus_repeat.disagree"],1)
        self.assertEqual(y["factual_minus_actual.EWR_minus_H1.mae"],-1)
        self.assertEqual(y["sham_minus_actual.EWR_minus_H1.mae"],1)
        self.assertEqual(y["sham_minus_actual.RD_minus_R1.mae"],-1)
        self.assertEqual(y["factual_minus_actual.EWR.mae"],0)

    def test_question_weights_and_missing_seed_posts(self):
        # q0 first seed .5 over two rollouts with 7 and 1 posts. Second seed
        # 1. q1 contributes only one posting seed, with value 0.
        items = [pair(reader=i,EWR=0) for i in range(7)] + [
            pair(rollout=1),pair(seed=2,EWR=0),pair(q=1),pair(q=1,seed=2,status="uncalled"),
            pair(q=2,status="unposted",repeat=0),pair(q=2,seed=2,status="unposted",repeat=0)]
        before = deepcopy(items)
        out = run(items)
        self.assertEqual(before,items)
        g = out["all"]
        key = "factual_minus_actual.EWR_minus_H1.mae"
        self.assertEqual(g["posted_only"]["draw_zero"][key],.375)
        self.assertEqual(out["by_seed"]["1"]["posted_only"]["draw_zero"][key],.25)
        self.assertEqual(out["by_seed"]["2"]["posted_only"]["draw_zero"][key],1)
        self.assertEqual(g["assigned"],dict(assigned_sources=13,draw_rows=13,rollouts=7,question_seeds=6,
                                             questions=3,support_clusters=2))
        self.assertEqual(g["applicable"],dict(assigned_sources=10,draw_rows=10,rollouts=4,question_seeds=3,
                                               questions=2,support_clusters=1))
        self.assertEqual(g["statuses"],dict(posted=10,unposted=2,uncalled=1))
        self.assertAlmostEqual(g["all_assigned"]["posted"],.5)
        self.assertAlmostEqual(g["all_assigned"]["factual_minus_repeat.disagree"],1/3)
        self.assertFalse(any("actual" in k.replace("factual","") or "sham" in k for k in g["all_assigned"]))

    def test_unposted_wave_four_and_seed(self):
        items = [pair(q=4,seed=s,wave=4,status=state,repeat=0)
                 for s,state in ((1,"unposted"),(2,"uncalled"))]
        g = run(items)
        self.assertEqual(set(g["by_wave"]),{"4"})
        for group in (g["all"],*g["by_wave"].values(),*g["by_seed"].values()):
            self.assertIsNone(group["posted_only"])
            self.assertNotIn("support_sums",group)
            self.assertEqual(group["applicable"]["questions"],0)
            self.assertEqual(group["all_assigned"]["factual_minus_repeat.disagree"],1)
        mixed = run([pair(seed=1),pair(seed=2,status="uncalled",wave=4)])
        self.assertIsNone(mixed["by_seed"]["2"]["posted_only"])
        self.assertIsNone(mixed["by_wave"]["4"]["posted_only"])
        with self.assertRaises(ValueError):
            run(items,"fixed")

    def test_multiple_draws_and_support(self):
        items = [pair(q=q,draw=d,actual=d,EWR=1-d,H1=1,R1=d,RD=1)
                 for q in (123456,123457,123458) for d in (1,0)]
        g = run(items,"fixed")
        post = g["all"]["posted_only"]
        self.assertEqual(g["all"]["assigned"]["draw_rows"],6)
        self.assertEqual(g["all"]["assigned"]["assigned_sources"],3)
        self.assertEqual(post["draw_zero"]["factual_minus_actual.EWR.mse"],1)
        self.assertEqual(post["mean_draw_loss"]["factual_minus_actual.EWR.mse"],1)
        self.assertEqual(post["loss_of_mean"]["factual_minus_actual.EWR.mse"],0)
        self.assertEqual(post["loss_of_mean"]["factual_minus_actual.H1.mse"],.25)
        sup = g["all"]["support_sums"]
        self.assertEqual([r["n_questions"] for r in sup["rows"]],[2,1])
        for i,k in enumerate(sup["columns"]):
            self.assertAlmostEqual(fsum(r["sums"][i] for r in sup["rows"])/3,post["loss_of_mean"][k])
        self.assertEqual(g,run(list(reversed(items)),"fixed"))
        dumped = json.dumps(g,allow_nan=False)
        for hidden in ("123456","123457","123458","61728","61729"):
            self.assertNotIn(hidden,dumped)

    def test_reject_bad_assignment_and_partial_or_leaky_data(self):
        bad = [
            [],[pair(),pair()],[pair(draw=1)],[pair(),pair(draw=1),pair(q=1)],
            [pair(),pair(draw=1,status="uncalled")],[pair(),pair(seed=2),pair(q=1)],
            [pair(wave=0)],[pair(reader=16)],[pair(seed=-1)],[pair(q=True)],
            [pair(status="other")],[pair(status="unposted",actual=0)],
            [pair(status="uncalled",EWR=1)],[pair(sham=1.0)],[pair(R1=False)],
            [pair(H1={"em":0})],[pair(EWR=2)],[pair(answer=1)]]
        p,r = pair()
        bad.extend([[(p,{**r,"question":6})], [({**p,"answer":1},r)],
                    [(p,r),({**p,"cluster":1,"reader":4},r)]])
        for b in m.BRANCHES:
            p,r = pair()
            del r["scores"][b]
            bad.append([(p,r)])
        for i,items in enumerate(bad):
            with self.subTest(i=i),self.assertRaises(ValueError):
                run(items)
        with self.assertRaises(ValueError):
            m.summarize([pair()[0]],[],protocol="fixed")
        with self.assertRaises(ValueError):
            run([pair()],"other")


if __name__=="__main__":
    unittest.main()
