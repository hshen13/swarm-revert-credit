"""Deterministic synthetic checks. No data files or model required."""
import unittest
import numpy as np
from summarize import analyze, ci, holm, sign_flip, REF, RUNS

class TestStats(unittest.TestCase):
    def test_statistics(self):
        self.assertEqual(ci([0.2]*5),[0.2,0.2])
        self.assertEqual(ci([0,0,1,1],[3,3,5,5]),[0.,1.])
        self.assertEqual(sign_flip([0]*11),1)
        self.assertLess(sign_flip([1]*25),0.001)
        self.assertAlmostEqual(sign_flip([1/3,1/3,1/3]),0.25,delta=.01)
        np.testing.assert_allclose(holm([.03,.04,.001,.9]),[.09,.09,.004,.9])
    def test_arms(self):
        row={"em":0,"f1":0,"cut":False,"parsable":True,"prompt_tokens":20,"completion_tokens":4,
             "cached_prompt_tokens":0,"calls":1,"cut_calls":0,"seconds":.25,"wall_seconds_per_item":.25}
        masks={k:[True]*n+[False]*(300-n) for k,n in
               [("all",300),("no_train_dev_body85",291),("no_old300_body",38),("no_old300_support",121)]}
        data={"hops":[2]*156+[3]*94+[4]*50,"clusters":[i%164 for i in range(300)],"runs":{},"masks":masks}
        for name in RUNS:
            x=dict(row)
            if name in REF:
                x["unclosed_reasoning"]=False
            else:
                x.update(accepted_cards=0,reader_calls=16,hop_first_wave=0,exact_first_wave=0)
            if name=="S-s2": x.update(em=1,f1=1)
            data["runs"][name]=[x]*300
        r=analyze(data)
        self.assertEqual(r["runs"]["S"]["correct"],[0,300,0])
        v=r["contrasts"]["S vs F-GS"]
        self.assertAlmostEqual(v["em"],1/3)
        self.assertEqual(v["wins"],300)
        self.assertEqual(v["subsets"]["no_old300_body"]["n"],38)
        self.assertEqual(sum(a["primary"] for a in r["contrasts"].values()),6)
        self.assertEqual(r["contrasts"]["default-8192 vs default-1024"]["p_holm"],1)
        del data["runs"]["F-CS-s3"]
        with self.assertRaises(ValueError): analyze(data)

if __name__=="__main__": unittest.main()
