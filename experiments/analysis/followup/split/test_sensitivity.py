from pathlib import Path
import json
import random
import tempfile
import unittest
import sensitivity as s

class SensitivityTests(unittest.TestCase):
    def test_reversed_alias_leak(self):
        raw={"toy":{"answer":"gold","answer_aliases":["gold","alias"],
                    "question":"Question", "paragraphs":[{"title":"Title","paragraph_text":"Body",
                                                          "is_supporting":True}],
                    "question_decomposition":[{"answer":"gold","paragraph_support_idx":0}]}}
        x={"id":"toy","question":"Question","evidence":["Title\nBody"]}
        y={"id":"toy","answers":["gold","alias"],"last_hop_aliases":["gold","alias"],
           "last_hop_paragraph":0}
        def check(x,y):
            s.compare_exports(raw,["toy"],json.dumps(x).encode(),json.dumps(y).encode())
        check(x,y)
        for payload in (dict(x,labels=y),dict(x,answer="gold"),dict(x,evidence=["Body"])):
            with self.assertRaises(ValueError):
                check(payload,y)
        with self.assertRaises(ValueError):
            check(x,dict(y,last_hop_paragraph=1))

    def test_independent_intersection_counts(self):
        rng=random.Random(1975)
        def make():
            return " ".join(str(rng.randrange(35)) for _ in range(rng.randrange(1,49)))
        docs=[make() for _ in range(40)]
        for width in (1,5):
            index=s.WordIndex(docs,width)
            for q in [make() for _ in range(30)]+docs+["","1 2 3","3 2 1 4 5"]:
                a=s.features(q,width)
                brute=max(100*len(a&b)//len(a|b) for b in (s.features(t,width) for t in docs))
                self.assertEqual(index.peak(q),brute)
    def test_threshold_is_inclusive(self):
        values=[str(i) for i in range(20)]
        idx=s.WordIndex([" ".join(values)])
        for n in (16,17,18):
            self.assertEqual(idx.peak(" ".join(values[:n])),5*n)

    def test_keep_order_support_asymmetric(self):
        def row(supported,distractor):
            return s.Item({"question":"Q","paragraphs":[{"paragraph_text":supported,"is_supporting":True},
                       {"paragraph_text":distractor,"is_supporting":False}],
                      "question_decomposition":[{"id":supported}]})
        q={"old":row("green","red"),"second":row("red","blue"),
           "first":row("green","purple"),"third":row("white","black")}
        m={}
        s.no_shared(q,m,"old",["old"],["second","third","first"])
        self.assertEqual(m["no_old_body"],[False,True,False])
        self.assertEqual(m["no_old_support_in_any"],[False,True,False])
        self.assertEqual(m["no_old_support"],[True,True,False])
        self.assertTrue(all(type(x) is bool for row in m.values() for x in row))

    def test_disk_mutation_detected(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/"masks.json"
            s.save(dest,{"ids":["abc"]})
            s.save(dest,{"ids":["abc"]})
            with self.assertRaises(ValueError):
                s.save(dest,{"ids":[]})
            bad=Path(d)/"split.json"
            bad.write_text("{}")
            with self.assertRaises(ValueError):
                s.read_pinned(bad)
if __name__=="__main__":
    unittest.main()
