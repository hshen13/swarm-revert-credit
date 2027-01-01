"""Invented rows only. No datasets, model execution, scoring or file output."""
from itertools import combinations
import json
import unittest

import blind74 as b


def fixture():
    views, hidden = {}, {}
    for part, names in zip(b.PARTS, (["amber"],["cobalt"],["coral"],["jet","pearl"],["opal","ruby"]),
                           strict=True):
        views[part], hidden[part] = [], []
        for name in names:
            uid = "private:"+name
            docs = [name+" atlas\n"+name+" journey",name+" journal\n"+name+" visits"]
            views[part].append(dict(id=uid,question="Locate "+name+"?",evidence=docs))
            hidden[part].append(dict(id=uid,slots=[0],components=["private-hop-"+name]))
    return views, hidden


def pins(v, h):
    return dict(views_pin=b.digest(v),private_pin=b.digest(h),source_pin=b.source())


class Blind(unittest.TestCase):
    def setUp(self):
        self.v, self.h = fixture()

    def audit(self):
        return b.review(self.v,self.h,**pins(self.v,self.h))

    def reject(self, part, key):
        report = self.audit()
        self.assertFalse(report["passed"])
        self.assertIsNone(report["visible"])
        counts = report["pairs"][part+"_to_new"]
        self.assertGreater(counts[key],0)
        with self.assertRaises(ValueError):
            b.release(self.v,self.h,**pins(self.v,self.h),review_pin=b.digest(report))
        return counts

    def test_no_private_channel(self):
        report = self.audit()
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["pairs"]),6)
        public = b.release(self.v,self.h,**pins(self.v,self.h),review_pin=b.digest(report))
        views, frame = b.bind(public,visible_pin=report["visible"])
        self.assertEqual(frame,[dict(question=i,cluster=i) for i in range(2)])
        for i, row in views.items():
            self.assertEqual(set(row), {"id","question","evidence"})
            self.assertEqual(row["evidence"], self.v["new"][i]["evidence"])
            self.assertEqual(row["question"],self.v["new"][i]["question"])
        self.assertNotIn("private",json.dumps(public))
        self.assertNotIn("pearl",json.dumps(report))
        self.h["new"][0]["slots"] = [1]
        changed = self.audit()
        self.assertNotEqual(b.digest(changed),b.digest(report))
        self.assertEqual(report["visible"],changed["visible"])
        self.assertEqual(public,b.release(self.v,self.h,**pins(self.v,self.h),review_pin=b.digest(changed)))
        public.reverse()
        with self.assertRaises(ValueError):
            b.bind(public,visible_pin=report["visible"])

    def test_unicode_and_cross_partition_contacts(self):
        self.v["new"][0]["question"] = "ｌｏｃａｔｅ　THE ÁＭＢＥＲ！"
        self.reject("train","question")
        self.v["new"][0]["evidence"][1] = "Ｃo\u200bbalt—atLas\nnovel body"
        self.reject("dev","title")
        self.v["new"][1]["evidence"][1] = "novel heading\nCÓRAL&nbsp;VISITS."
        self.reject("original","evidence")
        self.h["new"][0]["components"] = self.h["dev"][0]["components"]
        self.reject("dev","hops")
        self.v["new"][0]["id"] = self.h["new"][0]["id"] = self.v["train"][0]["id"]
        self.reject("train","ids")

    def test_near_thresholds(self):
        words = ["token"+str(i) for i in range(20)]
        full = " ".join(words)
        self.v["train"][0]["question"] = full
        self.v["new"][1]["question"] = " ".join(words[:17])
        self.assertFalse(self.reject("train","question_near")["question"])
        self.v["new"][1]["question"] = " ".join(words[:16])
        self.v["dev"][0]["evidence"][1] = "private journal\n"+full
        self.v["new"][1]["evidence"][1] = "separate title\n"+" ".join(words[:18])
        self.assertFalse(self.reject("dev","evidence_near")["evidence"])
        self.v["new"][1]["evidence"][1] = "separate title\n"+" ".join(words[:17])
        self.assertTrue(self.audit()["passed"])

    def test_support_closure_includes_discarded_bridges(self):
        # No direct intersection. Two unselected bridge rows connect bodies
        # under a different title and then a normalized title under different text.
        self.v["bridge"][0]["evidence"] = ["random atlas\nAmber journey", "Connector\nnorthern"]
        self.v["bridge"][1]["evidence"] = ["ＣＯＮＮＥＣＴＯＲ！\nsouthern","another\njet journey"]
        for m in self.h["bridge"]:
            m["slots"] = [0,1]
        hit = self.reject("train","support_indirect")
        self.assertEqual([hit[k] for k in ("title","evidence","support")],[0,0,0])
        self.assertEqual(hit["document_indirect"],1)
        self.v["bridge"].reverse()
        self.h["bridge"].reverse()
        self.assertEqual(hit,self.reject("train","support_indirect"))
        self.h["bridge"][0]["slots"] = [0]
        self.assertEqual(self.reject("train","document_indirect")["support_cluster"],0)

    def test_independent_graph_check(self):
        # Independent BFS reference over a graph with two bridges and a singleton.
        docs = [{"alfa"},{"echo"},{"bravo","charlie"},{"alfa","bravo"},{"charlie","delta"},{"delta"}]
        groups = b.clusters.groups(docs)
        for i,j in combinations(range(len(docs)),2):
            seen = {i}
            for _ in range(len(docs)):
                seen |= {k for k,d in enumerate(docs) if any(d & docs[l] for l in seen)}
            self.assertEqual(groups[i] == groups[j],j in seen)

    def test_prefix_pruning_against_full_intersections(self):
        # Check the frozen prefix search against a separate all-pairs oracle.
        words = ["w"+str(i) for i in range(40)]
        sets = [set(words[i:i+n]) for i,n in ((0,20),(7,17),(12,18),(30,7))]
        for threshold in (17,18):
            index = b.legacy.Near([" ".join(sorted(x)) for x in sets],threshold)
            for start in range(20):
                for size in range(1,22):
                    query = set(words[start:start+size])
                    expected = any(20*len(query & doc) >= threshold*len(query | doc) for doc in sets)
                    self.assertEqual(index.matches(" ".join(sorted(query))),expected)

    def test_no_outcome_or_nested_metadata(self):
        for field in ("answer","answerable","aliases","label","correct","score","support"):
            v, h = fixture()
            v["new"][0][field] = "hidden"
            with self.subTest(field=field), self.assertRaises(ValueError):
                b.review(v,h,**pins(v,h))
        self.h["bridge"][1]["answers"] = ["never"]
        with self.assertRaises(ValueError):
            self.audit()
        self.v,self.h = fixture()
        self.v["new"][1]["evidence"][0] = dict(text="fake",is_supporting=True)
        with self.assertRaises(ValueError):
            self.audit()

    def test_foreign_split_or_invalid_support(self):
        for change in ("missing","reorder","repeat","wrong_id","bool","range","empty"):
            v, h = fixture()
            if change == "missing":del h["dev"]
            if change == "reorder":h["new"].reverse()
            if change == "repeat":h["new"][0]["slots"] = [0,0]
            if change == "wrong_id":h["original"][0]["id"] = "changed"
            if change == "bool":h["new"][0]["slots"] = [True]
            if change == "range":h["new"][0]["slots"] = [2]
            if change == "empty":v["train"] = h["train"] = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                b.review(v,h,**pins(v,h))

    def test_precommitments(self):
        kw = pins(self.v,self.h)
        for k in kw:
            bad = dict(kw,**{k:"0"*64})
            with self.subTest(k=k), self.assertRaises(ValueError):
                b.review(self.v,self.h,**bad)
        with self.assertRaises(ValueError):
            b.release(self.v,self.h,**kw,review_pin="0"*64)
        self.h["bridge"].pop()
        self.v["bridge"].pop()
        with self.assertRaises(ValueError):
            b.review(self.v,self.h,**kw)

    def test_history_and_new_duplicates_are_distinct(self):
        self.v["original"][0]["question"] = self.v["train"][0]["question"]
        self.assertTrue(self.audit()["passed"])
        self.assertEqual(self.audit()["pairs"]["train_to_original"]["any"],1)
        self.v["new"][1]["question"] = self.v["new"][0]["question"]
        self.assertEqual(self.audit()["repeated_new"],1)
        self.assertFalse(self.audit()["passed"])


if __name__ == "__main__":
    unittest.main()
