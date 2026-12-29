import json
from pathlib import Path
import random
import tempfile
import unittest
from build import Near, sample, input_row, label_row, norm, write_files
from history import scan

class ConstructionTests(unittest.TestCase):
    def test_thresholds(self):
        for a in [17,18]:
            words = [str(i) for i in range(20)]
            index = Near([" ".join(words)],a)
            self.assertTrue(index.matches(" ".join(words[:a])))
            self.assertFalse(index.matches(" ".join(words[:a-1])))
            self.assertTrue(index.matches(" ".join(reversed(words))))

    def test_exact_against_all_pairs(self):
        rng=random.Random(12)
        def make():
            return {str(i) for i in rng.sample(range(40),rng.randint(1,40))}
        for a in (17,18):
            for _ in range(10):
                base=[make() for i in range(28)]
                index=Near([" ".join(v) for v in base],a)
                for _ in range(100):
                    x=make()
                    brute=any(20*len(x&y)>=a*len(x|y) for y in base)
                    self.assertEqual(index.matches(" ".join(x)),brute)

    def test_stratified(self):
        q={f"{h}k{i}":{"question":f"Question {h}x{i}", "question_decomposition":[{}]*h}
           for h in (2,3,4) for i in range(180)}
        result=sample(q,list(q),20261221,True)
        self.assertEqual(len(set(result)),300)
        self.assertEqual(sample(q,reversed_list:=list(reversed(q)),20261221,True),result)
        self.assertEqual([sum(x.startswith(str(h)) for x in result) for h in (2,3,4)],[156,94,50])
        with self.assertRaises(ValueError):
            sample(q,reversed_list[:100],20261221,True)

    def test_cohort_hash_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"old.json"
            path.write_bytes(b"!"*(2**20-11)+b'2hop__000000_000000\n4hop1__0_0_0_0')
            self.assertEqual(scan(path)[0],{b"2hop__000000_000000",b"4hop1__0_0_0_0"})

    def test_labels_excluded(self):
        item=dict(question="Question?",paragraphs=[dict(title="Heading",paragraph_text="Raw text",is_supporting=True)],
                  question_decomposition=[dict(answer="other",paragraph_support_idx=0)],
                  answer="gold-secret",answer_aliases=["alias"])
        view=input_row("example",item)
        self.assertEqual(set(view),{"id","question","evidence"})
        self.assertEqual(view["evidence"],["Heading\nRaw text"])
        item["paragraphs"][0]["is_supporting"]=False
        item["answer"]="second-secret"
        self.assertEqual(view,input_row("example",item))
        self.assertNotIn("secret",json.dumps(view))
        self.assertEqual(label_row("example",item)["last_hop_aliases"],["other"])

    def test_normalization(self):
        self.assertEqual(norm("  THE cat! A  kitten.  "),"cat kitten")
        self.assertEqual(norm("rock-n-roll"),"rocknroll")

    def test_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            files={"split.json":b"abc"}
            write_files(folder,files)
            write_files(folder,files)
            with self.assertRaises(ValueError):
                write_files(folder,{"split.json":b"different"})
            self.assertEqual((folder/"split.json").read_bytes(),b"abc")
if __name__=="__main__":
    unittest.main()
