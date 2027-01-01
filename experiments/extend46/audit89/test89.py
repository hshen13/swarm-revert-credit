"""Negative controls on anonymous training summaries, never change underlying files."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recheck as r

class Test(unittest.TestCase):
    def setUp(self):
        self.pair=r.read(r.E/'audit89/paired-MATCH-s3.json',r.PAIR)
        self.scan=r.read(r.E/'audit89/files89.json',r.SCAN)['runs']
        self.prefix=r.read(r.E/'audit89/prefix-musique.json',r.ALIAS)
        self.m=self.pair['records']['MATCH']
    def check(self):
        return r.summarize(self.pair,3,self.scan,self.prefix)
    def test_reference(self):
        x=self.check()
        self.assertEqual((x['S']['correct'],x['MATCH']['correct']),(230,230))
        self.assertEqual(x['MATCH']['optimizer'],649374)
    def test_seed(self):
        self.pair['seed']=2
        with self.assertRaises(AssertionError):self.check()
    def test_first(self):
        self.m['steps'][0]['counts']['posts']+=1
        with self.assertRaises(AssertionError):self.check()
    def test_chain(self):
        self.m['receipt']=r.FIRST
        with self.assertRaises(AssertionError):self.check()
    def test_summary(self):
        self.m['steps'][-1]['summary']=r.FIRST
        with self.assertRaises(AssertionError):self.check()
    def test_flip(self):
        self.prefix['runs'][r.HEAD]['steps'][-1]['counts']['post_negative']=1
        with self.assertRaises(AssertionError):self.check()
    def test_action(self):
        self.m['steps'][4]['counts']['match_active_readers']+=1
        with self.assertRaises(AssertionError):self.check()
    def test_extra(self):
        self.m['steps'].append(self.m['steps'][3])
        with self.assertRaises(AssertionError):self.check()
    def test_alias(self):
        self.m['steps'][1]['counts']['other_positive']=99999
        with self.assertRaises(AssertionError):self.check()
    def test_equal_wrong_bill(self):
        for t in [self.m['steps'][3]['counts'],self.m['counts']]:t['answer_prompt']+=1
        with self.assertRaises(AssertionError):self.check()

if __name__=='__main__':unittest.main()
