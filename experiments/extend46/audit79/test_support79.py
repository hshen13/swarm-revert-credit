"""Negative checks for fixed denominators and the post-hoc support split."""
from pathlib import Path
import unittest,json,importlib.util
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('support79',here/'support79.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
class Checks(unittest.TestCase):
    def setUp(self):
        self.doc=json.loads((here/'ledger.json').read_bytes())
        self.row=self.doc['by_seed']['3']['arms']['S']
    def test_locked_split(self):
        x=m.run()
        self.assertEqual(x['correct'],4589)
        self.assertEqual(x['correct_no_alias'],1105)
        self.assertEqual([x['terms'][k]['train_em']['total'] for k in ('X','Y','I')],[10,-5,-15])
        self.assertEqual([x['terms'][k]['train_em_with_alias']['total'] for k in ('X','Y','I')],[3,3,0])
    def test_missing_seed(self):
        del self.doc['by_seed']['4']
        self.assertRaises(ValueError,m.summarize,self.doc)
    def test_rate_denominator(self):
        self.row['without_alias']-=1
        self.assertRaises(ValueError,m.summarize,self.doc)
    def test_categories(self):
        self.row['train_em_with_alias']+=1
        self.assertRaises(ValueError,m.summarize,self.doc)
    def test_mismatched_sign(self):
        self.doc['by_seed']['1']['delta']['Y']['train_em']*=-1
        self.assertRaises(ValueError,m.summarize,self.doc)
    def test_pooled_only(self):
        self.doc['prefixes']['5']['all_arms']['train_em_without_alias']+=1
        self.assertRaises(ValueError,m.summarize,self.doc)
    def test_bool_counts(self):
        self.row['active_without_alias']=False
        self.assertRaises(ValueError,m.summarize,self.doc)
    def test_hidden_weight(self):
        self.row['active_without_alias']=1
        self.assertRaises(ValueError,m.summarize,self.doc)
if __name__=='__main__':unittest.main()
