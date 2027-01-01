"""Local scripted arithmetic only."""
import sys,unittest
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired80 as p
import alias80 as a

class Cases(unittest.TestCase):
    def test_empty(self):
        r=p.count([],[(1,8,4),(0,8,4)])
        self.assertEqual((r['active_answers'],r['empty'],r['same_support'],r['answer_completion']),(1,1,1,8))
    def test_mixed(self):
        r=p.count([(False,0,-1,2,6),(True,-1,0,3,5),(False,.5,.5,4,2)],[])
        self.assertEqual((r['ewr_active_readers'],r['match_active_readers'],r['shifted']),(2,1,2))
        self.assertEqual((r['ewr_reader_completion'],r['shuffle_reader_completion'],r['match_reader_completion']),(7,6,3))
        self.assertEqual((r['hit_negative'],r['other_positive'],r['same_support']),(1,1,0))
    def test_support_sign(self):
        r=p.count([(True,-.2,-.2,1,7)],[])
        self.assertEqual((r['same_support'],r['hit_negative'],r['changed_by_shuffle']),(1,1,0))
    def test_wrong_permutation(self):
        with self.assertRaises(AssertionError):p.count([(True,1,0,2,5)],[])
    def test_spans(self):
        card=dict(value='East Bay',key='Harbor',sentence='New York')
        for w,t in [('east bay','match'),('harbor','span'),('bay','span'),('new york','span'),
                    ('yorker','absent'),('bay new','absent'),('east b','absent'),('','uncertain')]:
            self.assertEqual(a.category(card,{w},str.lower),t)
    def test_split(self):
        t=Counter()
        a.add(t,'absent',-.1,.01,{'X':'retain','Y':'next_loss'})
        a.add(t,'match',.9,0,{'X':'deep_loss'})
        a.add(t,'span',0,-.2,{'Y':'gain'})
        self.assertEqual((t['posts'],t['X'],t['Y'],t['both'],t['changed_hits'],t['changed_others']),(3,2,2,1,1,1))
        self.assertEqual(t['X_absent_retain_down'],1)
        self.assertAlmostEqual(a.merge([t,t])['X_mass'],2)
        self.assertEqual(a.merge([t,t])['Y_span_gain_down'],2)
if __name__=='__main__':unittest.main()
