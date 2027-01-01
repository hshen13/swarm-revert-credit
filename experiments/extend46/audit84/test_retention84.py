"""Small controlled examples for the independent replay and ownership checks."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import retention84 as a
class Role:
    @staticmethod
    def norm(s):return s.lower().strip()
    @staticmethod
    def card(text,i,hand,evidence,done,posts):
        if any(c['value']==text for c in done+posts):return 'duplicate_pair',None
        return 'posted',dict(reader=i,value=text)

def card(w,i,val='OK'):return dict(wave=w,reader=i,value=val,share=i)
def event(board,cut,six):
    return a.mark(Role,dict(answer='ok',waves=[dict(board=board)]),cut,six)

class Tests(unittest.TestCase):
    def test_same_author(self):
        c=card(1,1)
        seen=event([c],(1,1),[[],[],[],[card(2,1)],[card(2,1)],[card(2,1)]])
        self.assertIn('same_author',seen)
        self.assertIn('later_wave',seen)
        self.assertNotIn('different_author',seen)
        self.assertNotIn('recovered_original',seen)
    def test_cross_author(self):
        seen=event([card(1,1)],(1,1),[[],[],[]]+[[card(2,2)]]*3)
        self.assertIn('different_author',seen)
        self.assertNotIn('same_author',seen)
    def test_both_authors(self):
        group=[card(2,2),card(3,1)]
        seen=event([card(1,1)],(1,1),[[],[],[]]+[group]*3)
        self.assertTrue({'different_author','same_author','new_source'}<=seen)
    def test_same_norm_different_raw(self):
        seen=event([card(1,1)],(1,1),[[],[],[]]+[[card(2,2,'ok ')]]*3)
        self.assertIn('kept_by_recheck',seen)
        self.assertNotIn('raw_value',seen)
    def test_save_original(self):
        c=card(2,2)
        seen=event([card(1,1,'cue'),c],(1,1),[[c],[],[],[c],[c],[c]])
        self.assertTrue({'recovered_original','different_loss','loss_next','other_root'}<=seen)
        self.assertNotIn('new_source',seen)
    def test_deep(self):
        src=card(1,0,'a');mid=card(2,1,'b');last=card(3,2)
        row=dict(waves=[dict(wave=i,board=board,readers=[dict(reader=i-1,posted=True,triggers=t)]) for i,(t,board)
                  in enumerate([([],[src]),(['a'],[src,mid]),(['b'],[src,mid,last])],1)])
        six=[a.replay(Role,{},None,row,(1,0),w,u) for u in (0,1) for w in (0,1,3)]
        self.assertEqual(six,[[mid,last],[last],[]]*2)
        seen=event([src,mid,last],(1,0),six)
        self.assertTrue({'loss_deep','readmit_deep'}<=seen)
        self.assertNotIn('loss_next',seen)
    def test_different_slots_same_episode(self):
        z=a.summarize({'loss':[('p','e','S',4),('p','e','S',4),('p','e','RD',2)]})['loss']
        self.assertEqual(z,dict(questions=1,episodes=2,positions=3,weighted=1))
if __name__=='__main__':unittest.main()
