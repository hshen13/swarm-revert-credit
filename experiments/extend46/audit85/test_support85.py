"""Purely synthetic cases for rechecking by proposing role."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import support85 as s

class V:
    @staticmethod
    def card(text, role, hand, evidence, past, now):
        if text in [c['value'] for c in past+now]:
            return 'duplicate_value', None
        return 'posted', dict(value=text,reader=role)

def action(r,val,trigger=None,posted=True):
    return dict(reader=r,call=dict(text=val),triggers=[trigger] if trigger else [],
                posted=posted,check='posted' if posted else 'duplicate_value')

def run(*layers):
    orig={}
    for i,layer in enumerate(layers,1):
        for a in layer:
            if a['posted']:
                r=a['reader']
                orig[i,r]=dict(value=a['call']['text'],wave=i,reader=r,share=r)
    row=dict(waves=[dict(wave=i,readers=l) for i,l in enumerate(layers,1)])
    return [[s.slot(c) for c in s.replay(V,dict(evidence=[]),[None]*4,row,orig,(1,0),m)] for m in s.MASKS]

A=action
class T(unittest.TestCase):
    def test_other_reader_same_wave(self):
        layer=[A(0,'x'),A(1,'x',posted=False)]
        child=[A(2,'y','x')]
        grandchild=[A(0,'z','y')]
        h,r,o,f=run(layer,child,grandchild)
        self.assertEqual(h,r)
        self.assertEqual(h,[])
        self.assertEqual(o,f)
        self.assertEqual(f,[(1,1),(2,2),(3,0)])
    def test_self_trigger_disallowed(self):
        h,r,o,f=run([A(0,'x'),A(2,'x',posted=False)],[A(2,'y','x')])
        self.assertEqual(f,[(1,2)])
        self.assertEqual(o,f)
        self.assertEqual(h,r)
    def test_repeat_does_not_save_an_earlier_child(self):
        h,r,o,f=run([A(0,'x'),A(1,'q')],[A(0,'x','q',False),A(2,'y','x')])
        self.assertEqual(f,[(1,1),(2,0)])
        self.assertEqual(h,[(1,1)])
        self.assertEqual(h,o)
        self.assertEqual(f,r)
    def test_original_posts_not_gated(self):
        sets=run([A(0,'x'),A(1,'q')],[A(0,'t','q')],[A(1,'z','t')])
        self.assertTrue(all(x==[(1,1),(2,0),(3,1)] for x in sets))
    def test_rescan_can_change_winner(self):
        h,r,o,f=run([A(0,'x'),A(1,'q')],[A(0,'x','q',False),A(2,'x','q',False)])
        self.assertEqual(r,f)
        self.assertEqual(o,[(1,1),(2,2)])
        self.assertEqual(h,[(1,1)])
    def test_all_states(self):
        from itertools import product
        self.assertEqual([s.branch(*x) for x in product((0,1),repeat=3)],
                         ['none','joint','blocked','other','blocked','same','blocked','either'])
if __name__=='__main__':unittest.main()
