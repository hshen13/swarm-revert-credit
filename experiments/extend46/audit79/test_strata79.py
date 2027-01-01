"""Cases not distinguishable from pooled admissibility counts alone."""
from copy import deepcopy
import unittest
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import recheck as m
import cellcheck79 as cc
import cells79

class SupportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=m.read(m.E/'audit76/episodes-musique-through-s5.json')
        cls.contrast=m.read(m.E/'audit73/contrast-musique-through-s5.json')
        cls.depth=m.depth_records()
        cls.cross=m.read(m.E/'audit79/cells-musique-through-s5.json',m.CELL_PIN)
        cls.add=m.read(m.E/'audit77/additive-musique-through-s5.json')
        cls.gate=m.read(m.E/'audit79/gate-musique-through-s5.json')
    def test_zero_per_arm_is_not_a_missing_arm(self):
        self.assertEqual([k for k,x in self.contrast['runs'].items() if not x['counts']],['F-CS-s5','R0-s5'])
        stats=m.limits79(self.raw,self.contrast,self.depth)
        self.assertEqual(stats['episodes'],10240)
        self.assertEqual(stats['candidate_roots'],9)
    def test_unjustified_empty(self):
        c=deepcopy(self.contrast)
        c['runs']['S-s5']['counts']={}
        with self.assertRaises((ValueError,AssertionError)):
            m.limits79(self.raw,c,self.depth)
    def test_missing_zero_support(self):
        t=deepcopy(self.depth)
        t[-1]['runs']['F-CS-s5']['summary']['rd']['deep']['counts']['roots']=1
        with self.assertRaises((ValueError,AssertionError)):
            m.limits79(self.raw,self.contrast,t)
    def test_disjoint_margins(self):
        s=cc.check(self.cross,self.add,self.gate,self.cross['additive'])
        self.assertEqual(sum(v['changed'] for v in s['changed'].values()),14)
        self.assertEqual(s['changed']['same_slots|depth_only']['changed'],13)
        self.assertEqual(sum(t['changed'] for k,t in s['by_arm']['RD-s5'].items() if k.startswith('different_slots|')),1)
    def test_removed_cell(self):
        x=deepcopy(self.cross)
        del x['pooled']['same_slots|depth_only']
        with self.assertRaises(ValueError):cc.check(x,self.add,self.gate,x['additive'])
    def test_zero_weighted_mass(self):
        x=deepcopy(self.cross)
        x['pooled']['same_slots|depth_only']['gate_abs']=0
        with self.assertRaises(ValueError):cc.check(x,self.add,self.gate,x['additive'])
    def test_credit_label_shift(self):
        x=deepcopy(self.gate)
        x['runs']['RD-s5']['summary']['interaction']['changed_gate']['changed']-=1
        with self.assertRaises(ValueError):cc.check(self.cross,self.add,x,self.cross['additive'])
    def test_permutation(self):
        z=[dict(part='different_slots',mask='both',obs=0.25,n=2,gate=-0.125),
           dict(part='same_slots',mask='depth_only',obs=0.5,n=2,gate=0.125),
           dict(part='different_slots',mask='both',obs=-0.25,n=1,gate=0.125)]
        a=cells79.cross(z,3)
        self.assertEqual(a,cells79.cross(z[::-1],3))
        self.assertEqual(a['different_slots|both']['mean'],-1/24)
        self.assertEqual(len(cc.validate_cells(a)),2)
if __name__=='__main__':unittest.main()
