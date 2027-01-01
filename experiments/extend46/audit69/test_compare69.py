"""Aggregate, in-memory and scripted checks. No private problem inputs."""
from copy import deepcopy
from itertools import product
import unittest
import json
import across69 as worker
import compare69 as audit

class Comparisons(unittest.TestCase):
    def test_joint(self):
        u=audit.verify()
        self.assertEqual(u['questions']['hard'],dict(seed1=103,seed2=113,both=98,either=118,same_arm=97))
        self.assertEqual(u['questions']['deep'],dict(seed1=7,seed2=10,both=4,either=13,same_arm=2))
        self.assertEqual(u['questions']['restored']['both'],2)
        self.assertEqual(u['questions']['restored_changed']['both'],0)

    def test_two_arms_crossed(self):
        # First 16 questions enumerate all subsets, second seed complements.
        universe=set(range(128))
        a=[{i for i in range(16) if i&2**j} for j in range(4)]
        b=[set(range(16))-s for s in a]
        same=worker.coverage([a,a],universe)
        crossed=worker.coverage([a,b],universe)
        margins=[[113,4,6,4,1]]*2
        self.assertEqual(audit.population(same,margins)['same_arm'],15)
        self.assertEqual(audit.population(crossed,margins),dict(seed1=15,seed2=15,either=16,both=14,same_arm=0))
        for k in ('per_seed','number_of_runs','number_of_seeds','every_seed','every_seed_same_arm'):
            z=deepcopy(same)
            if k=='per_seed':z[k][0][1]+=1
            elif type(z[k]) is list:z[k][0]+=1
            else:z[k]=16
            with self.subTest(field=k),self.assertRaises(ValueError):audit.population(z,margins)

    def test_cartesian(self):
        # Check independence of including zero and sign in a paired difference.
        events=[]
        for x,y in product((-1.,0.,1.),repeat=2):
            events.append((None,None,None,dict(hard_lost=1,saved_original_descendants=int(y<0)),
                           dict(S_vs_FCS=x,RD_vs_R0=y,interaction=y-x)))
        tab=worker.same((None,events))
        self.assertEqual(tab,dict(roots=9,changed_x=6,changed_y=6,changed_both=4,equal_nonzero=2,
                         exclusive=4,different=6,opposite=2,x_pos_y_neg=1,x_neg_y_pos=1,
                         different_with_restoration=2))

    def test_forged_pair(self):
        m=audit.firsts.verify(2)['by_seed']['2']
        a=audit.verify()['first'][1]
        for k in a:
            with self.subTest(k=k),self.assertRaises(ValueError):audit.agree(dict(a,**{k:a[k]+1}),m)

    def test_mask_and_units(self):
        r=json.loads((audit.D/'seed2.json').read_bytes())['summary']
        m=json.loads((audit.E/'audit65/mask-musique-s2.json').read_bytes())
        for key in ('nonzero_readers','nonzero_answerers','active_episodes','posts','correct','zero_score'):
            u=deepcopy(m)
            u['runs']['RD']['groups']['no_alias'][key]+=1
            with self.subTest(k=key),self.assertRaises(ValueError):audit.compact(r,u)
        for key in ('rescued','too_late','cascades','roots'):
            u=deepcopy(r)
            u['timing'][key]+=1
            with self.subTest(k=key),self.assertRaises(ValueError):audit.compact(u,m)

if __name__=='__main__':unittest.main()
