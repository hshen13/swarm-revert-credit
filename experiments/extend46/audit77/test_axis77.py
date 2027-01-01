"""Independent binary examples for two exact, different accounting decompositions."""
import itertools
import unittest
import additive77
import axis77

class TestAccounting(unittest.TestCase):
    def test_full_grid(self):
        alt=axis77.module()
        n=0
        for bits in itertools.product((False,True),repeat=4):
            for values in itertools.product((.125,.75),repeat=4):
                v=[((x,),(y,)) for x,y in zip(bits,values,strict=True)]
                d,h,r,t=[m*p for m,p in zip(bits,values,strict=True)]
                actual=(r-t)-(d-h)
                first=additive77.evaluate(.5,v)
                other=alt.evaluate(.5,v)
                self.assertEqual(first[0],other[0])
                for _,effects in (first,other):
                    obs,gate,ctx,raw,_=effects[-1]
                    self.assertEqual(actual,obs)
                    self.assertEqual(actual,gate+ctx)
                n+=int(first[-1][-1][1]!=other[-1][-1][1])
        self.assertGreater(n,0)

    def test_path_ambiguity(self):
        # Both direct boards eligible. Both recursive boards ineligible.
        v=[((g,),(p,)) for g,p in [(True,.25),(False,.125),(True,.75),(False,.5)]]
        n=additive77.evaluate(.5,v)[1][-1]
        m=axis77.module().evaluate(.5,v)[1][-1]
        self.assertEqual(n[0],m[0])
        self.assertNotEqual(n[1],m[1])
        self.assertEqual(m[1],0)
        self.assertNotEqual(m[0],0)

    def test_multiple_aliases(self):
        rows=[((True,False),(.25,.25)),((False,True),(.125,.5)),
              ((False,False),(.25,.25)),((True,True),(.375,.5))]
        for criterion in (additive77,axis77.module()):
            obs,gate,context,_,_=criterion.evaluate(.25,rows)[1][-1]
            self.assertEqual(obs,-.625)
            self.assertEqual(obs,gate+context)

    def test_bad_alias_lengths(self):
        bad=((True,False),(.5,))
        with self.assertRaises(ValueError):axis77.module().evaluate(.5,[bad]*4)

if __name__=='__main__':unittest.main()
